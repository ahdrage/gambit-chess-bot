"""Supervised training on position shards with style-weighted policy loss.

Run on the GPU VM:  python src/train.py --data /content/data/shards --run /content/runs/r1 --steps 100000
Writes metrics.jsonl (one JSON object per line) and checkpoints into --run. Resumes from latest.pt.
"""
import argparse
import glob
import io
import json
import math
import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd

from encoding import RECORD_DTYPE
from model import build
from puzzles import puzzle_elo, solve_rate


def load_shards(pattern, limit_positions=0):
    arrs, n = [], 0
    for path in sorted(glob.glob(pattern, recursive=True)):
        a = np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(open(path, "rb").read())))
        arrs.append(a)
        n += len(a)
        if limit_positions and n >= limit_positions:
            break
    return np.concatenate(arrs) if arrs else np.zeros(0, RECORD_DTYPE)


FIELDS = ("board", "castle", "ep", "hmc", "move", "result", "flags", "elo", "ply")


def to_torch(rows, device):
    return {k: torch.from_numpy(np.ascontiguousarray(rows[k])).pin_memory().to(device, non_blocking=True) for k in FIELDS}


def rows_to_batch(r):
    """(B,43) uint8 raw records (RECORD_DTYPE layout) -> dict of tensors."""
    u16 = lambda lo: r[:, lo].int() | (r[:, lo + 1].int() << 8)
    return {"board": r[:, :32], "move": u16(32), "castle": r[:, 34], "ep": r[:, 35], "hmc": r[:, 36],
            "result": r[:, 37], "flags": r[:, 38], "elo": u16(39), "ply": u16(41)}


def read_shard(path):
    return np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(open(path, "rb").read())))


class GPULoader:
    """Dataset resident on the GPU as raw bytes; batches are sampled with randint + gather.

    A background thread keeps scanning `root` for new train shards (directories still being written
    end in .part and are skipped) and appends them to a preallocated GPU buffer, so training can start
    while data preparation is still running.
    """

    def __init__(self, root, batch, device, capacity_bytes, seed=0, scan_every=30):
        self.root, self.batch, self.device = root, batch, device
        self.cap = capacity_bytes // RECORD_DTYPE.itemsize
        self.data = torch.empty((self.cap, RECORD_DTYPE.itemsize), dtype=torch.uint8, device=device)
        self.n = 0
        self.loaded = set()
        self.sources = {}
        self.full = False
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        self.scan_every = scan_every
        self.lock = threading.Lock()
        threading.Thread(target=self._scan_loop, daemon=True).start()

    def _scan_once(self):
        paths = sorted(p for p in glob.glob(os.path.join(self.root, "**", "train_*.npy.zst"), recursive=True) if ".part" not in p)
        stream = torch.cuda.Stream(device=self.device)
        for p in paths:
            if p in self.loaded or self.full:
                continue
            raw = read_shard(p).view(np.uint8).reshape(-1, RECORD_DTYPE.itemsize)
            k = min(len(raw), self.cap - self.n)
            if k <= 0:
                self.full = True
                break
            with torch.cuda.stream(stream):
                self.data[self.n : self.n + k].copy_(torch.from_numpy(np.ascontiguousarray(raw[:k])).pin_memory(), non_blocking=True)
            stream.synchronize()
            with self.lock:
                self.n += k
            src = os.path.basename(os.path.dirname(p))
            self.sources[src] = self.sources.get(src, 0) + k
            self.loaded.add(p)
            if k < len(raw):
                self.full = True

    def _scan_loop(self):
        while not self.full:
            try:
                self._scan_once()
            except Exception as e:  # a shard being replaced mid-read; retry next scan
                print("[loader] scan error", e, flush=True)
            time.sleep(self.scan_every)

    def wait_for(self, n):
        while self.n < n:
            time.sleep(5)

    def next(self):
        idx = torch.randint(0, self.n, (self.batch,), device=self.data.device, generator=self.gen)
        return rows_to_batch(self.data[idx])


def style_weights(b, a):
    """Per-sample policy-loss weight encoding the aggressive / gambit style."""
    res = b["result"].long()
    w = torch.tensor([a.w_loss, a.w_draw, a.w_win], device=res.device)[res]
    elo = b["elo"].float()
    w = w * ((elo - a.elo_floor) / (a.elo_full - a.elo_floor)).clamp(0.25, 1.0)
    flags = b["flags"].long()
    gambit_open = ((flags & 1) == 1) & (b["ply"].long() < 40)
    w = torch.where(gambit_open, w * a.w_gambit, w)
    sac_ok = ((flags >> 2) & 1 == 1) & (res >= 1)
    w = torch.where(sac_ok, w * a.w_sac, w)
    return w / w.mean()


def _cosine(step, a, horizon):
    if step < a.warmup:
        return a.lr * step / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, horizon - a.warmup))
    return a.lr * (a.lr_min_frac + (1 - a.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * p)))


def lr_at(step, a):
    """Warmup + cosine over --cosine-steps (default --steps). With --decay-start S, from step S the lr instead
    follows a fresh half-cosine from its value at S down to the floor at --steps (a cool-down that ends a run early)."""
    horizon = a.cosine_steps or a.steps
    if not a.decay_start or step < a.decay_start:
        return _cosine(step, a, horizon)
    lr0, lo = _cosine(a.decay_start, a, horizon), a.lr * a.lr_min_frac
    p = min(1.0, (step - a.decay_start) / max(1, a.steps - a.decay_start))
    return lo + (lr0 - lo) * 0.5 * (1 + math.cos(math.pi * p))


@torch.no_grad()
def evaluate(model, val, device, n=100_000, bs=4096):
    model.eval()
    tot = dict(pce=0.0, vce=0.0, top1=0.0, vacc=0.0, n=0)
    rng = np.random.default_rng(123)
    idx = rng.choice(len(val), min(n, len(val)), replace=False)
    for s in range(0, len(idx), bs):
        b = to_torch(val[np.sort(idx[s : s + bs])], device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, v = model(b["board"], b["castle"], b["ep"], b["hmc"])
        logits, v = logits.float(), v.float()
        tgt, res = b["move"].long(), b["result"].long()
        m = len(tgt)
        tot["pce"] += F.cross_entropy(logits, tgt, reduction="sum").item()
        tot["vce"] += F.cross_entropy(v, res, reduction="sum").item()
        tot["top1"] += (logits.argmax(1) == tgt).sum().item()
        tot["vacc"] += (v.argmax(1) == res).sum().item()
        tot["n"] += m
    model.train()
    return {k: tot[k] / tot["n"] for k in ("pce", "vce", "top1", "vacc")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--puzzles", default="")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr-min-frac", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--cosine-steps", type=int, default=0, help="horizon of the main cosine (default: --steps)")
    ap.add_argument("--decay-start", type=int, default=0, help="start a cool-down to --steps at this step (0 = off)")
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--w-win", type=float, default=1.0)
    ap.add_argument("--w-draw", type=float, default=0.6)
    ap.add_argument("--w-loss", type=float, default=0.4)
    ap.add_argument("--w-gambit", type=float, default=1.5)
    ap.add_argument("--w-sac", type=float, default=2.0)
    ap.add_argument("--elo-floor", type=float, default=1600)
    ap.add_argument("--elo-full", type=float, default=2400)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--init", default="", help="initialise weights from this checkpoint (fine-tuning)")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--attn-bias", type=int, default=0)
    ap.add_argument("--gpu-data-gb", type=float, default=20.0, help="GPU memory reserved for the dataset")
    ap.add_argument("--min-positions", type=int, default=20_000_000, help="wait for this many positions before training")
    ap.add_argument("--val", default="/content/data/shards/elite-2025-11/val_*.npy.zst")
    a = ap.parse_args()

    os.makedirs(a.run, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.time()
    while not glob.glob(a.val):
        time.sleep(10)
    val = load_shards(a.val)
    print(f"[train] {len(val):,} val positions from {a.val}", flush=True)
    puzzles = json.load(open(a.puzzles)) if a.puzzles else []

    cfg = dict(d=a.d, layers=a.layers, heads=a.heads, attn_bias=bool(a.attn_bias))
    model = build(cfg).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "square" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "square" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95), fused=True)

    step = 0
    latest = os.path.join(a.run, "latest.pt")
    if os.path.exists(latest):
        ck = torch.load(latest, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"[train] resumed at step {step}", flush=True)
    elif a.init:
        ck = torch.load(a.init, map_location=device)
        model.load_state_dict(ck["model"])
        print(f"[train] initialised from {a.init}", flush=True)
    json.dump({**vars(a), "params": nparams}, open(os.path.join(a.run, "config.json"), "w"), indent=1)

    fwd = torch.compile(model) if a.compile else model
    loader = GPULoader(a.data, a.batch, device, capacity_bytes=int(a.gpu_data_gb * 1e9), seed=step + 1)
    loader.wait_for(a.min_positions)
    print(f"[train] starting with {loader.n:,} positions on GPU after {time.time()-t0:.0f}s (capacity {loader.cap:,})", flush=True)
    mlog = open(os.path.join(a.run, "metrics.jsonl"), "a")

    def log(d):
        d = {"t": time.time(), "step": step, "positions": step * a.batch, **d}
        mlog.write(json.dumps(d) + "\n")
        mlog.flush()
        print("[train]", json.dumps(d), flush=True)

    def save(tag=None):
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg}
        torch.save(ck, latest + ".tmp")
        os.replace(latest + ".tmp", latest)
        if tag:
            torch.save({"model": model.state_dict(), "step": step, "cfg": cfg}, os.path.join(a.run, f"ckpt_{tag}.pt"))

    def full_eval():
        ev = evaluate(model, val, device)
        if puzzles:
            solved = solve_rate(model, puzzles, device)
            ev["puzzle_solve"] = float(solved.mean())
            ev["puzzle_elo"] = puzzle_elo([p["rating"] for p in puzzles], solved)
        log({"kind": "eval", **ev, "data_positions": loader.n, "sources": len(loader.sources)})

    if step == 0:
        full_eval()
    acc = dict(loss=0.0, pce=0.0, vce=0.0, n=0)
    tl = time.time()
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        b = loader.next()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, v = fwd(b["board"], b["castle"], b["ep"], b["hmc"])
        logits, v = logits.float(), v.float()
        w = style_weights(b, a)
        pce = (F.cross_entropy(logits, b["move"].long(), reduction="none") * w).mean()
        vce = F.cross_entropy(v, b["result"].long())
        loss = pce + a.value_weight * vce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        acc["loss"] += loss.item() if step % 50 == 0 else 0.0
        if step % 50 == 0:
            acc["pce"] += pce.item()
            acc["vce"] += vce.item()
            acc["n"] += 1
        if step % a.log_every == 0:
            dt = time.time() - tl
            n = max(1, acc["n"])
            log({"kind": "train", "loss": acc["loss"] / n, "pce_w": acc["pce"] / n, "vce": acc["vce"] / n,
                 "lr": lr_at(step, a), "gnorm": float(gn), "pos_per_s": a.log_every * a.batch / dt, "data_positions": loader.n})
            acc = dict(loss=0.0, pce=0.0, vce=0.0, n=0)
            tl = time.time()
        if step % a.ckpt_every == 0 or step == a.steps:
            save(tag=str(step) if (step % (a.ckpt_every * 2) == 0 or step == a.steps) else None)
        if step % a.eval_every == 0 or step == a.steps:
            full_eval()
            tl = time.time()
    save(tag="final")
    log({"kind": "done"})


if __name__ == "__main__":
    main()
