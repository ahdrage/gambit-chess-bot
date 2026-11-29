"""Play matches between two players (checkpoint + search settings) and report strength and style.

Openings come from human games in a validation shard (first OPEN_PLIES plies), each played with both colours.
python match.py --a ckptA.pt --b ckptB.pt --games 200 --sims 64 --style-a aggressive --style-b neutral --out result.json
"""
import argparse
import io
import json
import math
import time

import chess
import numpy as np
import torch
import zstandard as zstd

from encoding import PIECE_VALUE, index_to_move
from model import build
from search import AGGRESSIVE, BOLD, NEUTRAL, RECKLESS, Evaluator, Style, search, subtree

STYLES = {"aggressive": AGGRESSIVE, "neutral": NEUTRAL, "reckless": RECKLESS, "bold": BOLD}
OPEN_PLIES = 6
MAX_PLIES = 300


class EnginePool:
    """A pool of UCI engine processes used purely as opponents (we never read their code).

    spec: "stockfish:1600" -> UCI_LimitStrength with UCI_Elo=1600; "stockfish:full" -> no limit.
    """

    def __init__(self, spec, workers=8, movetime=0.1, binary="/usr/games/stockfish"):
        import chess.engine
        from concurrent.futures import ThreadPoolExecutor

        name, _, level = spec.partition(":")
        self.label = spec
        self.limit = chess.engine.Limit(time=movetime)
        self.engines = []
        for _ in range(workers):
            e = chess.engine.SimpleEngine.popen_uci(binary)
            opts = {"Threads": 1, "Hash": 16}
            if level and level != "full":
                opts.update({"UCI_LimitStrength": True, "UCI_Elo": int(level)})
            e.configure(opts)
            self.engines.append(e)
        self.pool = ThreadPoolExecutor(workers)

    def moves(self, boards):
        # each engine handles every len(engines)-th board, sequentially, so one process never runs two searches
        def worker(w):
            return [(i, self.engines[w].play(boards[i], self.limit).move) for i in range(w, len(boards), len(self.engines))]

        out = [None] * len(boards)
        for res in self.pool.map(worker, range(len(self.engines))):
            for i, mv in res:
                out[i] = mv
        return out

    def close(self):
        for e in self.engines:
            e.quit()


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    m = build(ck["cfg"]).to(device)
    m.load_state_dict(ck["model"])
    return m.eval()


def openings_from_val(path, n, seed=0):
    """Reconstruct opening move sequences from val records (games are stored ply by ply, ply==0 starts a game)."""
    a = np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(open(path, "rb").read())))
    starts = np.where(a["ply"] == 0)[0]
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    for s in rng.permutation(starts):
        b = chess.Board()
        seq = []
        ok = True
        for k in range(OPEN_PLIES):
            r = a[s + k] if s + k < len(a) else None
            if r is None or r["ply"] != k:
                ok = False
                break
            mv = index_to_move(int(r["move"]), b)
            if mv not in b.legal_moves:
                ok = False
                break
            seq.append(mv.uci())
            b.push(mv)
        key = " ".join(seq)
        if ok and key not in seen:
            seen.add(key)
            out.append(seq)
        if len(out) >= n:
            break
    return out


def material_balance(board, color):
    s = 0
    for p in board.piece_map().values():
        s += PIECE_VALUE[p.piece_type] * (1 if p.color == color else -1)
    return s


def style_stats(balances, color, n_plies):
    """balances[i] = material balance (white's view) before ply i. Counts sacrifices by `color`."""
    sign = 1 if color == chess.WHITE else -1
    bal = [sign * x for x in balances]
    sacs = 0
    early_deficit = False
    for i in range(OPEN_PLIES, n_plies - 6):
        mover_white = i % 2 == 0
        if mover_white != (color == chess.WHITE):
            continue
        before = bal[i]
        after = bal[i + 1 : i + 7]
        if len(after) == 6 and max(after[2:]) <= before - 2:
            sacs += 1
    for i in range(OPEN_PLIES, min(n_plies - 4, 40)):
        if max(bal[i : i + 4]) <= -1 and bal[OPEN_PLIES] >= 0:
            early_deficit = True
            break
    return sacs, early_deficit


def play_match(ev_a, ev_b, style_a, style_b, openings, sims, device, sims_b=None, log=print, opts=None):
    """opts: per side {'a': {...}, 'b': {...}} with search keywords c_puct, fpu and reuse (keep the subtree)."""
    sims_b = sims_b or sims
    opts = opts or {}
    games = []
    for o in openings:
        for a_is_white in (True, False):
            b = chess.Board()
            for u in o:
                b.push_uci(u)
            games.append({"board": b, "a_white": a_is_white, "bal": [], "done": False, "result": None})
    t0 = time.time()
    while True:
        live = [g for g in games if not g["done"]]
        if not live:
            break
        for g in live:
            b = g["board"]
            g["bal"].append(material_balance(b, chess.WHITE))
            if b.is_game_over(claim_draw=True) or b.ply() >= MAX_PLIES:
                g["done"] = True
                g["result"] = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
        live = [g for g in games if not g["done"]]
        # split by side to move before anyone moves, so each game gets exactly one move per pass
        groups = {side: [g for g in live if (g["board"].turn == chess.WHITE) == (g["a_white"] if side == "a" else not g["a_white"])]
                  for side in ("a", "b")}
        for side in ("a", "b"):
            grp = groups[side]
            if not grp:
                continue
            ev, st, sm = (ev_a, style_a, sims) if side == "a" else (ev_b, style_b, sims_b)
            if isinstance(ev, EnginePool):
                picks = ev.moves([g["board"] for g in grp])
            elif sm <= 1:
                res, _ = ev([g["board"] for g in grp])
                picks = [mv[int(np.argmax(pr))] for mv, pr in res]
            else:
                o = dict(opts.get(side, {}))
                reuse = o.pop("reuse", False)
                roots = None
                if reuse:  # descend the kept tree by our last move and the opponent's reply
                    roots = [subtree(*g["tree_" + side], g["board"].peek()) if g.get("tree_" + side) else None for g in grp]
                out, rts = search(ev, [g["board"] for g in grp], sm, style=st, roots=roots, return_roots=True, **o)
                ks = [int(np.argmax(n)) for _, n, _ in out]
                picks = [mv[k] for (mv, _, _), k in zip(out, ks)]
                if reuse:
                    for g, r, k in zip(grp, rts, ks):
                        g["tree_" + side] = (r, k)
            for g, mv in zip(grp, picks):
                g["board"].push(mv)
    # tally
    score_a = 0.0
    stats = {"a": {"sacs": 0, "early_deficit": 0, "wins": 0, "losses": 0, "mates_given": 0}, "b": {"sacs": 0, "early_deficit": 0, "wins": 0, "losses": 0, "mates_given": 0}}
    draws, plies = 0, []
    for g in games:
        r = g["result"]
        white_score = 1.0 if r == "1-0" else 0.0 if r == "0-1" else 0.5
        sa = white_score if g["a_white"] else 1 - white_score
        score_a += sa
        draws += sa == 0.5
        n = len(g["bal"])
        plies.append(n)
        mate = g["board"].is_checkmate()
        for side, white in (("a", g["a_white"]), ("b", not g["a_white"])):
            sc, ed = style_stats(g["bal"], chess.WHITE if white else chess.BLACK, n)
            stats[side]["sacs"] += sc
            stats[side]["early_deficit"] += int(ed)
            s_side = sa if side == "a" else 1 - sa
            stats[side]["wins"] += s_side == 1
            stats[side]["losses"] += s_side == 0
            stats[side]["mates_given"] += int(mate and s_side == 1)
    n = len(games)
    s = score_a / n
    elo = -400 * math.log10(1 / min(max(s, 1e-3), 1 - 1e-3) - 1)
    # 95% interval from the per-game score variance
    var = np.var([(1.0 if g["result"] == "1-0" else 0.0 if g["result"] == "0-1" else 0.5) if g["a_white"] else
                  1 - (1.0 if g["result"] == "1-0" else 0.0 if g["result"] == "0-1" else 0.5) for g in games])
    se = math.sqrt(var / n)
    clamp = lambda v: min(max(v, 1e-3), 1 - 1e-3)
    lo, hi = clamp(s - 1.96 * se), clamp(s + 1.96 * se)
    out = {
        "games": n, "score_a": s, "elo_a_minus_b": elo,
        "elo_ci": [-400 * math.log10(1 / lo - 1), -400 * math.log10(1 / hi - 1)],
        "draw_rate": draws / n, "avg_plies": float(np.mean(plies)),
        "style": {k: {"sacs_per_game": v["sacs"] / n, "early_deficit_rate": v["early_deficit"] / n,
                      "win_rate": v["wins"] / n, "loss_rate": v["losses"] / n, "mates_per_game": v["mates_given"] / n}
                  for k, v in stats.items()},
        "seconds": time.time() - t0,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--openings", type=int, default=100)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--sims-b", type=int, default=0)
    ap.add_argument("--style-a", default="aggressive")
    ap.add_argument("--style-b", default="neutral")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label-a", default="")
    ap.add_argument("--label-b", default="")
    ap.add_argument("--engine-workers", type=int, default=8)
    ap.add_argument("--movetime", type=float, default=0.1)
    for side in ("a", "b"):
        ap.add_argument(f"--cpuct-{side}", type=float, default=1.5)
        ap.add_argument(f"--fpu-{side}", type=float, default=-0.2)
        ap.add_argument(f"--reuse-{side}", type=int, default=0, help="keep the search tree between moves")
        ap.add_argument(f"--rep-{side}", type=int, default=0, help="treat repetitions (incl. game history) as draws")
        ap.add_argument(f"--ptemp-{side}", type=float, default=1.0, help="policy temperature")
        ap.add_argument(f"--adaptive-{side}", type=int, default=0, help="spread simulations by position sharpness")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ev_a = Evaluator(load_model(a.a, device), device)
    if a.b.startswith("stockfish"):
        ev_b = EnginePool(a.b, workers=a.engine_workers, movetime=a.movetime)
    else:
        ev_b = ev_a if a.b == a.a else Evaluator(load_model(a.b, device), device)
    ops = openings_from_val(a.val, a.openings)
    opts = {side: {"c_puct": getattr(a, f"cpuct_{side}"), "fpu": getattr(a, f"fpu_{side}"), "reuse": bool(getattr(a, f"reuse_{side}")),
                   "rep": bool(getattr(a, f"rep_{side}")), "ptemp": getattr(a, f"ptemp_{side}"),
                   "adaptive": bool(getattr(a, f"adaptive_{side}"))}
            for side in ("a", "b")}
    r = play_match(ev_a, ev_b, STYLES[a.style_a], STYLES[a.style_b], ops, a.sims, device, sims_b=a.sims_b or a.sims, opts=opts)
    r.update({"a": a.a, "b": a.b, "sims": a.sims, "sims_b": a.sims_b or a.sims, "style_a": a.style_a, "style_b": a.style_b, "opts": opts,
              "label_a": a.label_a or a.a, "label_b": a.label_b or a.b, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if isinstance(ev_b, EnginePool):
        ev_b.close()
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
