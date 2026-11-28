"""Replay filtered games (TSV from filter_pgn.py) into position-record shards.

Usage: python build_shards.py games.tsv.zst out_dir [--max-games N] [--workers 12] [--shard-positions 4000000]
Writes out_dir/train_XXXX.npy.zst and out_dir/val_XXXX.npy.zst (every 100th game goes to val).
"""
import argparse
import io
import os
import sys
import time
from multiprocessing import Pool

import chess
import numpy as np
import zstandard as zstd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from encoding import RECORD_DTYPE, bbs_to_nibbles, bitboards, meta, move_index  # noqa: E402

VALS = [1, 3, 3, 5, 9, 0]


def encode_game(line: str):
    p = line.rstrip("\n").split("\t")
    we, be, result, gambit, moves = int(p[0]), int(p[1]), p[2], int(p[8]), p[9].split()
    if result == "1-0":
        res_w = 2
    elif result == "0-1":
        res_w = 0
    else:
        res_w = 1
    board = chess.Board()
    bbs, metas, mvs, mat = [], [], [], []
    try:
        for san in moves:
            mv = board.parse_san(san)
            b = bitboards(board)
            bbs.append(b)
            metas.append(meta(board))
            mvs.append(move_index(mv, board.turn))
            own = sum(VALS[k] * b[k].bit_count() for k in range(6))
            opp = sum(VALS[k] * b[6 + k].bit_count() for k in range(6))
            mat.append(own - opp)
            board.push(mv)
    except ValueError:
        if len(bbs) < 10:
            return None
    mate = board.is_checkmate()
    n = len(bbs)
    rec = np.zeros(n, dtype=RECORD_DTYPE)
    rec["move"] = mvs
    m = np.array(metas, dtype=np.int32)
    rec["castle"], rec["ep"], rec["hmc"] = m[:, 0], m[:, 1], m[:, 2]
    ply = np.arange(n)
    white = ply % 2 == 0
    rec["ply"] = ply
    rec["elo"] = np.where(white, we, be)
    rec["result"] = np.where(white, res_w, 2 - res_w)
    # material balance from white's view per ply, then sacrifice detection from the mover's view
    matw = np.array(mat) * np.where(white, 1, -1)
    sac = np.zeros(n, dtype=bool)
    for i in range(n - 6):
        s = 1 if white[i] else -1
        before = s * matw[i]
        after = s * matw[i + 1 : i + 7]  # positions after this move (balance from the mover's view)
        if after[2:].max() <= before - 2:  # still >=2 down 3..6 plies later
            sac[i] = True
    flags = np.full(n, gambit, dtype=np.uint8) | (np.uint8(2) if mate else np.uint8(0)) | (sac.astype(np.uint8) << 2)
    rec["flags"] = flags
    return np.array(bbs, dtype=np.uint64), rec


def encode_chunk(lines):
    bbs_l, rec_l = [], []
    for ln in lines:
        r = encode_game(ln)
        if r is not None:
            bbs_l.append(r[0])
            rec_l.append(r[1])
    if not rec_l:
        return None
    rec = np.concatenate(rec_l)
    rec["board"] = bbs_to_nibbles(np.concatenate(bbs_l))
    return rec


def write_shard(arr, path):
    buf = io.BytesIO()
    np.save(buf, arr)
    with open(path + ".tmp", "wb") as f:
        f.write(zstd.ZstdCompressor(level=3, threads=4).compress(buf.getvalue()))
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard-positions", type=int, default=4_000_000)
    ap.add_argument("--chunk", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def chunks():
        train, val = [], []
        reader = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(args.src, "rb")), encoding="utf-8")
        for i, ln in enumerate(reader):
            if args.max_games and i >= args.max_games:
                break
            (val if i % 100 == 0 else train).append(ln)
            if len(train) >= args.chunk:
                yield "train", train
                train = []
            if len(val) >= args.chunk:
                yield "val", val
                val = []
        if train:
            yield "train", train
        if val:
            yield "val", val

    bufs = {"train": [], "val": []}
    counts = {"train": 0, "val": 0}
    nshard = {"train": 0, "val": 0}
    t0, total = time.time(), 0

    def flush(split, force=False):
        if not bufs[split] or (not force and counts[split] < args.shard_positions):
            return
        arr = np.concatenate(bufs[split])
        write_shard(arr, os.path.join(args.out, f"{split}_{nshard[split]:04d}.npy.zst"))
        nshard[split] += 1
        bufs[split], counts[split] = [], 0

    gen = chunks()
    split_queue = []

    def lines_only():
        for split, lines in gen:
            split_queue.append(split)
            yield lines

    with Pool(args.workers) as pool:
        for rec in pool.imap(encode_chunk, lines_only(), chunksize=1):
            split = split_queue.pop(0)
            if rec is None:
                continue
            bufs[split].append(rec)
            counts[split] += len(rec)
            total += len(rec)
            flush(split)
            if total and total % 1_000_000 < len(rec):
                print(f"[shards] {total:,} positions {total/(time.time()-t0):,.0f} pos/s", flush=True)
    flush("train", True)
    flush("val", True)
    print(f"[shards] DONE {total:,} positions in {time.time()-t0:,.0f}s; shards train={nshard['train']} val={nshard['val']}")


if __name__ == "__main__":
    main()
