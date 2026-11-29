"""Seconds per move for one game at a time (no batching across games), to compare with Stockfish's 0.1 s/move.
Usage: python bench_search.py <ckpt> <sims> [extra flags: rep adaptive]"""
import json
import sys
import time

sys.path.insert(0, "src")
import chess
import numpy as np
import torch

from match import load_model
from search import AGGRESSIVE, Evaluator, search, subtree

ck, sims = sys.argv[1], int(sys.argv[2])
extra = {k: True for k in sys.argv[3:]}
dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
ev = Evaluator(load_model(ck, dev), dev)
b = chess.Board()
for u in "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5".split():
    b.push_uci(u)
search(ev, [b], 32, style=AGGRESSIVE)  # warm-up
times, tree = [], None
for ply in range(40):
    if b.is_game_over():
        break
    t = time.time()
    root = subtree(*tree, b.peek()) if tree else None
    out, rts = search(ev, [b], sims, style=AGGRESSIVE, c_puct=1.0, roots=[root], return_roots=True, **extra)
    k = int(np.argmax(out[0][1]))
    times.append(time.time() - t)
    tree = (rts[0], k)
    b.push(out[0][0][k])
    # opponent: same engine without keeping its tree
    if b.is_game_over():
        break
    o = search(ev, [b], sims, style=AGGRESSIVE, c_puct=1.0)
    b.push(o[0][0][int(np.argmax(o[0][1]))])
print(json.dumps({"ckpt": ck, "sims": sims, "extra": list(extra), "moves": len(times),
                  "sec_per_move_mean": float(np.mean(times)), "sec_per_move_median": float(np.median(times))}))
