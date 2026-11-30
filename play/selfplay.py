"""Self-play on this machine: one model plays itself from human openings and every game is saved for review.

All games are advanced together, so each search call evaluates many boards per batch (fast on MPS/CUDA).
Openings: the first 6 plies of distinct human games from a validation shard (both sides then play by search).
python play/selfplay.py --model ft-r3b --games 96 --sims 400 --out play/games/selfplay.jsonl
"""
import argparse
import json
import os
import sys
import time

import chess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "play"))
from match import MAX_PLIES, STYLES, openings_from_val  # noqa: E402
from search import search, subtree  # noqa: E402
from server import DEVICE, evaluator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ft-r3b")
    ap.add_argument("--games", type=int, default=96)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--style", default="aggressive")
    ap.add_argument("--val", default=os.path.join(ROOT, "scratch_val", "val_0000.npy.zst"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "play", "games", "selfplay.jsonl"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ev = evaluator(a.model)
    games = []
    for o in openings_from_val(a.val, a.games, seed=a.seed):
        b = chess.Board()
        for u in o:
            b.push_uci(u)
        games.append({"board": b, "opening": o, "trees": {}, "done": False})
    print(f"{len(games)} games, {a.model}, {a.sims} sims, {a.style}, device {DEVICE}", flush=True)
    t0, finished = time.time(), 0
    while True:
        live = [g for g in games if not g["done"]]
        for g in live:
            b = g["board"]
            if b.is_game_over(claim_draw=True) or b.ply() >= MAX_PLIES:
                g["done"] = True
                res = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
                rec = {"model": a.model, "sims": a.sims, "style": a.style, "result": res,
                       "termination": "checkmate" if b.is_checkmate() else "draw" if res == "1/2-1/2" else "other",
                       "plies": b.ply(), "moves": [m.uci() for m in b.move_stack]}
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                finished += 1
        live = [g for g in games if not g["done"]]
        if not live:
            break
        roots = []
        for g in live:  # reuse the side-to-move's tree from its previous move, descended by the opponent's reply
            t = g["trees"].get(g["board"].turn)
            roots.append(subtree(*t, g["board"].peek()) if t else None)
        out, rts = search(ev, [g["board"] for g in live], a.sims, style=STYLES[a.style], c_puct=1.0, rep=True,
                          roots=roots, return_roots=True)
        for g, (mv, n, _), r in zip(live, out, rts):
            k = int(np.argmax(n))
            g["trees"][g["board"].turn] = (r, k)
            g["board"].push(mv[k])
        ply = max(g["board"].ply() for g in live)
        if ply % 10 == 0:
            print(f"{time.time() - t0:6.0f}s  max ply {ply}  live {len(live)}  finished {finished}", flush=True)
    print(f"done: {finished} games in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
