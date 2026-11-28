"""Lichess puzzle evaluation: the model must find every solution move (policy argmax, no search)."""
import csv
import io
import json
import math
import random

import chess
import numpy as np
import torch

from encoding import board_record, legal_indices


def sample_puzzles(csv_zst_path, n=4000, lo=600, hi=3000, seed=0):
    import zstandard as zstd

    rnd = random.Random(seed)
    buckets = {}
    width = 100
    reader = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(csv_zst_path, "rb")), encoding="utf-8")
    for row in csv.DictReader(reader):
        r = int(row["Rating"])
        if r < lo or r >= hi or int(row["RatingDeviation"]) > 90 or int(row["NbPlays"]) < 500:
            continue
        b = (r - lo) // width
        lst = buckets.setdefault(b, [])
        if len(lst) < 4 * n // ((hi - lo) // width):
            lst.append({"fen": row["FEN"], "moves": row["Moves"].split(), "rating": r, "themes": row["Themes"]})
    per = n // len(buckets)
    out = []
    for b in sorted(buckets):
        out += rnd.sample(buckets[b], min(per, len(buckets[b])))
    return out


@torch.no_grad()
def policy_best(model, boards, device):
    recs = np.concatenate([board_record(b) for b in boards])
    t = lambda k: torch.from_numpy(np.ascontiguousarray(recs[k])).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, _ = model(t("board"), t("castle"), t("ep"), t("hmc"))
    logits = logits.float().cpu().numpy()
    out = []
    for i, b in enumerate(boards):
        moves, idx = legal_indices(b)
        out.append(moves[int(np.argmax(logits[i, idx]))])
    return out


def solve_rate(model, puzzles, device, batch=512):
    model.eval()
    solved = np.zeros(len(puzzles), dtype=bool)
    for s in range(0, len(puzzles), batch):
        chunk = puzzles[s : s + batch]
        boards, alive = [], []
        for j, p in enumerate(chunk):
            b = chess.Board(p["fen"])
            b.push_uci(p["moves"][0])
            boards.append(b)
            alive.append(True)
        step = 1
        while any(alive):
            act = [j for j in range(len(chunk)) if alive[j]]
            picks = policy_best(model, [boards[j] for j in act], device)
            for j, mv in zip(act, picks):
                sol = chess.Move.from_uci(chunk[j]["moves"][step])
                last = step == len(chunk[j]["moves"]) - 1
                b = boards[j]
                ok = mv == sol
                if not ok and last:
                    b.push(mv)
                    ok = b.is_checkmate()
                    b.pop()
                if not ok:
                    alive[j] = False
                    continue
                if last:
                    solved[s + j] = True
                    alive[j] = False
                    continue
                b.push(sol)
                b.push_uci(chunk[j]["moves"][step + 1])
            step += 2
    model.train()
    return solved


def puzzle_elo(ratings, solved):
    """Rating R maximising the likelihood of P(solve) = 1 / (1 + 10^((r - R)/400))."""
    ratings = np.asarray(ratings, float)
    solved = np.asarray(solved, float)
    best, best_ll = None, -1e18
    for R in np.arange(200, 3600, 5):
        p = 1 / (1 + 10 ** ((ratings - R) / 400))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        ll = (solved * np.log(p) + (1 - solved) * np.log(1 - p)).sum()
        if ll > best_ll:
            best, best_ll = R, ll
    return float(best)


if __name__ == "__main__":
    import sys

    ps = sample_puzzles(sys.argv[1], n=int(sys.argv[3]) if len(sys.argv) > 3 else 4000)
    json.dump(ps, open(sys.argv[2], "w"))
    print(len(ps), "puzzles; mean rating", sum(p["rating"] for p in ps) / len(ps))
