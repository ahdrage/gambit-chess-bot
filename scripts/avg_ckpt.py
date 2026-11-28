"""Average the weights of several checkpoints and compare puzzle Elo (policy only) of each input and the average.

Usage: python scripts/avg_ckpt.py out.pt in1.pt in2.pt ... [--puzzles data/puzzles_eval.json]
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import build  # noqa: E402
from puzzles import puzzle_elo, solve_rate  # noqa: E402


def score(sd, cfg, puzzles, device):
    m = build(cfg).to(device)
    m.load_state_dict(sd)
    solved = solve_rate(m.eval(), puzzles, device)
    return puzzle_elo([p["rating"] for p in puzzles], solved), float(solved.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--puzzles", default="data/puzzles_eval.json")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    puzzles = json.load(open(a.puzzles))
    cks = [torch.load(p, map_location="cpu") for p in a.inputs]
    cfg = cks[-1]["cfg"]
    for p, ck in zip(a.inputs, cks):
        print(f"{os.path.basename(p)}: puzzle Elo {score(ck['model'], cfg, puzzles, device)}", flush=True)
    avg = {k: (sum(ck["model"][k].float() for ck in cks) / len(cks)).to(v.dtype) if v.is_floating_point() else v
           for k, v in cks[-1]["model"].items()}
    print(f"average: puzzle Elo {score(avg, cfg, puzzles, device)}", flush=True)
    torch.save({"model": avg, "step": cks[-1].get("step"), "cfg": cfg, "averaged": a.inputs}, a.out)


if __name__ == "__main__":
    main()
