"""Rank self-play games by how sacrificial and decisive they are, and write the best for the replay page.

A sacrifice: the mover's material balance drops by 2+ points with that move and stays at least 2 below its
level before the move for the next 6 plies (so a trade or a recapture does not count). Only while at least 30
points of pieces (excluding pawns) are on the board, and not when a promotion happens in that window. The score favours the
eventual winner's sacrifices (by size), how far behind on material the winner was, and checkmate finishes.
python play/find_sacs.py play/games/selfplay-ft-r3b.jsonl --top 12
"""
import argparse
import json
import os
import sys

import chess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from encoding import PIECE_VALUE  # noqa: E402
from match import material_balance  # noqa: E402

NAMES = {1: "pawn", 3: "minor piece", 5: "rook", 9: "queen"}


def analyse(rec):
    b = chess.Board()
    bal, fens, sans, promo, pieces = [material_balance(b, chess.WHITE)], [b.fen()], [], [], []
    for u in rec["moves"]:
        mv = chess.Move.from_uci(u)
        sans.append(b.san(mv))
        promo.append(mv.promotion is not None)
        pieces.append(sum(PIECE_VALUE[p.piece_type] for p in b.piece_map().values() if p.piece_type != chess.PAWN))
        b.push(mv)
        bal.append(material_balance(b, chess.WHITE))
        fens.append(b.fen())
    n = len(rec["moves"])
    sacs = []
    for i in range(6, n):
        sign = 1 if i % 2 == 0 else -1  # ply i is played by white when i is even
        before = sign * bal[i]
        nxt = [sign * x for x in bal[i + 1 : i + 8]]
        if len(nxt) < 7 and not (b.is_checkmate() and i + len(nxt) == n):
            continue
        if pieces[i] < 30 or any(promo[i : i + 8]):  # middlegame only; a promotion is not a sacrifice
            continue
        drop = before - max(nxt[1:]) if len(nxt) > 1 else before - nxt[0]
        if drop >= 2 and (not sacs or sacs[-1]["ply"] < i - 1 or sacs[-1]["side"] != sign):
            sacs.append({"ply": i, "side": sign, "drop": drop, "san": sans[i]})
    res = rec["result"]
    winner = 1 if res == "1-0" else -1 if res == "0-1" else 0
    win_sacs = [s for s in sacs if s["side"] == winner]
    # how far behind the winner was in the middlegame (endgame promotion races excluded)
    # (a deficit counts only if it lasts 4 plies, so the middle of an exchange is not one)
    deficit = max([0] + [min(-winner * x for x in bal[i + 1 : i + 5]) for i in range(n - 4) if pieces[i] >= 30]) if winner else 0
    mate = res != "1/2-1/2" and rec.get("termination") == "checkmate"
    score = (sum(s["drop"] for s in win_sacs) + 1.5 * deficit + (6 if mate else 0) + 2 * len(win_sacs)
             - max(0, n - 120) * 0.05) if winner else 0.3 * sum(s["drop"] for s in sacs)
    return {"score": round(score, 1), "result": res, "mate": mate, "plies": n, "deficit": deficit,
            "sacs": sacs, "win_sacs": len(win_sacs), "sans": sans, "fens": fens, "moves": rec["moves"],
            "balance": bal, "model": rec["model"], "sims": rec["sims"]}


def pgn(g, event="Gambit bot self-play"):
    out = [f'[Event "{event}"]', f'[White "{g["model"]} ({g["sims"]} sims)"]', f'[Black "{g["model"]} ({g["sims"]} sims)"]',
           f'[Result "{g["result"]}"]', ""]
    body = []
    for i, s in enumerate(g["sans"]):
        body.append((f"{i // 2 + 1}. " if i % 2 == 0 else "") + s)
    return "\n".join(out) + " ".join(body) + " " + g["result"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games", nargs="+")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(ROOT, "play", "games", "best.json"))
    a = ap.parse_args()
    gs = [analyse(json.loads(l)) for f in a.games for l in open(f) if l.strip()]
    uniq = {}  # different openings can transpose into the same game
    for g in gs:
        uniq.setdefault((g["fens"][-1], g["plies"]), g)
    gs = sorted(uniq.values(), key=lambda g: -g["score"])
    dec = sum(g["result"] != "1/2-1/2" for g in gs)
    print(f"{len(gs)} games: {dec} decisive, {sum(g['mate'] for g in gs)} checkmates, "
          f"{sum(len(g['sacs']) for g in gs)} sacrifices")
    for k, g in enumerate(gs[: a.top]):
        sac = ", ".join(f"{(s['ply'] // 2) + 1}{'.' if s['ply'] % 2 == 0 else '...'}{s['san']} (-{s['drop']})" for s in g["sacs"])
        print(f"#{k} score {g['score']} {g['result']} {'mate' if g['mate'] else ''} plies {g['plies']} "
              f"winner deficit {g['deficit']} | {sac}")
    json.dump(gs[: a.top], open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
