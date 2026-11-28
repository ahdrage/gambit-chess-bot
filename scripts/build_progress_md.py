"""Write PROGRESS.md: an auto-generated snapshot of every run's evals, every match and the compute spend.

Sources: runs/*/metrics.jsonl and config.json (from src/train.py), runs/*/matches/*.json (src/match.py),
logs/balance.jsonl (colab usage). Usage: python scripts/build_progress_md.py
"""
import datetime as dt
import glob
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
START_BALANCE, BUDGET = 406.89, 284.8


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    out = ["# Progress (auto-generated)", "",
           f"Updated {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC by `scripts/build_progress_md.py`. "
           "The narrative, decisions and interpretation are in [RESEARCH_LOG.md](RESEARCH_LOG.md).", ""]

    bal = rows(os.path.join(ROOT, "logs", "balance.jsonl")) if os.path.exists(os.path.join(ROOT, "logs", "balance.jsonl")) else []
    if bal:
        spent = START_BALANCE - bal[-1]["balance"]
        out += ["## Compute", "", f"- Spent **{spent:.1f}** of the {BUDGET} unit budget ({100 * spent / BUDGET:.0f}%), "
                f"balance {bal[-1]['balance']:.2f} at {utc(bal[-1]['t'])} UTC; current burn {bal[-1].get('rate', 0)} units/h.", ""]

    out += ["## Training runs", "", "| run | model | params | last step | positions | puzzle Elo | val top-1 | value CE | status |",
            "|---|---|---|---|---|---|---|---|---|"]
    histories = []
    for path in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "metrics.jsonl")), key=os.path.getmtime):
        run = os.path.basename(os.path.dirname(path))
        cfg_p = os.path.join(os.path.dirname(path), "config.json")
        cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
        rs = rows(path)
        ev = [r for r in rs if r.get("kind") == "eval"]
        tr = [r for r in rs if r.get("kind") == "train"]
        done = any(r.get("kind") == "done" for r in rs)
        last = ev[-1] if ev else {}
        step = tr[-1]["step"] if tr else 0
        pos = tr[-1].get("positions", 0) if tr else 0
        status = "done" if done else f"running ({tr[-1].get('pos_per_s', 0):.0f} pos/s)" if tr else "starting"
        out.append(f"| {run} | d{cfg.get('d', '?')} L{cfg.get('layers', '?')} | {cfg.get('params', 0) / 1e6:.1f}M | {step:,} | "
                   f"{pos / 1e6:.0f}M | {last.get('puzzle_elo', 0):.0f} | {100 * last.get('top1', 0):.1f}% | "
                   f"{last.get('vce', 0):.3f} | {status} |")
        if ev:
            h = [f"### {run}", "", "| step | positions | puzzle Elo | top-1 | value CE | time (UTC) |", "|---|---|---|---|---|---|"]
            h += [f"| {r['step']:,} | {r.get('positions', 0) / 1e6:.0f}M | {r.get('puzzle_elo', 0):.0f} | {100 * r.get('top1', 0):.1f}% | "
                  f"{r.get('vce', 0):.3f} | {utc(r['t'])} |" for r in ev]
            histories.append("\n".join(h))
    out += ["", "Puzzle Elo: the puzzle rating solved 50% of the time by the network's top move alone (no search), "
            "on 3,878 Lichess puzzles rated 600–3000.", "", "## Eval history", ""]
    out += [h + "\n" for h in reversed(histories)]

    ms = []
    for f in glob.glob(os.path.join(ROOT, "runs", "*", "matches", "*.json")):
        r = json.load(open(f))
        r["_group"] = f.split(os.sep)[-3]
        ms.append(r)
    ms.sort(key=lambda r: r.get("time", ""), reverse=True)
    out += ["## Matches (newest first)", "",
            "Stockfish 16 is used only as an opponent binary (UCI_LimitStrength, 0.1 s/move); its code was never read. "
            "Each match plays each opening with both colours.", "",
            "| time (UTC) | A | B | games | A score | Elo A−B (95% CI) | draws | A sacrifices/game | A early deficit |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in ms:
        lo, hi = r["elo_ci"]
        sa = r["style"]["a"]
        out.append(f"| {r.get('time', '')[:16].replace('T', ' ')} | {r.get('label_a', '')} | {r.get('label_b', '')} | {r['games']} | "
                   f"{100 * r['score_a']:.1f}% | {r['elo_a_minus_b']:+.0f} ({lo:+.0f}, {hi:+.0f}) | {100 * r['draw_rate']:.0f}% | "
                   f"{sa['sacs_per_game']:.2f} | {100 * sa['early_deficit_rate']:.0f}% |")
    open(os.path.join(ROOT, "PROGRESS.md"), "w").write("\n".join(out) + "\n")
    print(f"PROGRESS.md: {len(histories)} runs, {len(ms)} matches")


if __name__ == "__main__":
    main()
