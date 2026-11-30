"""Rating history vs Stockfish: one estimate per milestone, fitted from all of its Stockfish matches.

For each milestone and search setting, the rating R maximises the likelihood of the observed match scores under
the logistic Elo model, with each opponent at its UCI_Elo level (Stockfish 16, UCI_LimitStrength, 0.1 s/move).
Matches against full-strength Stockfish have no rating and are reported separately.

Writes docs/elo-history-{light,dark}.svg and the table between the elo-history markers in README.md.
Usage: python scripts/build_elo_history.py
"""
import glob
import json
import math
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")

# (x label line 1, x label line 2, run dir, {series: predicate(filename, match)})
NS = lambda f, d: d["sims"] == 1
S96 = lambda f, d: d["sims"] == 96
MILESTONES = [
    ("r1-small", "82M positions", "r1-small", {"ns": NS, "s96": S96}),
    ("r2 at 60k steps", "61M positions", "r2-60k", {"ns": NS, "s96": S96}),
    ("r2 at 120k steps", "123M positions", "r2-120k", {"ns": NS, "s96": S96, "s400": lambda f, d: d["sims"] == 400}),
    ("r2 final", "236M positions", "r2-final", {"ns": NS, "s400": lambda f, d: f == "sf2900-s400-aggressive.json"}),
    ("r2 final", "+ tuned search", "r2-final",
     {"s400": lambda f, d: f in ("sf2900-s400-tuned.json", "sf3190-s400-tuned.json")}),
    ("r3b", "359M positions", "r3b", {"ns": NS, "s400": lambda f, d: d["sims"] == 400 and "-best" in f}),
]
FULL = {"r2-final": "sffull-s400-tuned.json", "r3b": "sffull-s400-best.json"}

SERIES = [  # fixed categorical order: slot 1 blue, slot 2 orange, slot 3 aqua
    ("s400", "Search, 400 simulations", {"light": "#2a78d6", "dark": "#3987e5"}),
    ("ns", "Network alone (no search)", {"light": "#eb6834", "dark": "#d95926"}),
    ("s96", "Search, 96 simulations", {"light": "#1baf7a", "dark": "#199e70"}),
]
THEME = {
    "light": {"surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e6e5e1"},
    "dark": {"surface": "#1a1a19", "text": "#f0efec", "muted": "#c3c2b7", "grid": "#33332f"},
}


def fit(ms):
    """Maximum-likelihood rating and its standard error from [(level, games, score)]."""
    def ll(r):
        t = 0.0
        for lvl, n, s in ms:
            e = min(max(1 / (1 + 10 ** ((lvl - r) / 400)), 1e-12), 1 - 1e-12)
            t += n * (s * math.log(e) + (1 - s) * math.log(1 - e))
        return t
    r = max(range(800, 4200), key=ll)
    info = sum(n * (e := 1 / (1 + 10 ** ((lvl - r) / 400))) * (1 - e) for lvl, n, _ in ms) * (math.log(10) / 400) ** 2
    return r, 1 / math.sqrt(info)


def collect():
    rows = []
    for l1, l2, run, preds in MILESTONES:
        files = sorted(glob.glob(os.path.join(ROOT, "runs", run, "matches", "sf*.json")))
        row = {"l1": l1, "l2": l2, "run": run, "pts": {}}
        for key, pred in preds.items():
            ms, src = [], []
            for f in files:
                d = json.load(open(f))
                lvl = d["b"].split(":")[1]
                if lvl == "full" or not pred(os.path.basename(f), d):
                    continue
                ms.append((int(lvl), d["games"], d["score_a"]))
                src.append(f"{d['score_a']:.1%} vs {lvl}")
            if ms:
                r, se = fit(ms)
                row["pts"][key] = {"r": r, "ci": 1.96 * se, "src": src}
        if row["pts"]:
            rows.append(row)
    # full-strength Stockfish score for the milestone that has it (last milestone of that run)
    for run, fn in FULL.items():
        p = os.path.join(ROOT, "runs", run, "matches", fn)
        if os.path.exists(p):
            d = json.load(open(p))
            st = d["style"]["a"]
            target = [r for r in rows if r["run"] == run][-1:]
            for r in target:
                r["full"] = f"{d['score_a']:.1%} ({round(st['win_rate'] * d['games'])} W / {round(d['draw_rate'] * d['games'])} D)"
    return rows


def svg(rows, mode):
    th = THEME[mode]
    W, H = 820, 460
    L, R, T, B = 70, 190, 96, 70
    pw, ph = W - L - R, H - T - B
    vals = [p["r"] + s * p["ci"] for row in rows for p in row["pts"].values() for s in (-1, 1)]
    lo, hi = math.floor(min(vals) / 200) * 200, math.ceil(max(vals) / 200) * 200
    x = lambda i: L + (i + 0.5) * pw / len(rows)
    y = lambda v: T + ph * (hi - v) / (hi - lo)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
         f'<rect width="{W}" height="{H}" rx="8" fill="{th["surface"]}"/>',
         f'<text x="{L - 46}" y="30" font-size="17" font-weight="600" fill="{th["text"]}">Estimated rating vs Stockfish 16</text>',
         f'<text x="{L - 46}" y="50" font-size="12.5" fill="{th["muted"]}">Fitted from 100-game matches against Stockfish at fixed '
         f'UCI_Elo levels (0.1 s/move). Bars: 95% intervals.</text>']
    lx = L - 46  # legend row
    for key, name, col in SERIES:
        if not any(key in r["pts"] for r in rows):
            continue
        o.append(f'<line x1="{lx}" y1="72" x2="{lx + 18}" y2="72" stroke="{col[mode]}" stroke-width="2" stroke-linecap="round"/>'
                 f'<circle cx="{lx + 9}" cy="72" r="4" fill="{col[mode]}" stroke="{th["surface"]}" stroke-width="2"/>'
                 f'<text x="{lx + 24}" y="76" font-size="12.5" fill="{th["muted"]}">{name}</text>')
        lx += 24 + 7.2 * len(name) + 22
    for v in range(lo, hi + 1, 200):
        o.append(f'<line x1="{L}" y1="{y(v):.1f}" x2="{L + pw}" y2="{y(v):.1f}" stroke="{th["grid"]}" stroke-width="1"/>'
                 f'<text x="{L - 10}" y="{y(v) + 4:.1f}" font-size="12" text-anchor="end" fill="{th["muted"]}">{v:,}</text>')
    for i, row in enumerate(rows):
        o.append(f'<text x="{x(i):.1f}" y="{T + ph + 22}" font-size="12.5" text-anchor="middle" fill="{th["text"]}">{row["l1"]}</text>'
                 f'<text x="{x(i):.1f}" y="{T + ph + 39}" font-size="11.5" text-anchor="middle" fill="{th["muted"]}">{row["l2"]}</text>')
    for key, name, col in SERIES:
        c = col[mode]
        pts = [(i, row["pts"][key]) for i, row in enumerate(rows) if key in row["pts"]]
        if not pts:
            continue
        if len(pts) > 1:
            d = " ".join(f'{"M" if j == 0 else "L"}{x(i):.1f},{y(p["r"]):.1f}' for j, (i, p) in enumerate(pts))
            o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for i, p in pts:
            x0, y1, y2 = x(i), y(p["r"] + p["ci"]), y(p["r"] - p["ci"])
            o.append(f'<g><title>{name}, {rows[i]["l1"]} ({rows[i]["l2"]}): {p["r"]:,} ± {p["ci"]:.0f} '
                     f'from {", ".join(p["src"])}</title>'
                     f'<line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x0:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="1.5" opacity="0.55"/>'
                     f'<line x1="{x0 - 4:.1f}" y1="{y1:.1f}" x2="{x0 + 4:.1f}" y2="{y1:.1f}" stroke="{c}" stroke-width="1.5" opacity="0.55"/>'
                     f'<line x1="{x0 - 4:.1f}" y1="{y2:.1f}" x2="{x0 + 4:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="1.5" opacity="0.55"/>'
                     f'<circle cx="{x0:.1f}" cy="{y(p["r"]):.1f}" r="4.5" fill="{c}" stroke="{th["surface"]}" stroke-width="2"/></g>')
        # direct labels: first and last value of the series, in text ink beside the mark
        for j, (i, p) in enumerate(pts):
            if j not in (0, len(pts) - 1):
                continue
            last = j == len(pts) - 1
            tx = x(i) + (12 if last else -12)
            o.append(f'<text x="{tx:.1f}" y="{y(p["r"]) + 4:.1f}" font-size="12.5" font-weight="600" '
                     f'text-anchor="{"start" if last else "end"}" fill="{th["text"]}">{p["r"]:,}</text>')
            if last:
                short = {"s400": "400 sims", "ns": "no search", "s96": "96 sims"}[key]
                o.append(f'<text x="{tx:.1f}" y="{y(p["r"]) + 19:.1f}" font-size="11.5" fill="{th["muted"]}">{short}</text>')
    o.append("</svg>")
    return "\n".join(o)


def table(rows):
    fmt = lambda p: f'{p["r"]:,} ± {p["ci"]:.0f}' if p else "–"
    out = ["| model | network alone | search, 96 sims | search, 400 sims | vs full Stockfish 16 (400 sims) |",
           "|---|---|---|---|---|"]
    for r in rows:
        g = r["pts"].get
        out.append(f'| {r["l1"]} ({r["l2"]}) | {fmt(g("ns"))} | {fmt(g("s96"))} | {fmt(g("s400"))} | {r.get("full", "–")} |')
    return "\n".join(out)


def main():
    rows = collect()
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    for mode in ("light", "dark"):
        open(os.path.join(ROOT, "docs", f"elo-history-{mode}.svg"), "w").write(svg(rows, mode))
    block = f"""<!-- elo-history:start (generated by scripts/build_elo_history.py) -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/elo-history-dark.svg">
  <img alt="Estimated rating vs Stockfish 16 per milestone, with and without search" src="docs/elo-history-light.svg">
</picture>

{table(rows)}

Each number is a single rating fitted to all of that milestone's matches against Stockfish 16 at fixed `UCI_Elo`
levels (`UCI_LimitStrength`, 0.1 s/move, 100 games per match), ± a 95% interval. These are engine ratings on
Stockfish's own scale, not human (FIDE or Lichess) ratings. The scale looks compressed at the top at this time control.
Our side searches a fixed number of simulations on an A100 rather than a fixed time per move.
<!-- elo-history:end -->"""
    p = os.path.join(ROOT, "README.md")
    s = open(p).read()
    s = re.sub(r"<!-- elo-history:start.*?<!-- elo-history:end -->", lambda m: block, s, flags=re.S)
    open(p, "w").write(s)
    print(table(rows))


if __name__ == "__main__":
    main()
