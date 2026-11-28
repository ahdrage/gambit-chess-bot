"""Build the dashboard's data files from runs/*/metrics.jsonl, logs/balance.jsonl and runs/*/matches/*.json.

Writes dashboard/evals.json, dashboard/train.json, dashboard/budget.json, dashboard/matches.json,
each as {"rows": [...], "meta": [...]}.
"""
import datetime as dt
import glob
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
START_BALANCE = 406.89
BUDGET = 284.8
CODE = open(__file__).read()


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    evals, train = [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "metrics.jsonl"))):
        run = os.path.basename(os.path.dirname(path))
        cfg_path = os.path.join(os.path.dirname(path), "config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        model = f"d{cfg.get('d', '?')} L{cfg.get('layers', '?')}" + (f" ({cfg['params']/1e6:.1f}M)" if "params" in cfg else "")
        rows = [json.loads(l) for l in open(path) if l.strip()]
        t0 = rows[0]["t"] if rows else 0
        tr = [r for r in rows if r.get("kind") == "train"]
        for r in rows:
            if r.get("kind") == "eval":
                evals.append({
                    "run": run, "model": model, "step": r["step"], "positions_m": round(r["positions"] / 1e6, 2),
                    "hours": round((r["t"] - t0) / 3600, 3), "time": iso(r["t"]),
                    "puzzle_elo": r.get("puzzle_elo"), "puzzle_solve_pct": round(100 * r.get("puzzle_solve", 0), 2),
                    "move_top1_pct": round(100 * r["top1"], 2), "policy_loss": round(r["pce"], 4),
                    "value_loss": round(r["vce"], 4), "result_acc_pct": round(100 * r["vacc"], 2),
                    "data_positions_m": round(r.get("data_positions", 0) / 1e6, 1),
                })
        stride = max(1, len(tr) // 300)
        for r in tr[::stride] + tr[-1:]:
            train.append({"run": run, "step": r["step"], "positions_m": round(r["positions"] / 1e6, 2),
                          "time": iso(r["t"]), "loss": round(r["loss"], 4), "policy_loss_weighted": round(r["pce_w"], 4),
                          "value_loss": round(r["vce"], 4), "lr": r["lr"], "positions_per_s": round(r["pos_per_s"]),
                          "data_positions_m": round(r.get("data_positions", 0) / 1e6, 1)})
    budget = []
    bpath = os.path.join(ROOT, "logs", "balance.jsonl")
    if os.path.exists(bpath):
        rows = [json.loads(l) for l in open(bpath) if l.strip()]
        stride = max(1, len(rows) // 400)
        for r in rows[::stride] + rows[-1:]:
            spent = START_BALANCE - r["balance"]
            budget.append({"time": iso(r["t"]), "balance": r["balance"], "spent": round(spent, 2),
                           "budget_used_pct": round(100 * spent / BUDGET, 1), "rate_per_hour": r["rate"]})
    matches = []
    for path in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "matches", "*.json"))):
        m = json.load(open(path))
        sa, sb = m["style"]["a"], m["style"]["b"]
        matches.append({"match": os.path.basename(path)[:-5], "run": os.path.basename(os.path.dirname(os.path.dirname(path))),
                        "player": m.get("label_a", os.path.basename(m["a"])), "opponent": m.get("label_b", os.path.basename(m["b"])),
                        "sims": m["sims"], "games": m["games"], "score_pct": round(100 * m["score_a"], 1),
                        "elo_diff": round(m["elo_a_minus_b"]), "elo_lo": round(m["elo_ci"][0]), "elo_hi": round(m["elo_ci"][1]),
                        "draw_pct": round(100 * m["draw_rate"], 1), "avg_moves": round(m["avg_plies"] / 2, 1),
                        "sacs_per_game": round(sa["sacs_per_game"], 2), "opp_sacs_per_game": round(sb["sacs_per_game"], 2),
                        "early_deficit_pct": round(100 * sa["early_deficit_rate"], 1), "opp_early_deficit_pct": round(100 * sb["early_deficit_rate"], 1),
                        "mates_per_game": round(sa["mates_per_game"], 2), "time": m.get("time", "")})
    meta = [{"label": "build_dashboard_data.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "runs/*/metrics.jsonl (written by src/train.py on the Colab VM), logs/balance.jsonl (colab usage every 2 min), runs/*/matches/*.json (src/match.py)"}]
    os.makedirs(os.path.join(ROOT, "dashboard"), exist_ok=True)
    for name, rows in (("evals", evals), ("train", train), ("budget", budget), ("matches", matches)):
        json.dump({"rows": rows, "meta": meta}, open(os.path.join(ROOT, "dashboard", f"{name}.json"), "w"))
        print(name, len(rows))


if __name__ == "__main__":
    main()
