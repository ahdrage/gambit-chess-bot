import json, sys
for l in sys.stdin:
    r = json.loads(l)
    print(f"EVAL {r['step']} pos={r['positions']/1e6:.0f}M puzzle_elo={r.get('puzzle_elo')} solve={100*r.get('puzzle_solve',0):.1f}% "
          f"top1={100*r['top1']:.2f}% vce={r['vce']:.4f} data={r.get('data_positions',0)/1e6:.0f}M", flush=True)
