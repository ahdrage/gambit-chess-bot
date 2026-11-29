"""Pick round-3 search options to adopt. `rep` fixes a correctness bug (blindness to repetitions of earlier game
positions), so it is kept unless its estimate is negative; other options need a 95% interval above zero.
Prints the match.py flag stems to switch on (e.g. "rep adaptive"), or nothing. Usage: python pick_search.py <dir>"""
import json
import os
import sys

d = sys.argv[1]
on = []
for name, flag in (("rep.json", "rep"), ("adaptive.json", "adaptive")):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        continue
    m = json.load(open(p))
    if (m["elo_a_minus_b"] >= 0) if flag == "rep" else (m["elo_ci"][0] > 0):
        on.append(flag)
print(" ".join(on))
