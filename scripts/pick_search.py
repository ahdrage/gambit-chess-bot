"""Pick round-3 search options to adopt: an option is kept only if its 95% interval lies above zero.
Prints the match.py flag stems to switch on (e.g. "rep adaptive"), or nothing. Usage: python pick_search.py <dir>"""
import json
import os
import sys

d = sys.argv[1]
on = []
for name, flag in (("rep.json", "rep"), ("adaptive.json", "adaptive")):
    p = os.path.join(d, name)
    if os.path.exists(p) and json.load(open(p))["elo_ci"][0] > 0:
        on.append(flag)
print(" ".join(on))
