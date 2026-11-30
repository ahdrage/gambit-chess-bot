"""Checkpoint averaging (SWA-style): the element-wise mean of several checkpoints of the same run.
Usage: python scripts/avg_ckpts.py <out.pt> <ckpt1.pt> <ckpt2.pt> ..."""
import sys

import torch

out, paths = sys.argv[1], sys.argv[2:]
cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
avg = {}
for k, v in cks[0]["model"].items():
    if v.is_floating_point():
        avg[k] = (sum(c["model"][k].float() for c in cks) / len(cks)).to(v.dtype)
    else:
        avg[k] = v
torch.save({"model": avg, "step": cks[-1]["step"], "cfg": cks[0]["cfg"], "averaged": [c["step"] for c in cks]}, out)
print(f"averaged steps {[c['step'] for c in cks]} -> {out}")
