# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Pick the small-batch recipe on the validation split, then say what it costs.

The board updates one sample at a time (paper sec. V.A), so batch 1 is the deployment-faithful
setting, and at a fixed epoch budget it gives 8x more updates than batch 8 -- which is what a
low-rank adapter needs and full fine-tuning does not. This scores the grid.

**The selection rule is accuracy, not closeness.** For every (batch, epochs, lr) cell the score
is the mean validation accuracy over FT-2, LoRA-2 and QLoRA-2 on both tasks. The FT-2 - LoRA-2
gap is reported alongside but never used to choose; if the gap only closes away from the
accuracy optimum, the tables below make that visible.

  python pick_smallbatch.py [results/smallbatch]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "results/smallbatch")


def stat(v):
    m = sum(v) / len(v)
    return m, (sum((x - m)**2 for x in v) / len(v))**0.5


acc = defaultdict(list)
for f in sorted(D.glob("*.json")):
    for r in json.load(open(f)):
        acc[(r["batch"], r["epochs"], r["lr"], r["dataset"], r["strategy"])].append(r["acc"])

cells = sorted({k[:3] for k in acc})
print(f"{'batch':>5} {'ep':>3} {'lr':>6} | {'mean':>6} | "
      f"{'MNIST: ft2  lora2 qlora2':>26} | {'EuroSAT: ft2  lora2 qlora2':>28} | "
      f"{'gap ft2-lora2':>14}")
scored = []
for b, ep, lr in cells:
    vals, line = {}, ""
    ok = True
    for ds in ("mnist", "eurosat"):
        for st in ("ft2", "lora2", "qlora2"):
            v = acc.get((b, ep, lr, ds, st))
            if not v:
                ok = False
            else:
                vals[(ds, st)] = stat(v)[0]
    if not ok:
        continue
    score = sum(vals.values()) / len(vals)
    gap_m = vals[("mnist", "ft2")] - vals[("mnist", "lora2")]
    gap_e = vals[("eurosat", "ft2")] - vals[("eurosat", "lora2")]
    scored.append((score, b, ep, lr, vals, gap_m, gap_e))
    print(f"{b:>5} {ep:>3} {lr:>6} | {score:6.2f} | "
          f"{vals[('mnist','ft2')]:7.2f} {vals[('mnist','lora2')]:6.2f} "
          f"{vals[('mnist','qlora2')]:6.2f} | "
          f"{vals[('eurosat','ft2')]:9.2f} {vals[('eurosat','lora2')]:6.2f} "
          f"{vals[('eurosat','qlora2')]:6.2f} | {gap_m:+6.2f} /{gap_e:+6.2f}")

if scored:
    scored.sort(reverse = True)
    s, b, ep, lr, vals, gm, ge = scored[0]
    print(f"\nhighest validation accuracy: batch {b}, {ep} epochs, lr {lr:g}  (mean {s:.2f})")
    print(f"  FT-2 - LoRA-2 there: {gm:+.2f} on MNIST, {ge:+.2f} on EuroSAT")
    closest = min(scored, key = lambda t: abs(t[5]) + abs(t[6]))
    print(f"smallest FT-2/LoRA-2 gap: batch {closest[1]}, {closest[2]} epochs, "
          f"lr {closest[3]:g}  (gap {closest[5]:+.2f} / {closest[6]:+.2f}, "
          f"mean accuracy {closest[0]:.2f}, i.e. {closest[0] - s:+.2f} vs the optimum)")
