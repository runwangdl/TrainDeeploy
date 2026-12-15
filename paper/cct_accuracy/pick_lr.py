# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Aggregate the validation sweep and pick one learning rate per (dataset, strategy).

  python pick_lr.py results/sweep            -> grid + the chosen lr as JSON

Selection is mean validation top-1 over the sweep seeds (100-104). Nothing here looks at
the test split.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

rows = []
for f in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "results/sweep").glob("*.json")):
    rows += json.load(open(f))

acc = defaultdict(list)
for r in rows:
    acc[(r["dataset"], r["strategy"], r["lr"])].append(r["acc"])

datasets = sorted({k[0] for k in acc})
strategies = ["lp", "ft1", "ft2", "lora1", "lora2", "qlora1", "qlora2"]
best = {}
for ds in datasets:
    lrs = sorted({k[2] for k in acc if k[0] == ds})
    print(f"\n### {ds}  (validation top-1 %, mean of {len(next(iter(acc.values())))} seeds)")
    print("| strategy | " + " | ".join(f"{lr:g}" for lr in lrs) + " | best |")
    print("|---" * (len(lrs) + 2) + "|")
    for st in strategies:
        cells, cand = [], []
        for lr in lrs:
            a = acc.get((ds, st, lr))
            cells.append(f"{np.mean(a):.2f}" if a else "-")
            if a:
                cand.append((float(np.mean(a)), lr))
        if not cand:
            continue
        m, lr = max(cand)
        best[f"{ds}/{st}"] = lr
        cells = [f"**{c}**" if c == f"{m:.2f}" else c for c in cells]
        print(f"| {st} | " + " | ".join(cells) + f" | {lr:g} ({m:.2f}) |")

print("\nchosen = " + json.dumps(best, indent = 1))
json.dump(best, open("results/best_lr.json", "w"), indent = 1)
