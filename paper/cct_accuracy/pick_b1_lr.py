# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Per-strategy learning rate at batch 1, chosen on the validation split.

The batch-1 table in sec. 13.z13 gave every row the same learning rate, and sec. 13.z14 showed
that this is what produced LoRA-2's apparent win: FT-2 peaks at 1e-2 and LoRA-2 at 3e-2, so one
shared value has to penalise one of them. This scores every (dataset, strategy, lr) cell from
the three batch-1 sweeps and picks each strategy's own rate.

  python pick_b1_lr.py     -> the curves, the chosen rates, and results/b1_best_lr.json
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["full", "lp", "ft1", "lora1", "qlora1", "ft2", "lora2", "qlora2"]
LABEL = {
    "full": "Full FT",
    "lp": "LP",
    "ft1": "FT-1",
    "lora1": "LoRA-1",
    "qlora1": "QLoRA-1",
    "ft2": "FT-2",
    "lora2": "LoRA-2",
    "qlora2": "QLoRA-2"
}
# the three sweeps that ran at batch 1 / 10 epochs / plain SGD
DIRS = ["results/b1_lr_val", "results/full_b1_val", "results/smallbatch"]


def stat(v):
    m = sum(v) / len(v)
    return m, (sum((x - m)**2 for x in v) / len(v))**0.5


acc = defaultdict(list)
for d in DIRS:
    for f in sorted((HERE / d).glob("*.json")):
        for r in json.load(open(f)):
            if r["batch"] == 1 and r["epochs"] == 10 and r["optimizer"] == "sgd":
                acc[(r["dataset"], r["strategy"], r["lr"])].append(r["acc"])

lrs = sorted({k[2] for k in acc})
best = {}
for ds in ("mnist", "eurosat"):
    print(f"\n### {ds} — validation top-1 (%), batch 1, 10 epochs, plain SGD")
    print("| strategy | " + " | ".join(f"{lr:g}" for lr in lrs) + " | chosen |")
    print("|---" * (len(lrs) + 2) + "|")
    for st in ORDER:
        cells, cand = [], []
        for lr in lrs:
            v = acc.get((ds, st, lr))
            cells.append(f"{stat(v)[0]:.2f}" if v else "-")
            if v:
                cand.append((stat(v)[0], lr))
        if not cand:
            continue
        m, lr = max(cand)
        best[f"{ds}/{st}"] = f"{lr:g}"
        cells = [f"**{c}**" if c == f"{m:.2f}" else c for c in cells]
        print(f"| {LABEL[st]} | " + " | ".join(cells) + f" | {lr:g} ({m:.2f}) |")

json.dump(best, open(HERE / "results/b1_best_lr.json", "w"), indent = 1)
print("\nchosen = " + json.dumps(best, indent = 1))

have = {k for k in best}
missing = [f"{d}/{s}" for d in ("mnist", "eurosat") for s in ORDER if f"{d}/{s}" not in have]
if missing:
    print("\nstill missing:", ", ".join(missing))
