# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""One file with every protocol variant side by side, to pick the paper's table from.

  python compare.py        -> results/COMPARE.md

Each variant is a complete 8-strategy x 2-task measurement at 30 seeds; they differ only in
the fine-tuning recipe. The summary table at the top reduces each variant to the four claims
the paper makes, so the choice can be made on those rather than on 16 numbers at a time.
"""
from __future__ import annotations

import csv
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

# name -> (how to pick rows, one-line description, rank, the tables.py command)
VARIANTS = [
    ("A. DATE'26 recipe, r=4", lambda r: r["experiment"] == "date26",
     "SGD momentum 0.9, lr 1e-2 cosine to 5e-4, batch 8, 100 epochs, mean of last 5 epochs; "
     "LoRA r=4, alpha=8. The published recipe at the deployed rank.", "latex"),
    ("B. DATE'26 recipe, r=16", lambda r:
     (r["experiment"] == "date26" and r["strategy"] in
      ("full", "lp", "ft1", "ft2")) or (r["experiment"] == "date26_rank" and r["lora_r"] == "16"),
     "As A, but LoRA rank 16 (alpha 32).", "latex_mom"),
    ("C. DATE'26 recipe, r=16, 25 epochs", lambda r: r["experiment"] == "date26_e25",
     "As B with the epoch budget cut to 25 (the validation optimum), i.e. 4x less on-device "
     "time.", "latex25"),
    ("D. Edge optimiser, r=4", lambda r: (r["experiment"] == "edge_sgd" and r["strategy"] in
                                          ("full", "lp", "ft1", "ft2")) or r["experiment"] == "edge_sgd_r4",
     "Plain SGD, no momentum (no optimiser state per parameter, what the GAP9 optimiser "
     "network computes), lr 1e-1 cosine to 5e-4, batch 8, 50 epochs; LoRA r=4, alpha=8.", "latex_sgd"),
    ("E. Edge optimiser, r=16", lambda r: r["experiment"] == "edge_sgd", "As D with LoRA rank 16 (alpha 32).", "-"),
    ("F. AdamW, learning rate tuned per strategy", lambda r: r["experiment"] == "adamw_tuned",
     "AdamW, batch 32, 50 epochs, each strategy at its own validation-selected learning rate; "
     "LoRA r=4, alpha=16. Answers 'who wins when everyone is tuned', not deployable.", "latex_adamw"),
]

PUBLISHED = {
    "full": (92.83, 64.85),
    "lp": (88.34, 76.70),
    "ft1": (93.54, 78.94),
    "lora1": (95.38, 77.00),
    "ft2": (94.62, 81.52),
    "lora2": (96.00, 80.50)
}


def stat(v):
    m = sum(v) / len(v)
    return m, (sum((x - m)**2 for x in v) / len(v))**0.5


def load():
    rows = list(csv.DictReader(open(HERE / "results/runs.csv")))
    for r in rows:
        r["acc"] = float(r["acc"])
    return rows


def matrix(rows, pick):
    g = defaultdict(list)
    for r in rows:
        if pick(r):
            g[(r["dataset"], r["strategy"])].append(r["acc"])
    return g


def main():
    rows = load()
    out = [
        "# Which protocol for the paper's table", "",
        "Every variant below is a complete 8-strategy x 2-task measurement at 30 seeds on the",
        "test split, from `results/runs.csv`. They differ only in the fine-tuning recipe; the",
        "cost columns (FLOP/step, BitOps, parameters, memory) depend on the strategy and the",
        "LoRA rank, not on the optimiser, so they are identical within a rank.", "", "Regenerate: `python compare.py`.",
        "", "## The four claims, per variant", "",
        "| variant | Full FT vs FT-2 | LoRA-2 vs FT-2 | QLoRA-2 vs LoRA-2 | worst sigma | "
        "`tables.py` |", "|---|---|---|---|---:|---|"
    ]

    mats = []
    for name, pick, desc, cmd in VARIANTS:
        g = matrix(rows, pick)
        mats.append((name, desc, cmd, g))
        if not g:
            continue

        def d(a, b, ds):
            return stat(g[(ds, a)])[0] - stat(g[(ds, b)])[0]

        worst = max(stat(v)[1] for v in g.values())
        out.append(f"| {name} | {d('full','ft2','mnist'):+.2f} / {d('full','ft2','eurosat'):+.2f} "
                   f"| {d('lora2','ft2','mnist'):+.2f} / {d('lora2','ft2','eurosat'):+.2f} "
                   f"| {d('qlora2','lora2','mnist'):+.2f} / "
                   f"{d('qlora2','lora2','eurosat'):+.2f} | {worst:.2f} | `{cmd}` |")
    out += [
        "", "Each cell is MNIST / EuroSAT, in points. The paper wants the first column very",
        "negative (full fine-tuning is not enough at 50 shots), the second near zero (LoRA",
        "keeps up), and the third near zero (quantising the backbone is free).", ""
    ]

    out += ["## Published DATE'26 Table I, for reference", "", "| strategy | MNIST | EuroSAT |", "|---|---:|---:|"]
    for s in ORDER:
        if s in PUBLISHED:
            out.append(f"| {LABEL[s]} | {PUBLISHED[s][0]:.2f} | {PUBLISHED[s][1]:.2f} |")
    out.append("")

    for name, desc, cmd, g in mats:
        if not g:
            continue
        out += [
            f"## {name}", "", desc, "", "| strategy | MNIST | EuroSAT | vs published (MNIST / EuroSAT) |",
            "|---|---|---|---|"
        ]
        for s in ORDER:
            if (("mnist", s)) not in g:
                continue
            m, ms = stat(g[("mnist", s)])
            e, es = stat(g[("eurosat", s)])
            if s in PUBLISHED:
                ref = f"{m - PUBLISHED[s][0]:+.2f} / {e - PUBLISHED[s][1]:+.2f}"
            else:
                ref = "not in the published table"
            out.append(f"| {LABEL[s]} | {m:.2f} ± {ms:.2f} | {e:.2f} ± {es:.2f} | {ref} |")
        out.append("")

    (HERE / "results/COMPARE.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[:24]))
    print(f"\n... written to {HERE / 'results/COMPARE.md'}")


if __name__ == "__main__":
    main()
