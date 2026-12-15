# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Fold the per-experiment JSON dumps into two tables and drop the dumps.

The study produced 471 small JSON files across a dozen directories: one per
(experiment, dataset, strategy, hyper-parameter point). That is the wrong shape for anyone
who wants to check a number. This writes

  results/runs.csv     every run that was evaluated on a TEST split -- one row per
                       (experiment, dataset, strategy, seed) with the hyper-parameters that
                       produced it. These are the rows behind every reported table.
  results/sweeps.csv   the validation-only sweeps, aggregated to (mean, std, n) per
                       hyper-parameter point. Individual validation seeds are not worth
                       keeping: they only ever served to pick a learning rate / epoch budget.

and then removes the JSON directories it consumed. `results/*_best*.json` (the chosen
hyper-parameters) are kept as they are.

  python consolidate.py [--dry-run]
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

# directory -> the experiment name that appears in the CSV
EXPERIMENTS = {
    "final": "adamw_tuned",  # sec. 13.y / 13.z4 A: AdamW, per-strategy lr, 50 ep
    "date30": "date26",  # sec. 13.z4 B: the DATE'26 protocol, alpha 8
    "shots_final": "shots",  # sec. 13.z: 1..50 shots, lr re-tuned per cell
    "tune_final": "lr_x_epochs",  # sec. 13.z2: (lr, epochs) tuned jointly per cell
    "date": "date26_alpha16",  # sec. 13.z3: first reproduction, repo default alpha
    "date_alpha": "date26_alpha",  # sec. 13.z3: alpha 4 / 8 / 16
    "date_norm": "date26_cifarnorm",  # sec. 13.z3: CIFAR-10 input statistics
    "date_head": "date26_head",  # sec. 13.z3: pretrained / frozen classifier head
    "rankB_final": "date26_rank",  # sec. 13.z5: LoRA rank 8 / 16 under the DATE protocol
    "date25": "date26_e25",  # sec. 13.z6: the same recipe with 25 epochs
    "sgd_final": "edge_sgd",  # sec. 13.z9: plain SGD, the optimiser the board runs
    "sgd_r4": "edge_sgd_r4",  # sec. 13.z9: the same, at the deployed LoRA rank 4
    "b1_final": "edge_b1",  # sec. 13.z13: batch 1, the board's single-sample update
}
SWEEPS = {
    "sweep": "lr_val",
    "shots_sweep": "shots_val",
    "tune_sweep": "lr_x_epochs_val",
    "full_sweep": "full_lr_val",
    "rank_sweep": "rank_val_adamw",
    "rankB": "rank_val",
    "epochsB": "epochs_val",
    "m0_sweep": "edge_sgd_val",
    "r4_val": "edge_sgd_r4_val",
    "smallbatch": "smallbatch_val",
    "full_b1_val": "full_b1_val"
}

FIELDS = [
    "experiment", "dataset", "strategy", "seed", "acc", "shots", "epochs", "batch", "optimizer", "lr", "lora_r",
    "lora_alpha", "avg_last", "norm", "head_init", "freeze_head", "trainable_params", "quantised_tensors", "eval_on"
]


def rows_of(d: Path):
    for f in sorted(d.glob("*.json")):
        yield from json.load(open(f))


def existing(path: Path, key):
    """Rows already in the CSV, so a second run adds experiments instead of replacing them."""
    if not path.exists():
        return [], set()
    rows = list(csv.DictReader(open(path)))
    return rows, {key(r) for r in rows}


def main():
    dry = "--dry-run" in sys.argv
    runs, have = existing(RES / "runs.csv", lambda r: r["experiment"])
    for d, name in EXPERIMENTS.items():
        if name in have or not (RES / d).is_dir():
            continue
        for r in rows_of(RES / d):
            runs.append({**{k: r.get(k, "") for k in FIELDS}, "experiment": name})
    runs.sort(key = lambda r: (r["experiment"], r["dataset"], r["strategy"], r["shots"], r["seed"]))

    old_sweeps, sweep_have = existing(RES / "sweeps.csv", lambda r: r["sweep"])
    agg = defaultdict(list)
    keys = ["dataset", "strategy", "shots", "epochs", "lr", "lora_r", "lora_alpha", "optimizer", "norm"]
    for d, name in SWEEPS.items():
        if name in sweep_have or not (RES / d).is_dir():
            continue
        for r in rows_of(RES / d):
            agg[(name, *(r.get(k, "") for k in keys))].append(r["acc"])

    print(f"runs.csv   {len(runs):,} rows from {len(EXPERIMENTS)} experiments")
    print(f"sweeps.csv {len(agg):,} hyper-parameter points from {len(SWEEPS)} sweeps")
    if dry:
        return

    with open(RES / "runs.csv", "w", newline = "") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(runs)
    with open(RES / "sweeps.csv", "w", newline = "") as f:
        w = csv.DictWriter(f, ["sweep", *keys, "mean", "std", "n"])
        w.writeheader()
        w.writerows(old_sweeps)
        w = csv.writer(f)
        for k, v in sorted(agg.items(), key = lambda kv: tuple(str(x) for x in kv[0])):
            m = sum(v) / len(v)
            sd = (sum((x - m)**2 for x in v) / len(v))**0.5
            w.writerow([*k, f"{m:.4f}", f"{sd:.4f}", len(v)])

    for d in list(EXPERIMENTS) + list(SWEEPS):
        shutil.rmtree(RES / d, ignore_errors = True)  # the CSVs now hold everything
    print("removed:", ", ".join(sorted(list(EXPERIMENTS) + list(SWEEPS))))


if __name__ == "__main__":
    main()
