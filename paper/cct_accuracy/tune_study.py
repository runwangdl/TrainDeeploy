# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Can a *fully* tuned comparison make LoRA beat full fine-tuning?

`shots_study.py` re-tuned the learning rate for every (dataset, strategy, shots) and full
fine-tuning still won from 5 shots up. The remaining objection is the epoch budget: LoRA has
far fewer parameters and may want a longer schedule, while full fine-tuning may want an
early stop. So here **both** knobs are on the grid, and each (dataset, strategy, shots) cell
picks its own (lr, epochs) on the validation split.

  python tune_study.py --shots 5 20 50 --epochs 10 25 50 100 200

Each run is a separate training run with a cosine schedule over its own epoch budget -- not
one long run evaluated at checkpoints, which would give every budget the wrong schedule.

Phase 1 -> results/tune_sweep/{ds}_{shots}_{fam}_{lr}_e{epochs}.json  (val, seeds 100-104)
Phase 2 -> results/tune_final/{ds}_{shots}_{strategy}.json            (test, seeds 0-9)
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from shots_study import launch

HERE = Path(__file__).resolve().parent
PY = sys.executable
FULL = {"ft1", "ft2"}


def cmd(ds, strategies, shots, lr, epochs, seeds, seed0, eval_on, out, args):
    return [
        PY, "fewshot.py", "--ckpt", args.ckpt, "--datasets", ds, "--strategies", *strategies, "--shots",
        str(shots), "--seeds",
        str(seeds), "--seed0",
        str(seed0), "--epochs",
        str(epochs), "--workers", "2", "--eval-on", eval_on, "--lr", lr, "--lr-full", lr, "--out", out
    ]


def pick(d: Path) -> dict:
    """Best (lr, epochs) per dataset/strategy/shots on the validation split."""
    acc = defaultdict(list)
    for f in sorted(d.glob("*.json")):
        for r in json.load(open(f)):
            acc[(r["dataset"], r["strategy"], r["shots"], r["lr"], r["epochs"])].append(r["acc"])
    best = {}
    for (ds, st, sh, lr, ep), a in acc.items():
        k = f"{ds}/{st}/{sh}"
        if k not in best or np.mean(a) > best[k][2]:
            best[k] = (f"{lr:g}", ep, float(np.mean(a)))
    return {k: {"lr": v[0], "epochs": v[1], "val": round(v[2], 2)} for k, v in best.items()}


def report(d: Path, best: dict):
    rows = []
    for f in sorted(d.glob("*.json")):
        rows += json.load(open(f))
    if not rows:
        return
    acc = defaultdict(list)
    for r in rows:
        acc[(r["dataset"], r["shots"], r["strategy"])].append(r["acc"])
    order = ["ft2", "lora2", "qlora2", "ft1", "lora1", "qlora1", "lp"]
    strategies = [s for s in order if any(k[2] == s for k in acc)]
    for ds in sorted({k[0] for k in acc}):
        shots = sorted({k[1] for k in acc if k[0] == ds})
        print(f"\n### {ds} — test top-1 (%), (lr, epochs) both tuned on val per cell")
        print("| strategy | " + " | ".join(f"{s}-shot" for s in shots) + " |")
        print("|---" * (len(shots) + 1) + "|")
        for st in strategies:
            cells = []
            for s in shots:
                a = np.array(acc.get((ds, s, st), []))
                b = best.get(f"{ds}/{st}/{s}", {})
                cells.append(f"{a.mean():.2f} ± {a.std():.2f} ({b.get('lr')}, {b.get('epochs')}e)" if a.size else "-")
            print(f"| {st} | " + " | ".join(cells) + " |")
        if all(f"{ds}/{s}/{shots[0]}" in best for s in ("ft2", "lora2")):
            print("| **Δ lora2 − ft2** | " +
                  " | ".join(f"{np.mean(acc[(ds, s, 'lora2')]) - np.mean(acc[(ds, s, 'ft2')]):+.2f}" for s in shots) +
                  " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", nargs = "+", type = int, default = [5, 20, 50])
    ap.add_argument("--epochs", nargs = "+", type = int, default = [10, 25, 50, 100, 200])
    ap.add_argument("--datasets", nargs = "+", default = ["mnist", "eurosat"])
    ap.add_argument("--strategies", nargs = "+", default = ["lp", "ft1", "ft2", "lora2", "qlora2"])
    ap.add_argument("--lrs-adapt", nargs = "+", default = ["3e-3", "1e-2", "3e-2"])
    ap.add_argument("--lrs-full", nargs = "+", default = ["3e-4", "1e-3", "3e-3"])
    ap.add_argument("--gpus", nargs = "+", type = int, default = [0, 1, 2, 3])
    ap.add_argument("--per-gpu", type = int, default = 3)
    ap.add_argument("--ckpt", default = "ckpt/cct2_cifar10.pth")
    ap.add_argument("--val-seeds", type = int, default = 5)
    ap.add_argument("--seeds", type = int, default = 10)
    ap.add_argument("--phase", default = "both", choices = ["sweep", "final", "both"])
    args = ap.parse_args()

    adapt = [s for s in args.strategies if s not in FULL]
    full = [s for s in args.strategies if s in FULL]

    if args.phase in ("sweep", "both"):
        jobs = []
        for ds, sh, ep in itertools.product(args.datasets, args.shots, args.epochs):
            for fam, strat, lrs in (("adapt", adapt, args.lrs_adapt), ("full", full, args.lrs_full)):
                for lr in (lrs if strat else []):
                    out = f"results/tune_sweep/{ds}_{sh}_{fam}_{lr}_e{ep}.json"
                    if (HERE / out).exists():
                        continue
                    jobs.append((cmd(ds, strat, sh, lr, ep, args.val_seeds, 100, "val", out,
                                     args), f"logs/tune_sweep_{ds}_{sh}_{fam}_{lr}_e{ep}.log"))
        # longest runs first, so the tail of the schedule is short jobs
        jobs.sort(key = lambda j: -int(j[1].rsplit("_e", 1)[1].split(".")[0]))
        print(f"[phase 1] {len(jobs)} validation jobs", flush = True)
        launch(jobs, args.gpus, args.per_gpu)

    best = pick(HERE / "results/tune_sweep")
    json.dump(best, open(HERE / "results/tune_best.json", "w"), indent = 1)
    print("[tuned] " + json.dumps(best, indent = 1), flush = True)

    if args.phase in ("final", "both"):
        jobs = []
        for ds, sh, st in itertools.product(args.datasets, args.shots, args.strategies):
            out = f"results/tune_final/{ds}_{sh}_{st}.json"
            if (HERE / out).exists():
                continue
            b = best[f"{ds}/{st}/{sh}"]
            jobs.append((cmd(ds, [st], sh, b["lr"], b["epochs"], args.seeds, 0, "test", out,
                             args), f"logs/tune_final_{ds}_{sh}_{st}.log"))
        print(f"[phase 2] {len(jobs)} test jobs", flush = True)
        launch(jobs, args.gpus, args.per_gpu)
    report(HERE / "results/tune_final", best)


if __name__ == "__main__":
    main()
