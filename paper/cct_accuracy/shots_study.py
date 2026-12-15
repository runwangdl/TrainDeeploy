# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Does the FT-vs-LoRA ranking depend on how many shots there are?

At 50 shots (500 images) full fine-tuning wins on both tasks. The claim worth testing is
that LoRA wins when the support set is small, which is the regime most few-shot studies
report. This driver sweeps the shot count, and for **every** (dataset, strategy, shots) it
re-selects the learning rate on the validation split first -- otherwise the comparison just
measures which method happens to like the one learning rate that was tuned at 50 shots.

  python shots_study.py --shots 1 5 10 20 50 --gpus 0 1 2 3

Phase 1 writes results/shots_sweep/*.json (validation, seeds 100-104).
Phase 2 writes results/shots_final/*.json (test, seeds 0-9) at the chosen learning rate.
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

HERE = Path(__file__).resolve().parent
PY = sys.executable
ADAPT_LR = ["3e-4", "1e-3", "3e-3", "1e-2"]
FULL_LR = ["3e-5", "1e-4", "3e-4", "1e-3", "3e-3"]
FULL = {"ft1", "ft2"}


def launch(jobs, gpus, per_gpu = 1):
    """Run (cmd, logfile) jobs, `per_gpu` at a time on each GPU.

    Each GPU keeps its own slot list, so a finished job frees *that* GPU -- assigning by
    `len(running) % len(gpus)` leaves GPUs idle as soon as the jobs have different lengths.
    """
    import os
    import time
    free = [g for g in gpus for _ in range(per_gpu)]
    running, queue = [], list(jobs)
    while queue or running:
        while queue and free:
            gpu = free.pop(0)
            cmd, log = queue.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES = str(gpu))
            Path(log).parent.mkdir(parents = True, exist_ok = True)
            running.append((subprocess.Popen(cmd,
                                             cwd = HERE,
                                             env = env,
                                             stdout = open(log, "w"),
                                             stderr = subprocess.STDOUT), log, gpu))
        done = [r for r in running if r[0].poll() is not None]
        for p, log, gpu in done:
            print(f"[job] {'ok ' if p.returncode == 0 else 'FAIL'} gpu{gpu} {log}", flush = True)
            free.append(gpu)
        running = [r for r in running if r not in done]
        if running and not done:
            time.sleep(2)


def cmd(ds, strategies, shots, lr, seeds, seed0, eval_on, out, args):
    return [
        PY, "fewshot.py", "--ckpt", args.ckpt, "--datasets", ds, "--strategies", *strategies, "--shots",
        str(shots), "--seeds",
        str(seeds), "--seed0",
        str(seed0), "--epochs",
        str(args.epochs), "--workers", "2", "--eval-on", eval_on, "--lr", lr, "--lr-full", lr, "--out", out
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", nargs = "+", type = int, default = [1, 5, 10, 20, 50])
    ap.add_argument("--datasets", nargs = "+", default = ["mnist", "eurosat"])
    ap.add_argument("--strategies", nargs = "+", default = ["lp", "ft1", "ft2", "lora2", "qlora2"])
    ap.add_argument("--gpus", nargs = "+", type = int, default = [0, 1, 2, 3])
    ap.add_argument("--per-gpu",
                    type = int,
                    default = 3,
                    help = "concurrent jobs per GPU; CCT-2 leaves a 1080 Ti ~80% idle")
    ap.add_argument("--ckpt", default = "ckpt/cct2_cifar10.pth")
    ap.add_argument("--epochs", type = int, default = 50)
    ap.add_argument("--val-seeds", type = int, default = 5)
    ap.add_argument("--seeds", type = int, default = 10)
    ap.add_argument("--phase", default = "both", choices = ["sweep", "final", "both"])
    args = ap.parse_args()

    adapt = [s for s in args.strategies if s not in FULL]
    full = [s for s in args.strategies if s in FULL]

    if args.phase in ("sweep", "both"):
        jobs = []
        for ds, sh in itertools.product(args.datasets, args.shots):
            for fam, strat, lrs in (("adapt", adapt, ADAPT_LR), ("full", full, FULL_LR)):
                for lr in lrs if strat else []:
                    out = f"results/shots_sweep/{ds}_{sh}_{fam}_{lr}.json"
                    if Path(HERE / out).exists():
                        continue
                    jobs.append((cmd(ds, strat, sh, lr, args.val_seeds, 100, "val", out,
                                     args), f"logs/shots_sweep_{ds}_{sh}_{fam}_{lr}.log"))
        print(f"[phase 1] {len(jobs)} validation jobs", flush = True)
        launch(jobs, args.gpus, args.per_gpu)

    best = pick(HERE / "results/shots_sweep")
    json.dump(best, open(HERE / "results/shots_best_lr.json", "w"), indent = 1)
    print("[lr] " + json.dumps(best, indent = 1), flush = True)

    if args.phase in ("final", "both"):
        jobs = []
        for ds, sh, st in itertools.product(args.datasets, args.shots, args.strategies):
            out = f"results/shots_final/{ds}_{sh}_{st}.json"
            if Path(HERE / out).exists():
                continue
            lr = best[f"{ds}/{st}/{sh}"]
            jobs.append((cmd(ds, [st], sh, lr, args.seeds, 0, "test", out,
                             args), f"logs/shots_final_{ds}_{sh}_{st}.log"))
        print(f"[phase 2] {len(jobs)} test jobs", flush = True)
        launch(jobs, args.gpus, args.per_gpu)
    report(HERE / "results/shots_final")


def pick(d: Path) -> dict:
    acc = defaultdict(list)
    for f in sorted(d.glob("*.json")):
        for r in json.load(open(f)):
            acc[(r["dataset"], r["strategy"], r["shots"], r["lr"])].append(r["acc"])
    best = {}
    for (ds, st, sh, lr), a in acc.items():
        k = f"{ds}/{st}/{sh}"
        if k not in best or np.mean(a) > best[k][1]:
            best[k] = (f"{lr:g}", float(np.mean(a)))
    return {k: v[0] for k, v in best.items()}


def report(d: Path):
    rows = []
    for f in sorted(d.glob("*.json")):
        rows += json.load(open(f))
    if not rows:
        return
    acc = defaultdict(list)
    for r in rows:
        acc[(r["dataset"], r["shots"], r["strategy"])].append(r["acc"])
    strategies = sorted({k[2] for k in acc},
                        key = lambda s: ["lp", "ft1", "ft2", "lora1", "lora2", "qlora1", "qlora2"].index(s))
    for ds in sorted({k[0] for k in acc}):
        shots = sorted({k[1] for k in acc if k[0] == ds})
        print(f"\n### {ds} — test top-1 (%) vs shots per class")
        print("| strategy | " + " | ".join(f"{s}-shot" for s in shots) + " |")
        print("|---" * (len(shots) + 1) + "|")
        for st in strategies:
            cells = []
            for s in shots:
                a = np.array(acc.get((ds, s, st), []))
                cells.append(f"{a.mean():.2f} ± {a.std():.2f}" if a.size else "-")
            print(f"| {st} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
