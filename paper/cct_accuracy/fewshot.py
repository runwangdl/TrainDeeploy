# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""50-shot transfer of the CIFAR-10-pretrained CCT-2 to MNIST and EuroSAT.

One run = one (dataset, strategy, seed). The seed picks the 50 images per class *and* the
initialisation of the new head and of the LoRA A matrices, so the spread over seeds is the
spread the paper reports.

  python fewshot.py --ckpt ckpt/cct2_cifar10.pth --datasets mnist eurosat \
      --strategies lp ft1 ft2 lora1 lora2 qlora1 qlora2 --seeds 30 --out results/fewshot.json

QLoRA differs from LoRA in exactly one line: after the pretrained weights are loaded, the
frozen backbone is quantise-dequantised to int8 (common.fake_quantise_, the same rule
cct_export.py applies before exporting a `*_qlora` graph), so the accuracy measured here is
the accuracy of the network that runs on GAP9, not of an fp32 stand-in.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from common import QUANT_STRATEGIES, STRATEGIES, apply_strategy, build, fake_quantise_, load_backbone
from data import few_shot_indices, transfer_task
from torch.utils.data import DataLoader, Subset


def as_tensors(dataset, device, batch = 512, workers = 4):
    """Materialise a whole split as one (X, y) pair on the GPU.

    Every split is used with deterministic transforms (no augmentation: 50 shots), so the
    images can be decoded once instead of once per run. Decoding was 90% of the wall clock
    -- a 32x32 split is 12 KB per image, 123 MB for the 10,000 MNIST test images.
    """
    loader = DataLoader(dataset, batch_size = batch, shuffle = False, num_workers = workers)
    xs, ys = zip(*[(x, y) for x, y in loader])
    return torch.cat(xs).to(device), torch.cat(ys).to(device)


def evaluate(model, xy, batch = 512):
    x_all, y_all = xy
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(y_all), batch):
            correct += (model(x_all[i:i + batch]).argmax(1) == y_all[i:i + batch]).sum().item()
    return 100.0 * correct / len(y_all)


def run_one(ds_name, strategy, seed, args, cache, device):
    torch.manual_seed(seed)
    train_set, n_classes = cache[(ds_name, "train")]
    eval_xy = cache[(ds_name, args.eval_on)]
    idx = few_shot_indices(train_set, args.shots, seed, ds_name)
    x_tr, y_tr = as_tensors(Subset(train_set, idx), device, workers = args.workers)

    model = build(strategy,
                  num_classes = n_classes,
                  lora_r = args.lora_r,
                  lora_alpha = args.lora_alpha,
                  dropout = 0.0,
                  attention_dropout = 0.0,
                  stochastic_depth = 0.0)
    loaded, skipped, missing = load_backbone(model, args.ckpt, n_classes, keep_head = args.head_init == "pretrained")
    if strategy in QUANT_STRATEGIES:
        n_q = fake_quantise_(model)
    else:
        n_q = 0
    rep = apply_strategy(model, strategy, train_head = not args.freeze_head)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr_full if strategy in ("ft1", "ft2") else args.lr
    if args.optimizer == "sgd":
        opt = torch.optim.SGD(params, lr = lr, momentum = args.momentum, weight_decay = args.wd)
    else:
        opt = torch.optim.AdamW(params, lr = lr, weight_decay = args.wd)
    steps = max(1, -(-len(y_tr) // args.batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max = args.epochs * steps, eta_min = args.lr_min)
    crit = nn.CrossEntropyLoss(label_smoothing = 0.0)

    t0 = time.time()
    gen = torch.Generator(device = "cpu").manual_seed(seed)
    tail = []
    for ep in range(args.epochs):
        model.train()
        order = torch.randperm(len(y_tr), generator = gen).to(device)
        for i in range(0, len(order), args.batch):
            sel = order[i:i + args.batch]
            loss = crit(model(x_tr[sel]), y_tr[sel])
            opt.zero_grad(set_to_none = True)
            loss.backward()
            opt.step()
            sched.step()
        if ep >= args.epochs - args.avg_last:
            tail.append(evaluate(model, eval_xy))
    acc = float(np.mean(tail))
    return dict(dataset = ds_name,
                strategy = strategy,
                seed = seed,
                acc = acc,
                lr = lr,
                eval_on = args.eval_on,
                epochs = args.epochs,
                shots = args.shots,
                optimizer = args.optimizer,
                batch = args.batch,
                avg_last = args.avg_last,
                lora_alpha = args.lora_alpha,
                lora_r = args.lora_r,
                head_init = args.head_init,
                freeze_head = args.freeze_head,
                norm = args.norm,
                trainable_params = rep["trainable_params"],
                total_params = rep["total_params"],
                quantised_tensors = n_q,
                loaded_tensors = loaded,
                seconds = round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default = "ckpt/cct2_cifar10.pth")
    ap.add_argument("--datasets", nargs = "+", default = ["mnist", "eurosat"])
    ap.add_argument("--strategies", nargs = "+", default = STRATEGIES)
    ap.add_argument("--seeds", type = int, default = 30)
    ap.add_argument("--seed0", type = int, default = 0)
    ap.add_argument("--shots", type = int, default = 50)
    ap.add_argument("--epochs", type = int, default = 50)
    ap.add_argument("--batch", type = int, default = 32)
    ap.add_argument("--lr", type = float, default = 1e-3)  # head / adapters
    ap.add_argument("--lr-full", type = float, default = 1e-4)  # full blocks
    ap.add_argument("--wd", type = float, default = 1e-4)
    ap.add_argument("--norm",
                    default = "task",
                    choices = ["task", "cifar"],
                    help = "normalise with the transfer task's own statistics or CIFAR-10's")
    ap.add_argument("--head-init",
                    default = "random",
                    choices = ["random", "pretrained"],
                    help = "start the classifier from scratch or from the CIFAR-10 head")
    ap.add_argument("--freeze-head",
                    action = "store_true",
                    help = "LoRA runs train only the adapters (the exporter's `lora` strategy)")
    ap.add_argument("--lora-r", type = int, default = 4)
    ap.add_argument("--lora-alpha",
                    type = int,
                    default = 16,
                    help = "attention adapters are scaled by alpha/r (16/4 = 4x by default)")
    ap.add_argument("--optimizer", default = "adamw", choices = ["adamw", "sgd"])
    ap.add_argument("--momentum", type = float, default = 0.9, help = "SGD only")
    ap.add_argument("--lr-min", type = float, default = 0.0, help = "cosine floor")
    ap.add_argument("--avg-last",
                    type = int,
                    default = 1,
                    help = "report the mean accuracy over the last N epochs (DATE'26 uses 5)")
    ap.add_argument("--workers", type = int, default = 4)
    ap.add_argument("--data", default = "data")
    ap.add_argument("--device", default = "cuda")
    ap.add_argument("--eval-on",
                    default = "test",
                    choices = ["val", "test"],
                    help = "val while choosing hyper-parameters, test for the reported numbers")
    ap.add_argument("--out", default = "results/fewshot.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    Path(args.out).parent.mkdir(parents = True, exist_ok = True)
    cache = {}
    for d in args.datasets:
        cache[(d, "train")] = transfer_task(d, args.data, "train", args.norm)
        ev, _ = transfer_task(d, args.data, args.eval_on, args.norm)
        cache[(d, args.eval_on)] = as_tensors(ev, device, workers = args.workers)
        print(
            f"[data] {d}: {len(cache[(d, 'train')][0]):,} train / {len(ev):,} {args.eval_on} "
            f"(cached on {device})",
            flush = True)

    ck = torch.load(args.ckpt, map_location = "cpu", weights_only = False)
    print(
        f"[ckpt] {args.ckpt}: CIFAR-10 test top-1 {ck.get('acc', float('nan')):.2f}% "
        f"(epoch {ck.get('epoch', '?')})",
        flush = True)

    rows, t0 = [], time.time()
    for ds in args.datasets:
        for st in args.strategies:
            accs = []
            for s in range(args.seed0, args.seed0 + args.seeds):
                r = run_one(ds, st, s, args, cache, device)
                rows.append(r)
                accs.append(r["acc"])
                print(
                    f"[run] {ds:<8} {st:<7} seed {s:2d}  acc {r['acc']:6.2f}%  "
                    f"trainable {r['trainable_params']:>8,}  "
                    f"int8 {r['quantised_tensors']:2d}  {r['seconds']:5.1f}s",
                    flush = True)
                json.dump(rows, open(args.out, "w"), indent = 1)
            a = np.array(accs)
            print(
                f"[SUMMARY] {ds:<8} {st:<7} {a.mean():6.2f} +/- {a.std():.2f}  "
                f"(n={len(a)}, min {a.min():.2f}, max {a.max():.2f})",
                flush = True)

    print(f"[done] {len(rows)} runs in {(time.time() - t0) / 60:.1f} min -> {args.out}")
    print("\n| dataset | strategy | top-1 (%) | std | trainable params |")
    print("|---|---|---:|---:|---:|")
    for ds in args.datasets:
        for st in args.strategies:
            a = np.array([r["acc"] for r in rows if r["dataset"] == ds and r["strategy"] == st])
            p = next(r["trainable_params"] for r in rows if r["dataset"] == ds and r["strategy"] == st)
            print(f"| {ds} | {st} | {a.mean():.2f} | {a.std():.2f} | {p:,} |")


if __name__ == "__main__":
    main()
