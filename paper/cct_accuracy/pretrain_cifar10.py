# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Pretrain the CCT-2 backbone on CIFAR-10.

SHI-Labs publishes CIFAR-10 checkpoints for CCT-7 and CCT-14 only -- the CCT-2 URLs
(cct_2_3x2_32_cifar10*.pth) are 404 -- so the backbone the few-shot study transfers from is
trained here, with the CCT paper's own recipe: AdamW, lr 5.5e-4, weight decay 6e-2, cosine
schedule with a 10-epoch warmup, batch 128, RandAugment + random crop/flip, label smoothing
0.1.

  python pretrain_cifar10.py --epochs 300 --out ckpt/cct2_cifar10.pth

Writes `ckpt/cct2_cifar10.pth` = {"model": state_dict, "acc": test top-1, ...}.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from common import build
from data import cifar10
from torch.utils.data import DataLoader


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking = True), y.to(device, non_blocking = True)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return 100.0 * correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type = int, default = 300)
    ap.add_argument("--batch", type = int, default = 128)
    ap.add_argument("--lr", type = float, default = 5.5e-4)
    ap.add_argument("--wd", type = float, default = 6e-2)
    ap.add_argument("--warmup", type = int, default = 10)
    ap.add_argument("--workers", type = int, default = 8)
    ap.add_argument("--data", default = "data")
    ap.add_argument("--out", default = "ckpt/cct2_cifar10.pth")
    ap.add_argument("--device", default = "cuda")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device)
    tr = DataLoader(cifar10(args.data, True, True),
                    batch_size = args.batch,
                    shuffle = True,
                    num_workers = args.workers,
                    pin_memory = True,
                    drop_last = True)
    te = DataLoader(cifar10(args.data, False, False),
                    batch_size = 512,
                    shuffle = False,
                    num_workers = args.workers,
                    pin_memory = True)

    # the pretrained backbone is plain CCT-2 (no adapters): "ft2" only selects the module set
    model = build("ft2", num_classes = 10, dropout = 0.0, attention_dropout = 0.1, stochastic_depth = 0.1).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(
        f"[pretrain] CCT-2/3x2 on CIFAR-10: {n:,} parameters, {args.epochs} epochs, "
        f"{len(tr.dataset):,} train / {len(te.dataset):,} test images",
        flush = True)

    opt = torch.optim.AdamW(model.parameters(), lr = args.lr, weight_decay = args.wd)
    crit = nn.CrossEntropyLoss(label_smoothing = 0.1)
    steps = len(tr)

    def lr_at(ep, it):
        t = ep + it / steps
        if t < args.warmup:
            return args.lr * t / args.warmup
        p = (t - args.warmup) / max(1e-9, args.epochs - args.warmup)
        return 1e-5 + 0.5 * (args.lr - 1e-5) * (1 + math.cos(math.pi * p))

    best, t0 = 0.0, time.time()
    Path(args.out).parent.mkdir(parents = True, exist_ok = True)
    for ep in range(args.epochs):
        model.train()
        tot = corr = 0
        loss_sum = 0.0
        for it, (x, y) in enumerate(tr):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep, it)
            x, y = x.to(device, non_blocking = True), y.to(device, non_blocking = True)
            out = model(x)
            loss = crit(out, y)
            opt.zero_grad(set_to_none = True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.numel()
            corr += (out.argmax(1) == y).sum().item()
            tot += y.numel()
        acc = evaluate(model, te, device)
        best = max(best, acc)
        if acc >= best:
            torch.save({"model": model.state_dict(), "acc": acc, "epoch": ep, "args": vars(args)}, args.out)
        print(
            f"[pretrain] ep {ep + 1:3d}/{args.epochs}  loss {loss_sum / tot:.4f}  "
            f"train {100.0 * corr / tot:5.2f}%  test {acc:5.2f}%  best {best:5.2f}%  "
            f"lr {opt.param_groups[0]['lr']:.2e}  {time.time() - t0:6.0f}s",
            flush = True)

    print(json.dumps({"best_test_acc": best, "out": args.out}))


if __name__ == "__main__":
    main()
