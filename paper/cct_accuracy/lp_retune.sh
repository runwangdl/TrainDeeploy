#!/bin/bash
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
# LP's validation optimum on MNIST moved from 1e-1 to 3e-1 once the grid was extended
# (85.46 -> 86.92, with 1e0 at 86.00 on the far side, so 3e-1 is interior). Re-run its
# 30 reported seeds at the new rate. EuroSAT is unchanged (1e-1 stays the interior optimum).
set -u
cd "$(dirname "$0")"
$HOME/qlora_env/bin/python fewshot.py --ckpt ckpt/cct2_cifar10.pth \
  --datasets mnist --strategies lp --seeds 30 --seed0 0 --shots 50 --epochs 10 --batch 1 \
  --optimizer sgd --momentum 0 --lr 3e-1 --lr-full 3e-1 --lr-min 5e-4 --wd 0 \
  --avg-last 1 --lora-r 4 --lora-alpha 8 --workers 1 --eval-on test \
  --out results/b1_tuned/mnist_lp.json > logs/lp_retune.log 2>&1
echo "lp retune done"
