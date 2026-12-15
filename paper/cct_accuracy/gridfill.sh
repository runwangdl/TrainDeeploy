#!/bin/bash
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
# Complete the batch-1 learning-rate grid so that EVERY strategy sees the identical set
# {1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1} on BOTH tasks -- the "equal tuning budget" the paper
# will claim in sec. VII-A. Missing before this: Full FT never saw 1e-1, and nobody saw 3e-1,
# which left LP's selected 1e-1 sitting on the grid boundary.
# Recipe identical to b1lr.sh / fullb1.sh: plain SGD, batch 1, 10 epochs, cosine to 5e-4,
# r=4 alpha=8, validation split, seeds 100-104.
set -u
cd "$(dirname "$0")"
PY=$HOME/qlora_env/bin/python
mkdir -p results/b1_gridfill logs
ALL="full lp ft1 lora1 qlora1 ft2 lora2 qlora2"

run() {   # gpu dataset strategies lr tag
  CUDA_VISIBLE_DEVICES=$1 $PY fewshot.py --ckpt ckpt/cct2_cifar10.pth \
      --datasets "$2" --strategies $3 --seeds 5 --seed0 100 --shots 50 \
      --epochs 10 --batch 1 --optimizer sgd --momentum 0 \
      --lr "$4" --lr-full "$4" --lr-min 5e-4 --wd 0 --avg-last 1 \
      --lora-r 4 --lora-alpha 8 --workers 1 --eval-on val \
      --out "results/b1_gridfill/$2_$5_$4.json" \
      > "logs/gridfill_$2_$5_$4.log" 2>&1
}

( run 0 mnist   "$ALL" 3e-1 all; run 0 mnist   full 1e-1 full ) &
( run 1 eurosat "$ALL" 3e-1 all; run 1 eurosat full 1e-1 full ) &
wait
echo "gridfill done"
