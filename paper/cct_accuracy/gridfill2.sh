#!/bin/bash
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
# LP's optimum is still on the grid boundary at 3e-1 on MNIST (86.92 vs 85.46 at 1e-1): it trains
# only the 640-parameter classifier head, so it tolerates rates that destroy every other row.
# Add 1e0 for ALL strategies (the grid stays identical across strategies by construction).
set -u
cd "$(dirname "$0")"
PY=$HOME/qlora_env/bin/python
mkdir -p results/b1_gridfill logs
ALL="full lp ft1 lora1 qlora1 ft2 lora2 qlora2"
run() {
  CUDA_VISIBLE_DEVICES=$1 $PY fewshot.py --ckpt ckpt/cct2_cifar10.pth \
      --datasets "$2" --strategies $ALL --seeds 5 --seed0 100 --shots 50 \
      --epochs 10 --batch 1 --optimizer sgd --momentum 0 \
      --lr "$3" --lr-full "$3" --lr-min 5e-4 --wd 0 --avg-last 1 \
      --lora-r 4 --lora-alpha 8 --workers 1 --eval-on val \
      --out "results/b1_gridfill/$2_all_$3.json" > "logs/gridfill_$2_all_$3.log" 2>&1
}
run 0 mnist   1e0 &
run 1 eurosat 1e0 &
wait
echo "gridfill2 done"
