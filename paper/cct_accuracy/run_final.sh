#!/bin/bash
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
# The reported runs: 7 strategies x 2 datasets x 30 seeds, each at the learning rate the
# validation sweep chose (results/best_lr.json, written by pick_lr.py).
#
#   bash run_final.sh        -> results/final/<dataset>_<strategy>.json, logs/final_*.log
#
# One (dataset, strategy) pair per job, four at a time (one per GPU).
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/qlora_env/bin/python}
SEEDS=${SEEDS:-30}
EPOCHS=${EPOCHS:-50}
mkdir -p results/final logs

read_lr() { $PY -c "import json;print(json.load(open('results/best_lr.json'))['$1/$2'])"; }

job() {   # gpu dataset strategy
  local gpu=$1 ds=$2 st=$3 lr
  lr=$(read_lr "$ds" "$st")
  CUDA_VISIBLE_DEVICES=$gpu $PY fewshot.py --ckpt ckpt/cct2_cifar10.pth \
      --datasets "$ds" --strategies "$st" --seeds "$SEEDS" --seed0 0 \
      --epochs "$EPOCHS" --workers 2 --eval-on test --lr "$lr" --lr-full "$lr" \
      --out "results/final/${ds}_${st}.json" > "logs/final_${ds}_${st}.log" 2>&1
}

i=0
for ds in mnist eurosat; do
  for st in lp ft1 ft2 lora1 lora2 qlora1 qlora2; do
    ( job $((i % 4)) "$ds" "$st" ) &
    i=$((i + 1))
    [ $((i % 4)) -eq 0 ] && wait
  done
done
wait
echo "final runs done"
