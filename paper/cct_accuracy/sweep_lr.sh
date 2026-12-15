#!/bin/bash
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
# Learning-rate selection for the 50-shot runs, on the VALIDATION split (seeds 100-104), so
# the reported test numbers are never used to choose a hyper-parameter.
#
#   bash sweep_lr.sh            -> results/sweep/<dataset>_<family>_<lr>.json + logs/sweep_*.log
#
# Two families, because they need different scales:
#   head/adapters (lp, lora1, lora2, qlora1, qlora2): 3e-4 .. 1e-2
#   full blocks   (ft1, ft2):                         1e-5 .. 3e-4
# Four jobs run at once, one per GPU of the machine.
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/qlora_env/bin/python}
SEEDS=${SEEDS:-5}
SEED0=${SEED0:-100}
EPOCHS=${EPOCHS:-50}
mkdir -p results/sweep logs

ADAPT="lp lora1 lora2 qlora1 qlora2"
FULL="ft1 ft2"

run() {   # gpu dataset family lr
  local gpu=$1 ds=$2 fam=$3 lr=$4
  local strat=$([ "$fam" = adapt ] && echo "$ADAPT" || echo "$FULL")
  CUDA_VISIBLE_DEVICES=$gpu $PY fewshot.py --ckpt ckpt/cct2_cifar10.pth \
      --datasets "$ds" --strategies $strat --seeds "$SEEDS" --seed0 "$SEED0" \
      --epochs "$EPOCHS" --workers 2 --eval-on val \
      --lr "$lr" --lr-full "$lr" \
      --out "results/sweep/${ds}_${fam}_${lr}.json" \
      > "logs/sweep_${ds}_${fam}_${lr}.log" 2>&1
}

serial() {   # gpu dataset family lr...
  local gpu=$1 ds=$2 fam=$3; shift 3
  for lr in "$@"; do run "$gpu" "$ds" "$fam" "$lr"; done
}

serial 0 mnist   adapt 3e-4 1e-3 3e-3 1e-2 &
serial 1 eurosat adapt 3e-4 1e-3 3e-3 1e-2 &
serial 2 mnist   full  1e-5 3e-5 1e-4 3e-4 &
serial 3 eurosat full  1e-5 3e-5 1e-4 3e-4 &
wait
echo "sweep done"
