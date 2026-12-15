# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Cost columns of the fine-tuning ablation table, computed from the actual model.

  python cost_table.py

For every strategy: trainable parameters (count and MB), the memory the *stored* parameters
need (Param Mem.), and the forward/backward FLOPs of one training step. Nothing here is
copied from a paper -- the numbers come from building each model and counting.

Param Mem. is what has to be resident to run the step:
  fp32 rows   every parameter in float32, adapters included;
  QLoRA rows  the frozen backbone in int8 (the tensors `fake_quantise_` touches: >= 2-D,
              >= 1024 elements, no `bias`/`lora` in the name -- one byte each plus one
              float32 scale per tensor), everything else still float32.

FLOPs are counted with hooks, 2 x MAC per multiply-accumulate, batch 1:
  forward   all layers;
  backward  2 x forward FLOPs of the layers that need an input gradient, 1 x for a layer
            whose weight gradient is needed but whose input gradient is not (the first
            trainable layer stops the chain).
This is the standard "backward costs twice the forward" model, applied per layer rather
than globally, which is what makes LP and LoRA cheaper than FT.
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
from common import QUANT_STRATEGIES, STRATEGIES, apply_strategy, build

MB = 1024.0**2
LABEL = {
    "full": "Full FT",
    "lp": "LP",
    "ft1": "FT-1",
    "lora1": "LoRA-1",
    "qlora1": "QLoRA-1",
    "ft2": "FT-2",
    "lora2": "LoRA-2",
    "qlora2": "QLoRA-2"
}
ORDER = ["full", "lp", "ft1", "lora1", "qlora1", "ft2", "lora2", "qlora2"]


def quantised_bytes(model: nn.Module) -> int:
    """Stored size with the frozen backbone in int8 (same selection as fake_quantise_).

    A trainable tensor stays float32 even if it would otherwise qualify: the classifier head
    is trained here, so it is not part of the int8 backbone.
    """
    total = 0
    for name, p in model.named_parameters():
        if p.requires_grad or "lora" in name or "bias" in name or p.dim() < 2 or p.numel() < 1024:
            total += 4 * p.numel()
        else:
            total += p.numel() + 4  # int8 weights + one float32 per-tensor scale
    return total


def flops(model: nn.Module, x: torch.Tensor) -> tuple[float, float]:
    """(forward, forward+backward) FLOPs of one step, in millions.

    Counted with torch.utils.flop_counter, which sees every matmul/convolution dispatched by
    the autograd graph. That matters here: the LoRA adapters are raw `x @ A @ B` products on
    nn.Parameters, not nn.Linear modules, so a module-hook counter misses them entirely and
    reports the same cost for every rank. Attention's own QK^T / PV matmuls are counted too.
    """
    from torch.utils.flop_counter import FlopCounterMode
    model.train()
    with FlopCounterMode(display = False) as fwd:
        out = model(x)
    f_fw = fwd.get_total_flops()
    with FlopCounterMode(display = False) as bwd:
        out.sum().backward()
    f_bw = bwd.get_total_flops()
    model.zero_grad(set_to_none = True)
    return f_fw / 1e6, (f_fw + f_bw) / 1e6


def main():
    rank = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    x = torch.randn(1, 3, 32, 32, requires_grad = False)
    print(f"LoRA rank {rank}, alpha {2 * rank}")
    print("| Strategy | LoRA | fwd (M) | FLOP/step (M) | Train. Param. (MB) | "
          "Param Mem. (MB) | trainable | stored params |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for st in ORDER:
        model = build(st, num_classes = 10, lora_r = rank, lora_alpha = 2 * rank)
        rep = apply_strategy(model, st)
        fw_flops, total_flops = flops(model, x)
        stored = quantised_bytes(model) if st in QUANT_STRATEGIES else \
            4 * sum(p.numel() for p in model.parameters())
        n_stored = sum(p.numel() for p in model.parameters())
        print(f"| {LABEL[st]} | {'yes' if 'lora' in st else 'no'} | {fw_flops:.1f} | {total_flops:.1f} | "
              f"{4 * rep['trainable_params'] / MB:.3f} | {stored / MB:.3f} | "
              f"{rep['trainable_params']:,} | {n_stored:,} |")


if __name__ == "__main__":
    main()
