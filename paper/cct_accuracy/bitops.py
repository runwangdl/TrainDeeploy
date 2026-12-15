# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""BitOps per training step: the cost metric that separates QLoRA from LoRA.

A FLOP count cannot. QLoRA runs the same graph with the same shapes, so it performs the same
number of multiply-accumulates; what changes is the *width* of the operands, because the
frozen backbone's weights are int8 instead of float32. BitOps charges each MAC by its operand
widths (the usual convention, Baskin et al. 2018):

    BOPs = sum_i  MAC_i * b_weight_i * b_activation_i

An int8 x fp32 product costs 8*32 = 256 against fp32 x fp32's 32*32 = 1024: a 4x saving on
exactly the tensors QLoRA quantises.

The split is measured, not modelled. `torch.utils.flop_counter.FlopCounterMode` is subclassed
so that every dispatched matmul/convolution -- forward and backward, adapters and attention's
own QK^T/PV included -- is attributed to one of two buckets by looking at whether one of its
operands *is* a quantised weight tensor:

  q32   one operand is a frozen weight that `fake_quantise_` stores as int8  -> 8 x 32
  f32   everything else: trainable weights, LoRA adapters, activation x activation -> 32 x 32

The buckets therefore sum to the FLOP total by construction, which the script asserts.

  python bitops.py [rank]        default rank 4
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
from common import QUANT_STRATEGIES, apply_strategy, build
from torch.utils.flop_counter import FlopCounterMode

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
G = 1e9


def is_quantised(name: str, p: nn.Parameter) -> bool:
    """Exactly the tensors fake_quantise_ converts, minus any that stayed trainable."""
    return not p.requires_grad and p.dim() >= 2 and p.numel() >= 1024 \
        and "bias" not in name and "lora" not in name


class SplitFlopCounter(FlopCounterMode):
    """FlopCounterMode that also reports how many FLOPs touched a quantised weight."""

    def __init__(self, marked: set[int]):
        super().__init__(display = False)
        self.marked = marked
        self.q_flops = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        before = self.get_total_flops()
        out = super().__torch_dispatch__(func, types, args, kwargs or {})
        delta = self.get_total_flops() - before
        if delta and any(
                isinstance(a, torch.Tensor) and a.untyped_storage().data_ptr() in self.marked
                for a in args
                if isinstance(a, torch.Tensor)):
            self.q_flops += delta
        return out


def measure(model: nn.Module, x: torch.Tensor) -> tuple[int, int]:
    """(FLOPs touching a quantised weight, total FLOPs) for one forward+backward step."""
    marked = {p.untyped_storage().data_ptr() for n, p in model.named_parameters() if is_quantised(n, p)}
    model.train()
    with SplitFlopCounter(marked) as c:
        model(x).sum().backward()
        q, total = c.q_flops, c.get_total_flops()
    model.zero_grad(set_to_none = True)
    return q, total


def main():
    rank = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    x = torch.randn(1, 3, 32, 32)
    print(f"LoRA rank {rank}, alpha {2 * rank}\n")
    print("| Strategy | FLOP/step (M) | of which int8-weight (M) | BitOps (G) | vs all-fp32 |")
    print("|---|---:|---:|---:|---:|")
    for st in ORDER:
        model = build(st, num_classes = 10, lora_r = rank, lora_alpha = 2 * rank)
        apply_strategy(model, st)
        q, total = measure(model, x)
        assert 0 <= q <= total, (q, total)
        quantised = st in QUANT_STRATEGIES
        # a FLOP is half a MAC's two operations; BOPs are charged per MAC
        macs_q, macs_f = q / 2, (total - q) / 2
        bops = macs_q * (8 * 32 if quantised else 32 * 32) + macs_f * 32 * 32
        bops_fp32 = (total / 2) * 32 * 32
        print(f"| {LABEL[st]} | {total / 1e6:.1f} | {q / 1e6:.1f} | {bops / G:.1f} | "
              f"{100 * bops / bops_fp32:.0f}% |")


if __name__ == "__main__":
    main()
