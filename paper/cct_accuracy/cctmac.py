# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Measured MACs for the CCT-2 row of the benchmark table (see result_check 13.z15)."""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import torch
import torch.nn as nn
from common import apply_strategy, build
from torch.utils.flop_counter import FlopCounterMode

M = 1e6
x = torch.randn(1, 3, 32, 32)


def fwd_macs(model, only = None):
    tot = {}
    hs = []

    def hook(name):

        def f(mod, inp, out):
            if isinstance(mod, nn.Linear):
                n = inp[0].numel() // inp[0].shape[-1]
                tot[name] = tot.get(name, 0) + n * mod.in_features * mod.out_features
            else:
                tot[name] = tot.get(name, 0) + out.numel() * mod.in_channels * \
                    mod.kernel_size[0] * mod.kernel_size[1] // mod.groups

        return f

    for n, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            hs.append(m.register_forward_hook(hook(n)))
    model.eval()
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return tot


m = build("ft2", num_classes = 10)
apply_strategy(m, "ft2")
per = fwd_macs(m)
tok = sum(v for k, v in per.items() if k.startswith("tokenizer"))
rest = sum(v for k, v in per.items() if not k.startswith("tokenizer"))
print(f"params total          {sum(p.numel() for p in m.parameters()):>10,}")
print(f"  tokenizer (frozen)  {sum(p.numel() for n,p in m.named_parameters() if n.startswith('tokenizer')):>10,}")
print(f"  trainable (ft2)     {sum(p.numel() for p in m.parameters() if p.requires_grad):>10,}")
print()
print(
    f"forward MACs, GEMM/conv only   tokenizer {tok/M:6.2f} M   transformer {rest/M:6.2f} M   total {(tok+rest)/M:6.2f} M"
)

# with the attention products, via the flop counter (2 FLOP per MAC)
m2 = build("ft2", num_classes = 10)
apply_strategy(m2, "ft2")
m2.eval()
with FlopCounterMode(display = False) as c:
    with torch.no_grad():
        m2(x)
    f_fwd = c.get_total_flops()
print(f"forward MACs, all matmuls incl. QK^T/PV                                  {f_fwd/2/M:6.2f} M")

m3 = build("ft2", num_classes = 10)
apply_strategy(m3, "ft2")
m3.train()
with FlopCounterMode(display = False) as c:
    m3(x).sum().backward()
    f_tot = c.get_total_flops()
print(f"training-step MACs (fwd+bwd, tokenizer frozen so no weight grad for it)  {f_tot/2/M:6.2f} M")
print(f"  of which backward                                                      {(f_tot-f_fwd)/2/M:6.2f} M")
