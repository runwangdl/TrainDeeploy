# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Shared pieces of the CCT-2 QLoRA accuracy study.

Model, int8 fake-quantisation, parameter freezing and the few-shot samplers. The model
code is *not* re-implemented here: cct_src/ is a copy of Onnx4Deeploy's
onnx4deeploy/models/pytorch_models/cct at commit c0bb97a (branch
feat/cct-advanced-strategies -- the one that has `lora_ffn`), so the
network that is fine-tuned here is bit-for-bit the network that is exported to ONNX and
deployed on GAP9.

Strategies (the names are the ones used in paper_figures/plot_fig5.py):

  full     every parameter, conv tokenizer included (the paper's "Full FT" row)
  lp       classifier head only
  ft1      last transformer block + head
  ft2      both transformer blocks + head
  lora1    LoRA r=4 on the last block (attention + FFN) + head
  lora2    LoRA r=4 on both blocks + head
  qlora1   lora1 with the frozen backbone fake-quantised to int8
  qlora2   lora2 with the frozen backbone fake-quantised to int8

The conv tokenizer is frozen in every strategy (as in the earlier study), and the head is
always trainable -- a transfer task has different classes, so its head is new anyway.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cct_src.cct import CCT  # noqa: E402

# CCT-2/3x2 for 32x32 inputs: the deployed configuration (embedding 128, 2 heads,
# mlp_ratio 1, 2 conv tokenizer layers) -- identical to AI_AGENT/scripts/cct_export.py.
CCT2_CFG = dict(img_size = 32,
                embedding_dim = 128,
                n_input_channels = 3,
                n_conv_layers = 2,
                kernel_size = 3,
                stride = 1,
                padding = 1,
                num_layers = 2,
                num_heads = 2,
                mlp_ratio = 1,
                positional_embedding = "learnable")

STRATEGIES = ["full", "lp", "ft1", "ft2", "lora1", "lora2", "qlora1", "qlora2"]
LORA_STRATEGIES = {"lora1", "lora2", "qlora1", "qlora2"}
QUANT_STRATEGIES = {"qlora1", "qlora2"}
LAST_BLOCK_ONLY = {"ft1", "lora1", "qlora1"}


def build(strategy: str,
          num_classes: int,
          lora_r: int = 4,
          lora_alpha: int = 16,
          dropout: float = 0.0,
          attention_dropout: float = 0.1,
          stochastic_depth: float = 0.1) -> CCT:
    """CCT-2 with the modules the strategy needs (LoRA adapters are structural)."""
    use_lora = strategy in LORA_STRATEGIES
    return CCT(num_classes = num_classes,
               dropout = dropout,
               attention_dropout = attention_dropout,
               stochastic_depth = stochastic_depth,
               use_lora = use_lora,
               lora_ffn = use_lora,
               lora_r = lora_r,
               lora_alpha = lora_alpha,
               **CCT2_CFG)


# --------------------------------------------------------------------------- quantisation
def fake_quantise_(model: nn.Module, verbose: bool = False) -> int:
    """Per-tensor symmetric int8 quantise-dequantise of the frozen backbone, in place.

    Exactly the rule AI_AGENT/scripts/cct_export.py applies before exporting a `*_qlora`
    graph: every parameter that is >= 2-D, has >= 1024 elements and whose name contains
    neither `bias` nor `lora`. scale = max|w| / 127, round-to-nearest, clip to [-127, 127].
    So the frozen weights seen here are the ones the int8 kernels see on GAP9.
    """
    n = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora" in name or "bias" in name or p.dim() < 2 or p.numel() < 1024:
                continue
            a = p.detach().float().cpu().numpy()
            amax = float(np.max(np.abs(a)))
            scale = np.float32(amax / 127.0 if amax > 0 else 1.0)
            q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
            p.copy_(torch.from_numpy(q.astype(np.float32) * scale).to(p.device, p.dtype))
            n += 1
            if verbose:
                print(f"    int8 {name:<60} max|w| {amax:.4f} scale {float(scale):.3e}")
    return n


# --------------------------------------------------------------------------- freezing
def apply_strategy(model: nn.Module, strategy: str, train_head: bool = True) -> dict:
    """Freeze everything the strategy does not train; returns a small report.

    The sets mirror `CCTExporter._get_trainable_params` (onnx4deeploy/models/cct_exporter.py),
    i.e. what is actually a graph input with a gradient on GAP9:

      lp    = "linear"       -> classifier.fc only
      ft1   = "last_block"   -> last block + attention_pool + norm + fc
      ft2   = "no_tokenizer" -> everything but the conv tokenizer
      lora* = "lora"         -> the lora_ adapters ... **plus classifier.fc**

    The head is added to the LoRA runs because a transfer task has a new label set, so a
    frozen randomly-initialised head cannot be compared against FT/LP at all. That variant is
    deployable: it is the `custom` strategy, and AI_AGENT/scripts/cct_export.py exports it as
    `cct2_lorahead`. The head is 1,290 parameters (5 KB), i.e. the LP row of the memory panel.
    """
    names = [n for n, _ in model.named_parameters()]
    last = max(int(n.split(".")[2]) for n in names if n.startswith("classifier.blocks."))
    blk = f"classifier.blocks.{last}."
    tail = ("classifier.attention_pool", "classifier.norm", "classifier.fc")
    for p in model.parameters():
        p.requires_grad_(False)

    if strategy == "full":
        trainable = list(names)  # the conv tokenizer too -- the paper's "Full FT" row
    elif strategy == "lp":
        trainable = [n for n in names if n.startswith("classifier.fc")]
    elif strategy == "ft1":
        trainable = [n for n in names if n.startswith(blk) or n.startswith(tail)]
    elif strategy == "ft2":
        trainable = [n for n in names if not n.startswith("tokenizer")]
    elif strategy in LORA_STRATEGIES:
        trainable = [
            n for n in names if ("lora_" in n and (strategy not in LAST_BLOCK_ONLY or n.startswith(blk))) or (
                train_head and n.startswith("classifier.fc"))
        ]
    else:
        raise ValueError(strategy)

    d = dict(model.named_parameters())
    for n in trainable:
        d[n].requires_grad_(True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    return dict(trainable_params = n_train, total_params = n_all, trainable_tensors = len(trainable), names = trainable)


def load_backbone(model: nn.Module, ckpt: str | Path, num_classes: int, keep_head: bool = False) -> tuple[int, int]:
    """Load a pretrained CCT-2 into `model`, dropping the head (different label set).

    `keep_head=True` keeps the CIFAR-10 classifier instead of re-initialising it. Both
    transfer tasks also have 10 classes, so the old head is a usable starting point -- and
    for a LoRA run whose head is frozen it is the only thing that makes the run meaningful.

    LoRA models have the base weights under `.linear.weight` in the FFN and `q_proj` etc. in
    attention, so the keys are remapped; adapters keep their initialisation.
    """
    sd = torch.load(ckpt, map_location = "cpu", weights_only = False)
    sd = sd.get("model", sd)
    tgt = model.state_dict()
    out, skipped = {}, 0
    for k, v in sd.items():
        if k.startswith("classifier.fc.") and not (keep_head and tgt[k].shape == v.shape):
            skipped += 1
            continue
        for cand in (k, k.replace("linear1.weight",
                                  "linear1.linear.weight"), k.replace("linear1.bias", "linear1.linear.bias"),
                     k.replace("linear2.weight",
                               "linear2.linear.weight"), k.replace("linear2.bias", "linear2.linear.bias")):
            if cand in tgt and tgt[cand].shape == v.shape:
                out[cand] = v
                break
        else:
            skipped += 1
    missing = [k for k in tgt if k not in out]
    model.load_state_dict(out, strict = False)
    return len(out), skipped, missing
