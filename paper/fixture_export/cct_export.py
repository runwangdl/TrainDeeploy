#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""cct_export.py <variant> <out_root> — export one CCT training variant at the
official CCT-2 spec (img 32, emb 128, 2 heads, 2 tokenizer convs -> 64 tokens,
mlp_ratio 1), 4 mini-batches, into <out_root>/<variant>_train (+ _optimizer).

Needs onnxruntime-training 1.19.2 (x86_64 Linux only):
  PYTHONPATH=<Onnx4Deeploy checkout> python3 cct_export.py cct1_ft <out_root>

variants:
  cct2_ft    2 blocks, tokenizer frozen (= Tests/Models/Training/CCT/cct_train)
  cct2_tok   2 blocks, everything trainable incl. the conv tokenizer
  cct1_ft    1 block,  tokenizer frozen
  cct2_lora  2 blocks, LoRA r=4 on attention + FFN (= CCT_LoRA_R1)
  cct1_lora  1 block,  LoRA r=4 on attention + FFN
  cct2_qlora / cct1_qlora
             the LoRA variants with the frozen backbone int8. The weights are
             fake-quantised in PyTorch BEFORE export (per-tensor symmetric int8,
             the formula of tools/models/make_qlora.py), so ORT's reference losses
             are those of the int8 backbone; run make_qlora.py on the export
             afterwards to store them as int8 + Dequant.
"""
import collections
import os
import sys

V, ROOT = sys.argv[1], sys.argv[2]
SPEC = {
    "cct2_ft":
        dict(num_layers = 2, training_strategy = "no_tokenizer"),
    "cct2_tok":
        dict(num_layers = 2, training_strategy = "full"),
    "cct1_ft":
        dict(num_layers = 1, training_strategy = "no_tokenizer"),
    "cct2_lora":
        dict(num_layers = 2, use_lora = True, lora_ffn = True, training_strategy = "lora"),
    "cct1_lora":
        dict(num_layers = 1, use_lora = True, lora_ffn = True, training_strategy = "lora"),
    # LoRA graph with every adapter frozen: same forward as cct2_lora, only the head trains.
    "cct2_lorafrz":
        dict(num_layers = 2,
             use_lora = True,
             lora_ffn = True,
             training_strategy = "custom",
             custom_trainable_params = ["classifier_fc_weight", "classifier_fc_bias"]),
    # LoRA graph with the adapters AND the head trainable -- same forward, adds adapter grads.
    "cct2_lorahead":
        dict(num_layers = 2,
             use_lora = True,
             lora_ffn = False,
             training_strategy = "custom",
             custom_trainable_params = [
                 "classifier_blocks_1_self_attn_lora_q_A", "classifier_blocks_1_self_attn_lora_q_B"
             ]),
    "cct2_lastblk":
        dict(num_layers = 2, training_strategy = "last_block"),
    # linear probing: only the classification head trains (no adapters in the graph)
    "cct2_lp":
        dict(num_layers = 2, training_strategy = "linear"),
    # LoRA on the last block only. use_lora is model-wide, so the graph still computes the
    # block-0 adapters in the forward pass (~1% of its MACs); only the block-1 adapters train.
    "cct2_lora1":
        dict(num_layers = 2,
             use_lora = True,
             lora_ffn = True,
             training_strategy = "custom",
             custom_trainable_params = [
                 'classifier_blocks_1_self_attn_lora_q_A', 'classifier_blocks_1_self_attn_lora_q_B',
                 'classifier_blocks_1_self_attn_lora_k_A', 'classifier_blocks_1_self_attn_lora_k_B',
                 'classifier_blocks_1_self_attn_lora_v_A', 'classifier_blocks_1_self_attn_lora_v_B',
                 'classifier_blocks_1_self_attn_lora_proj_A', 'classifier_blocks_1_self_attn_lora_proj_B',
                 'classifier_blocks_1_linear1_lora_A', 'classifier_blocks_1_linear1_lora_B',
                 'classifier_blocks_1_linear2_lora_A', 'classifier_blocks_1_linear2_lora_B'
             ]),
    "cct2_loraattn":
        dict(num_layers = 2, use_lora = True, lora_ffn = False, training_strategy = "lora"),
    "cct2_qlora":
        dict(num_layers = 2, use_lora = True, lora_ffn = True, training_strategy = "lora"),
    "cct1_qlora":
        dict(num_layers = 1, use_lora = True, lora_ffn = True, training_strategy = "lora"),
}[V]
QUANT = V.endswith("_qlora")
BASE = dict(img_size = 32,
            embedding_dim = 128,
            num_heads = 2,
            num_classes = 10,
            mlp_ratio = 1,
            lora_b_init_std = 0.02,
            n_conv_layers = 2,
            n_batches = 4,
            n_accum = 1,
            batch_size = 1,
            dataset = "random")

from onnx4deeploy.models.cct_exporter import CCTExporter  # noqa: E402

out = os.path.join(ROOT, f"{V}_train")  # '_train' suffix -> optimizer dir derived next to it
os.makedirs(out, exist_ok = True)
ex = CCTExporter(save_path = out)
ex._config_overrides = {**BASE, **SPEC}
ex.load_config()
m = ex.create_model()
shapes = collections.Counter(tuple(p.shape) for n, p in m.named_parameters() if p.dim() == 2 and min(p.shape) >= 16)
n_lora = sum(1 for n, _ in m.named_parameters() if "lora" in n)
print(f"[{V}] 2-D weights {dict(shapes)}  lora params {n_lora}")
assert not any(256 in s for s in shapes), "FFN hidden 256: mlp_ratio not applied"
if SPEC.get("lora_ffn"):
    assert any("linear1.lora" in n for n, _ in m.named_parameters()), "FFN LoRA missing"
if QUANT:
    import numpy as np
    import torch
    _create = ex.create_model

    def create_fakequant():
        model = _create()
        n = 0
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora" in name or "bias" in name or p.dim() < 2 or p.numel() < 1024:
                    continue
                a = p.detach().numpy()
                amax = float(np.max(np.abs(a)))
                scale = np.float32(amax / 127.0 if amax > 0 else 1.0)  # the kernel's float32 scale
                q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
                p.copy_(torch.from_numpy(q.astype(np.float32) * scale))
                n += 1
        print(f"[{V}] fake-quantised {n} frozen weights to int8 grid")
        return model

    ex.create_model = create_fakequant
ex.export_training()
print(f"[{V}] exported to {out}")
