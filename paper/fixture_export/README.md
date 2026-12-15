# Exporting the training fixtures

The fixtures under `DeeployTest/Tests/Models/Training/` (training graph, optimizer graph,
inputs and reference losses) are produced by [Onnx4Deeploy](https://github.com/pulp-platform/Onnx4Deeploy),
the ONNX-level frontend of Section IV of the paper: it builds the PyTorch model, applies the
strategy that changes the forward graph (LoRA, frozen layers), differentiates with
onnxruntime-training, and applies the training-aware rewrites of Fig. 2 (ConvGrad split,
gradient accumulation, optimizer graph). It needs `onnxruntime-training==1.19.2`, which only
ships for x86_64 Linux; see its README for the pinned environment.

| Fixture family | Onnx4Deeploy | Command |
|---|---|---|
| `Autoencoder`, `DSCNN`, `ResNet8`, `MobileNetV1`, `SimpleMLP` | `devel` (PR #24, MLPerf Tiny compliant exporters) | `python3 Onnx4Deeploy.py -model <ResNet8\|MobileNetV1\|DSCNN-S\|Autoencoder-MLPerf> -mode train --n-batches 4` |
| `CCT` (FT-2), `CCT_1` (FT-1) | branch `feat/cct-advanced-strategies` (PR #25) | `cct_export.py cct2_ft <out>`, `cct_export.py cct1_ft <out>` (CCT-2 spec: img 32, emb 128, 2 heads, 2 tokenizer convs, mlp_ratio 1; `--training-strategy no_tokenizer`) |
| `CCT_LoRA_R1`, `CCT_1_LoRA_R1` | same | `cct_export.py cct2_lora <out>`, `cct_export.py cct1_lora <out>` (`--use-lora --lora-r 4`, adapters on attention and FFN) |
| `CCT_QLORA_FT`, `CCT_1_QLORA_FT` | same | `cct_export.py cct2_qlora <out>` (weights fake-quantised before export so the reference losses are those of the int8 backbone), then `make_qlora.py <out> <dst>` stores the frozen weights as int8 + Dequant, `fold_dequant_transposes.py <dst>/network.onnx` folds the exporter's transposes into the constant, and `cct_int8_tokenizer.py build` replaces the frozen tokenizer by its W8A8 integer form and regenerates the reference losses on its features |
| `ResNet8_LW`, `MobileNetV1_LW`, `DSCNN_LW` | `last_n` option of the exporters (not yet in the public Onnx4Deeploy); DS-CNN variants were derived by hand from the full graph | fixtures committed; the exporter option is not in the repository |

`cct_export.py` imports `onnx4deeploy.models.cct_exporter`; run it with `PYTHONPATH` pointing
at an Onnx4Deeploy checkout of the branch above.
