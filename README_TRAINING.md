<div align="center">

**[Inference](README.md) · [On-Device Training (this page)](README_TRAINING.md)**

</div>

# On-Device Training with Deeploy

This document describes the **end-to-end training extension** built on top of Deeploy. Two targets are supported: the [Siracusa](https://arxiv.org/abs/2312.14750) SoC simulated in GVSoC, whose toolchain is public and is used as the running example below, and GAP9 in GVSoC and on the evaluation kit, the target of the paper. It covers the architecture, the supported model zoo, how to run a training test, [how to train on GAP9](#training-on-gap9), [how the experiments of the paper map to this repository](#reproducing-the-paper), and how to add a new model.

---

## Overview

Deeploy's inference pipeline compiles an ONNX graph into tiled C code. The training extension adds a second compilation stage: given an ONNX *training graph* (forward + backward ops, gradient accumulation, and a separate optimizer subgraph), Deeploy generates:

| Network | Entry points | What it does |
|---|---|---|
| **TrainingNetwork** | `InitTrainingNetwork` / `RunTrainingNetwork` | Forward pass + backward pass + `InPlaceAccumulatorV2` gradient accumulation |
| **OptimizerNetwork** | `InitOptimizerNetwork` / `RunOptimizerNetwork` | SGD weight update (compiled as a second Deeploy graph) |

The Siracusa C harness (`DeeployTest/Platforms/Siracusa/src/deeploytraintest.c`) orchestrates the two networks in the standard accumulate-then-update loop:

```
InitTrainingNetwork()
InitOptimizerNetwork()

for update_step in [0, N_TRAIN_STEPS):
    for accum_step in [0, N_ACCUM_STEPS):
        lazy_reset_grad = (accum_step == 0)   # reset on first, accumulate on rest
        load mini-batch data
        RunTrainingNetwork()                   # fwd + bwd + grad acc
        store loss
    RunOptimizerNetwork()                      # SGD weight update
```

All memory transfers between L2 and L3 (HyperRAM) are handled transparently by the `l3_aware_copy` helper using `ram_read` / `ram_write`.

---

## Memory Layout

### TrainingNetwork inputs

```
[0 .. TRAINING_NUM_DATA_INPUTS-1]            data + labels  (change every mini-batch)
[TRAINING_NUM_DATA_INPUTS ..
 .. TRAINING_GRAD_BUF_START_IDX-1]           trainable weights  (persistent, updated after each optimizer step)
[TRAINING_GRAD_BUF_START_IDX ..
 .. +TRAINING_NUM_GRAD_INPUTS-1]             gradient accumulation buffers  (persistent, zeroed at start)
[DeeployNetwork_num_inputs-1]                lazy_reset_grad  (uint8, set by harness)
```

### OptimizerNetwork inputs and outputs

Inputs (interleaved weight + grad pairs, one pair per trainable parameter):

```
DeeployOptNetwork_inputs[2*i]     weight_i      ← TrainingNetwork weight buffer i
DeeployOptNetwork_inputs[2*i+1]   grad_acc_i    ← TrainingNetwork grad buffer i
```

Outputs (one updated weight per parameter):

```
DeeployOptNetwork_outputs[i]      weight_i_updated  → copied back to TrainingNetwork weight buffer i
```

If the codegen detects that the optimizer's output buffer already aliases the training network's weight buffer (same pointer), the copy is skipped and the update is in-place.

---

## Supported Models

All models run on **Siracusa / GVSoC** and are validated by loss comparison against ORT reference values.

### L2-resident (weights + activations fit in L2)

| Model | L1 size | Steps | Tolerance | Notes |
|---|---|---|---|---|
| **SimpleMLP** | 64 KB | 4 | 1e-3 (default) | Baseline sanity check |
| **Autoencoder-tiny** | 128 KB | 4 | 1e-3 (default) | Bit-exact |
| **DSCNN-XS** | 128 KB | 4 | 1e-3 (default) | MLPerf keyword-spotting backbone |

### L3-spill (weights or activations overflow L2; tiled through HyperRAM)

| Model | L1 size | Steps | Tolerance | Notes |
|---|---|---|---|---|
| **ResNet8** | 128 KB | 4 | 1e-3 (default) | Bit-exact (0/4 errors) |
| **MobileNetV1-0.25** | 128 KB | 4 | 5e-3 | FP32 parallel-reduction noise; per-gradient verification confirms no kernel bug |
| **CCT** | 128 KB | 4 | 5e-3 | Step-0 forward drift ~1.5e-3 (FP reduction order on attention) |
| **CCT-LoRA** | 128 KB | 4 | 1e-3 (default) | 4-step test (2 optimizer steps × 2 accum steps); max diff 2.2e-5 |

---

## Running a Training Test

From the `DeeployTest/` directory:

```bash
# Code-generate, build, and simulate a single training model
python deeployTrainingRunner_tiled_siracusa.py \
    -t Tests/Models/Training/ResNet8/resnet8_train \
    --cores 8 --l1 128000 --l2 2000000 \
    --defaultMemLevel L3

# Run the full CI training suite via pytest
pytest test_platforms.py -m 'siracusa_tiled and training' -v
```

Key CLI flags:

| Flag | Default | Meaning |
|---|---|---|
| `-t` | — | Path to the training test directory (required) |
| `--cores` | `8` | Number of PULP cluster cores |
| `--l1` | `64000` | L1 scratchpad size in bytes |
| `--l2` | `1024000` | L2 budget in bytes |
| `--defaultMemLevel` | `L2` | `L2` keeps all buffers in L2; `L3` spills weights/activations to HyperRAM |
| `--n-steps` | auto | `N_TRAIN_STEPS`: optimizer steps (auto-detected from `inputs.npz`) |
| `--n-accum` | auto | `N_ACCUM_STEPS`: mini-batches per update step (auto-detected) |
| `--num-data-inputs` | auto | Number of data inputs that change per mini-batch; required when there is only one mini-batch in `inputs.npz` |
| `--optimizer-dir` | auto | Directory containing the optimizer `network.onnx`; default derived by replacing `_train` with `_optimizer` |
| `--tolerance` | `1e-3` | Absolute loss tolerance for pass/fail; overrides the value in `TRAINING_MODEL_OVERRIDES` |
| `--memAllocStrategy` | `MiniMalloc` | Memory allocation strategy (`MiniMalloc`, `TetrisRandom`, `TetrisCo-Opt`) |
| `--searchStrategy` | `random-max` | CP solver search strategy (`random-max`, `max`, `min`) |
| `--doublebuffer` | off | Enable double-buffering for DMA transfers |
| `--skipgen` | off | Skip code generation and reuse existing `TEST_SIRACUSA/` build |
| `--skipsim` | off | Skip GVSoC simulation (code-gen and build only) |

The runner generates code in `DeeployTest/TEST_SIRACUSA/Tests/Models/Training/<model>/` and calls CMake + GVSoC automatically.

---

## Training on GAP9

The GAP9 SDK is not publicly distributed, so the GAP9 flow needs the container described in [README_GAP9.md](README_GAP9.md). Inside it, from the `DeeployTest/` directory:

```bash
# All tiled GAP9 training tests (GVSoC); these are the jobs of .github/workflows/ci-platform-gap9.yml
pytest test_platforms.py -m 'gap9_tiled and training' -v

# A single model through the runner
python deeployTrainingRunner_tiled_gap9.py \
    -t Tests/Models/Training/DSCNN/dscnn_train \
    --cores 8 --l1 128000 --l2 1024000 --defaultMemLevel L2 \
    -D CC_STACK_SIZE=4096 -D SLAVESTACKSIZE=512
```

The per-model L1 budgets, L2 budgets, stack sizes and promotion settings used by the tests are in `DeeployTest/test_gap9_tiled_config.py` (`*_TRAINING_MODELS` and `TRAINING_MODEL_OVERRIDES`). The comments next to each entry record why the value was chosen and the cycle count measured with it. `-D NAME=VALUE` forwards a CMake cache variable to the build; `CC_STACK_SIZE` and `SLAVESTACKSIZE` size the cluster stacks, which share L1 with the tile arena.

GAP9-specific runner flags, in addition to the ones listed above:

| Flag | Meaning |
|---|---|
| `--convChannelsFirst` | Keep forward convolutions channels-first and bind the CHW kernels (ResNet-8, MobileNetV1) |
| `--identitySchedule` | Deploy in the exporter node order instead of the memory-minimising schedule |
| `--promoteToL2 --promoteToL2Strategy <s> --promoteToL2Headroom <bytes>` | Promote L3 tensors into the L2 space left after tile staging; `traffic-per-peak` is the strategy of the paper |
| `--promoteToL2Strategy ilp` | Oracle for the line above: solves the same residency problem exactly under its live-sum relaxation (HiGHS via `scipy.optimize.milp`, needs `scipy>=1.9`, sub-second on the paper's models) and prints how much of that optimum `traffic-per-peak` reaches. Not a deployment strategy: the bound ignores allocator fragmentation, so a solution that packs the budget to the byte can still fail MiniMalloc at tile time |
| `--promoteToL2FetchBytes <json>` | Measured per-tensor L3-L2 traffic used to rank promotion candidates; harvested with `DEEPLOY_FETCH_HARVEST=<json>` on the same deployment with nothing promoted |
| `--promoteToL2AliasGroups`, `--promoteToL2OptimizerTraffic`, `--promoteToL2SkipOpsKeep=<ops>` | Promotion refinements used by the CCT-2 deployment (see its `gen_args` in `TRAINING_MODEL_OVERRIDES`) |
| `--recomputeSchedule <json>` | Replay a gradient-checkpointing schedule on the deployed graph |
| `--plotMemAlloc` | Write `deeployStates/memory_alloc.html`, the per-level allocation over the schedule |
| `--profileTiling` | Per-node cycle counts (compute, L2-L1 DMA, L3-L2 DMA) printed by the harness |
| `-s board` | Build a flash image for the GAP9 evaluation kit instead of running GVSoC (`-D GAP9_READFS_PAD=ON` is the default and pads the readfs image tail, see `cmake/gap9/readfs_pad.py`) |
| `--powerMeasurement --freqFC 370 --freqCL 370 --freqPE 370 -D VOLTAGE=800` | Set the 370 MHz / 0.8 V operating point and toggle GPIO 89 around the training loop for an external power analyser; only with `-s board` |
| `-D GPIO_PHASE=1|2|3`, `-D MARKER_TICKS=<n>`, `-D HOLD_AT_END=1`, `-D POWER_FWDBWD_MARK=1` | Shape of the power-capture window (training dispatch only, optimizer only, or both with tick markers); see `DeeployTest/Platforms/GAP9/src/deeploytraintest.c` |

Every run prints `Errors: N out of M` (the per-step loss check against the reference exported with the graph) and `BENCH train_cycles=... opt_cycles=...` (cycles of all training-network and optimizer dispatches of the run). A latency number is only meaningful together with its `Errors: 0`. The paper reports `(train_cycles + opt_cycles) / N_TRAIN_STEPS` per step, converted to milliseconds at 370 MHz; GVSoC counts are at the same cluster frequency, but its HyperRAM model is optimistic, so L3-backed models run 10 to 70 % slower on the board than in simulation.

---

## Reproducing the Paper

All evaluation in the paper is on GAP9 (GVSoC for memory and cycle counts, the GAP9 evaluation kit for the reported latencies, and a Nordic PPK2 for power). The training graphs themselves (Section IV, Fig. 2) are built by [Onnx4Deeploy](https://github.com/pulp-platform/Onnx4Deeploy), a separate repository; the exported graphs are committed here as fixtures, and [Test Artifacts](#test-artifacts) and [`paper/fixture_export/`](paper/fixture_export/) say how to regenerate them. This section lists, per figure and table, the test, command or fixture that produced it. Commands are run from `DeeployTest/` inside the GAP9 container. Each configuration shares the base flags of its model:

```bash
AE="-t Tests/Models/Training/Autoencoder/autoencoder_train --cores 8 --l1 122000 --l2 1024000 --defaultMemLevel L3 --doublebuffer -D CC_STACK_SIZE=4096 -D SLAVESTACKSIZE=512"
DS="-t Tests/Models/Training/DSCNN/dscnn_train             --cores 8 --l1 128000 --l2 1024000 --defaultMemLevel L2 -D CC_STACK_SIZE=4096 -D SLAVESTACKSIZE=512"
RN="-t Tests/Models/Training/ResNet8/resnet8_train         --cores 8 --l1 122000 --l2 1400000 --defaultMemLevel L2 --convChannelsFirst -D CC_STACK_SIZE=4096 -D SLAVESTACKSIZE=512"
MB="-t Tests/Models/Training/MobileNetV1/mobilenetv1_train --cores 8 --l1 116000 --l2 1024000 --defaultMemLevel L3 --doublebuffer --convChannelsFirst -D CC_STACK_SIZE=8192 -D SLAVESTACKSIZE=512"
CC="-t Tests/Models/Training/CCT/cct_train                 --cores 8 --l1 122000 --l2 1572864 --defaultMemLevel L3 --doublebuffer -D CC_STACK_SIZE=4096 -D SLAVESTACKSIZE=512"
```

Runs of the same fixture share a generated-code directory, so run them one at a time or copy the fixture directory under another name. The pytest entries below are the GAP9 CI jobs; `pytest test_platforms.py -k '<name>' -v` runs one of them.

| Paper | What is measured | Where in this repository |
|---|---|---|
| Table II | Parameters and MACs per training step | `python ../paper/train_macs.py Tests/Models/Training/<Model>/<model>_train` counts the Conv/MatMul/Gemm MACs of the exported training graph (forward, dX, dW) and the trainable parameters of the optimizer graph |
| Fig. 4(a), (b) | Per-step latency by phase and peak memory of the deployed configuration of each model | On-chip models: `test_gap9_tiled_training_l2_singlebuffer` (DS-CNN, ResNet-8). L3-backed models: `test_gap9_tiled_training_promote_l3_doublebuffer` (Autoencoder, MobileNetV1, CCT-2; `traffic-per-peak` promotion with the `fetch_bytes.json` next to each fixture and the `promote_*` budgets in `TRAINING_MODEL_OVERRIDES`). Latency: the same build with `-s board`, run on the kit; the harness prints the `BENCH` line and, with `--profileTiling`, the per-node split. Memory: `--plotMemAlloc`; the paper's peak is the sum of the `InitNetwork()` L2 and L3 allocations of the generated `TrainingNetwork.c` plus the static `L2_shared` section from the link log (L1 excluded), split into persistent state, activations and staging from `deeployStates/memory_alloc.html` |
| Fig. 4(c), (d) | Board power and energy per step | The Fig. 4 builds with `-s board --powerMeasurement --freqFC 370 --freqCL 370 --freqPE 370 -D VOLTAGE=800` and `-D GPIO_PHASE=3` (both dispatches), `1` (training only) or `2` (optimizer only). The GPIO 89 window is recorded with a PPK2 on the GAP9 module supply; the capture and analysis run on the host attached to the analyser and are not part of this repository. Energy per step is window power times window time divided by `N_TRAIN_STEPS` |
| Fig. 5(a) | Scheduling: peak memory, exporter order vs. memory-minimising schedule | `--identitySchedule` against the default, on the common ablation deployment (L3 + double buffering at `--l2 1024000`, no promotion; DS-CNN on L2), e.g. `python deeployTrainingRunner_tiled_gap9.py $CC --plotMemAlloc --skipsim --identitySchedule`. CI: `test_gap9_tiled_training_ablation[...-identity-schedule]`. ResNet-8 does not fit the on-chip deployment under the exporter order (`$RN --identitySchedule` fails to allocate) |
| Fig. 5(b) | Tiling: per-step latency, untiled vs. tiled | `-D DEEPLOY_L1_AS_L2=1` (one tile per operator, the buffers the tiler places in L1 are allocated in L2; `DeeployTest/CMakeLists.txt`) against the same build without the definition, e.g. `python deeployTrainingRunner_tiled_gap9.py $AE -D DEEPLOY_L1_AS_L2=1`. CI: `test_gap9_tiled_training_ablation[...-untiled]`. The untiled runs are GVSoC cycle counts; the tiled bars are the board latencies of Fig. 4 |
| Fig. 5(c) | Promotion: off-chip traffic, latency, power and energy with and without promotion | `test_gap9_tiled_training_l3_doublebuffer` (no promotion) against `test_gap9_tiled_training_promote_l3_doublebuffer`, on the board with the Fig. 4(c) flags. The compiler prints `off-chip traffic removed` for the promoted build; the offline traffic model is in `scripts/regret_promotion.py` and [`docs/regret_promotion_report.md`](docs/regret_promotion_report.md) |
| Fig. 5(d) | Allocation: peak memory, Tetris vs. MiniMalloc | `--memAllocStrategy TetrisRandom` against the default, same deployment as Fig. 5(a), e.g. `python deeployTrainingRunner_tiled_gap9.py $CC --plotMemAlloc --skipsim --memAllocStrategy TetrisRandom`. DS-CNN needs `--l2 4000000` for Tetris to find a packing. CI: `test_gap9_tiled_training_ablation[...-tetris]` |
| Fig. 6 | Memory occupancy over the schedule, ResNet-8 (on-chip) and CCT-2 (L3 + promotion) | `--plotMemAlloc` on the Fig. 4 deployments of the two models; the figure is drawn from `deeployStates/memory_alloc.html` |
| Fig. 7(a) | Gradient checkpointing: latency vs. peak memory over verified schedules | `--recomputeSchedule <json>` with the schedules in [`paper/recompute_schedules/`](paper/recompute_schedules/) on the deployed configuration of each model: ResNet-8 `$RN --recomputeSchedule ../paper/recompute_schedules/resnet8/rn8_m350.json`; MobileNetV1 and CCT-2 on their promoted double-buffered deployment, where the fetch bytes are harvested first because recompute clones are new tensors (`DEEPLOY_FETCH_HARVEST=fetch.json python deeployTrainingRunner_tiled_gap9.py $MB --skipsim --recomputeSchedule <json>`, then the same command without `--skipsim` and with `--promoteToL2 --promoteToL2Strategy traffic-per-peak --promoteToL2Headroom 500000 --promoteToL2FetchBytes fetch.json`; CCT-2 uses headroom 420000 and the `gen_args` of its `TRAINING_MODEL_OVERRIDES` entry). The harness prints `[Recompute] ... recompute clones`; a point without that line did not replay. CI replays one schedule per model in `test_gap9_tiled_training_l3_recompute`. Solving new schedules: `DeeployTest/tools/checkmate/` and `scripts/solve_recompute_schedule.py`; schedules are tied to the graph they were solved on ([`docs/gradient_checkpointing.md`](docs/gradient_checkpointing.md)) |
| Fig. 7(b) | Trainable depth of the CNNs: last N weighted layers trainable | Fixtures `DSCNN_LW`, `ResNet8_LW` and `MobileNetV1_LW` in `DeeployTest/Tests/Models/Training/` (origin in [`paper/fixture_export/`](paper/fixture_export/)). The figure runs each on its model's Fig. 4 deployment (`$DS`, `$RN`, `$MB` with the fixture path substituted). CI: DS-CNN in `test_gap9_tiled_training_l2_singlebuffer`; ResNet-8 and MobileNetV1 in `test_gap9_tiled_training_layerwise`, which uses the plain L3 single-buffer deployment rather than the figure's |
| Fig. 7(c) | Fine-tuning strategies for CCT-2: peak memory and board latency | FT-2 `CCT`, FT-1 `CCT_1`, LoRA-2 `CCT_LoRA_R1`, LoRA-1 `CCT_1_LoRA_R1`: the `$CC` deployment with `--promoteToL2 --promoteToL2Strategy traffic-per-peak --promoteToL2Headroom 420000 --promoteToL2AliasGroups --promoteToL2OptimizerTraffic --promoteToL2SkipOpsKeep=BatchNormInternal,BatchNormalizationGrad --promoteToL2FetchBytes <harvested json>`, built with `-s board` for the latencies. QLoRA-2 `CCT_QLORA_FT` and QLoRA-1 `CCT_1_QLORA_FT` run on-chip: `--l1 110000 --l2 1572864 --defaultMemLevel L2 -D CC_STACK_SIZE=4096 -D SLAVESTACKSIZE=2048`. CI covers every fixture: `CCT` in all L3 jobs, `CCT_1` and `CCT_LoRA_R1` in `test_gap9_tiled_training_l3_singlebuffer`, `CCT_1_LoRA_R1` in `test_gap9_tiled_training_l3_doublebuffer`, both QLoRA fixtures in `test_gap9_tiled_training_l2_singlebuffer` |
| Table III | 50-shot transfer accuracy of the CCT-2 fine-tuning strategies | [`paper/cct_accuracy/`](paper/cct_accuracy/): PyTorch training scripts, the per-run results (`results/runs.csv`, `results/sweeps.csv`) and `tables.py`, which regenerates the table from them. Needs a GPU to rerun |

Optimality of the promotion greedy. `traffic-per-peak` approximates a multi-dimensional knapsack: maximise the off-chip traffic removed subject to the live bytes at every schedule step staying within the budget (the sweep-line relaxation of the MiniMalloc fit). `--promoteToL2Strategy ilp` solves that relaxation exactly and prints the gap. On the Fig. 5(c) deployments the greedy reaches 100% of the relaxation optimum on the Autoencoder (3,638,016 B removed), 99.98% on MobileNetV1 (5,559,184 of 5,560,528 B) and 99.83% on CCT-2 (19,880,224 of 19,914,272 B, with the optimizer traffic of its `gen_args` counted). Reproduce with the Fig. 5(c) command and `--promoteToL2Strategy ilp`; the line `[PromoteTensorsToL2] ilp: ...` carries both numbers. Since the relaxation is an upper bound on any placement under this cost model, the gap bounds how far the deployed promotion is from optimal, so the ILP is kept as an oracle and the greedy stays the deployed strategy.

What is not in the repository: the GAP9 SDK and GVSoC (see [README_GAP9.md](README_GAP9.md)); the host-side flashing, UART capture and PPK2 scripts used for the board and power measurements (board runs produce the flash image and the `gapy` command through `-s board`, see `cmake/gap9/gap9_board.cmake`); and the plotting scripts of the figures. The GAP9 CI runs the GVSoC configurations above on every push; the board and power numbers need the evaluation kit.

---

## Test Artifacts

Each training test directory must contain:

```
Tests/Models/Training/<model_name>/<test_name>/
    network.onnx      # training graph: forward + backward + InPlaceAccumulatorV2
    inputs.npz        # arr_NNNN keys: data, labels, weights, grad-acc bufs,
                      #   lazy_reset_grad; mb1_arr_* for multi-mini-batch tests
    outputs.npz       # 'loss' key: reference loss values per mini-batch

<model_name>/<optimizer_name>/  (or symlink to shared optimizer)
    network.onnx      # optimizer graph (SGD step as Deeploy inference graph)
    inputs.npz        # weight + grad-acc init values
    outputs.npz       # updated weight reference (optional)
```

### Onnx4Deeploy, the training-graph frontend

The fixtures are produced by [Onnx4Deeploy](https://github.com/pulp-platform/Onnx4Deeploy), which implements Section IV of the paper: it builds the PyTorch model, applies the strategies that change the forward graph (LoRA adapters, frozen layers, the INT8 backbone of QLoRA), differentiates the graph with onnxruntime-training, and applies the training-aware rewrites of Fig. 2 (splitting fused gradient operators, inserting the gradient accumulator, emitting the optimizer graph). TrainDeeploy starts from its output; constant folding, lowering, scheduling, tiling, promotion and allocation happen here. Onnx4Deeploy pins `onnxruntime-training==1.19.2`, which ships only for x86_64 Linux.

```bash
cd /path/to/Onnx4Deeploy          # branch devel for the MLPerf Tiny models
python3 Onnx4Deeploy.py -model ResNet8 -mode train --n-batches 4
python3 Onnx4Deeploy.py -model CCT -mode train --training-strategy no_tokenizer --n-batches 4   # FT-2
python3 Onnx4Deeploy.py -model CCT -mode train --use-lora --lora-r 4 --n-batches 4             # LoRA-2
```

The CCT strategies of the paper (one-block variants, FFN adapters, QLoRA with the integer tokenizer) were exported from Onnx4Deeploy's branch `feat/cct-advanced-strategies` (PR #25) with the scripts in [`paper/fixture_export/`](paper/fixture_export/), which also documents the QLoRA post-processing and the origin of the layer-wise fixtures.

---

## Adding a New Model

1. **Export training artifacts** via Onnx4Deeploy (or by hand):
   - `network.onnx` — training graph with `lazy_reset_grad` as a graph input
   - `inputs.npz` — `arr_NNNN` keys (use `repack_singlestep.py` if you have named keys)
   - `outputs.npz` — `loss` key with ORT reference losses

2. **Create the test directory** under `DeeployTest/Tests/Models/Training/<Model>/`.

3. **Register in `test_siracusa_tiled_config.py`**:
   ```python
   # weights + activations fit in L2:
   L2_SINGLEBUFFER_TRAINING_MODELS["Models/Training/MyModel/mymodel_train"] = [64000]

   # weights or activations spill to L3:
   L3_SINGLEBUFFER_TRAINING_MODELS["Models/Training/MyModel/mymodel_train"] = [128000]
   ```
   Add a `TRAINING_MODEL_OVERRIDES` entry only if you need a non-default tolerance or `num_data_inputs`.

4. **Run locally** before opening a PR:
   ```bash
   pre-commit run --all-files   # lint check
   pytest test_platforms.py -k 'mymodel' -v -s
   ```

---

## Architecture Notes

### Two-network compilation

The training graph and optimizer graph are compiled as two independent Deeploy deployments. The harness connects them at runtime by copying pointers into and out of `DeeployOptNetwork_inputs[]`.

### Tiling

Both L2 and L3 training tests use the standard Deeploy tiling pipeline (`TilerDeployerWrapper`). The tiler must detect whether a node's L1 closure is the outermost loop (L2-only path) or will be wrapped by an outer L3 loop. This is determined via `nodeMemoryConstraint.tensorMemoryConstraints`: any `"L3"` entry means an outer `PULPL3Tiling` loop will be emitted.

### Gradient accumulation

`InPlaceAccumulatorV2` accumulates gradients in-place across mini-batches. The harness passes `lazy_reset_grad = 1` on the first mini-batch of each optimizer step (zeroes the accumulator before writing) and `0` on subsequent mini-batches (adds to existing values).

### FP32 precision on the PULP cluster

The 8-core PULP cluster sums partial results in non-deterministic order, introducing ~5 × 10⁻⁴ absolute rounding noise per step. This is normal and not a kernel bug. Over multiple SGD steps the rounding accumulates; the `tolerance` field in `TRAINING_MODEL_OVERRIDES` gates the acceptable per-loss-value drift.

---

## Key Files

| Path | Role |
|---|---|
| `DeeployTest/deeployTrainingRunner_tiled_siracusa.py` | Top-level CLI entry point for tiled Siracusa training |
| `DeeployTest/testMVPTraining.py` | Core code-generation logic for training graphs |
| `DeeployTest/testMVPOptimizer.py` | Code-generation logic for the optimizer graph |
| `DeeployTest/testUtils/trainingUtils.py` | Shared helpers: inputs.npz readers, argparse extensions, CMake flag injection |
| `DeeployTest/testUtils/codeGenerateTraining.py` | Low-level codegen: `testInitWeights`, `testLossRef`, `testoutputs.h` |
| `DeeployTest/Platforms/Siracusa/src/deeploytraintest.c` | C harness: training loop, optimizer step, loss verification |
| `DeeployTest/test_siracusa_tiled_config.py` | CI configuration: model registry, L1 sizes, per-model overrides |
| `DeeployTest/Tests/Models/Training/` | Test artifacts for all supported models |

---

## License

Apache 2.0 — see `LICENSES/` and individual file headers.
