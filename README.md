<div align="center">

  <img src="docs/_static/DeeployLogoGreen.svg" alt="Logo" width="300">

# TrainDeeploy: On-Device Training Compiler for Heterogeneous Ultra-Low-Power SoCs

**[Overview (this page)](README.md) · [On-Device Training](README_TRAINING.md) · [Reproducing the Paper](README_TRAINING.md#reproducing-the-paper) · [GAP9 Setup](README_GAP9.md)**

</div>

[![CI • GAP9](https://github.com/runwangdl/TrainDeeploy/actions/workflows/ci-platform-gap9.yml/badge.svg?branch=devel)](https://github.com/runwangdl/TrainDeeploy/actions/workflows/ci-platform-gap9.yml)
[![CI • Siracusa](https://github.com/runwangdl/TrainDeeploy/actions/workflows/ci-platform-siracusa.yml/badge.svg?branch=devel)](https://github.com/runwangdl/TrainDeeploy/actions/workflows/ci-platform-siracusa.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
![](https://img.shields.io/badge/Provided_by_PULP_Platform-24AF4B)

TrainDeeploy compiles an ONNX training graph (forward pass, backward pass, gradient accumulation and optimizer step) into tiled, memory-planned C code for multi-core RISC-V microcontrollers with a multi-level memory hierarchy. It extends the [Deeploy](https://github.com/pulp-platform/Deeploy) inference compiler and keeps all of Deeploy's inference functionality. The evaluation target is GAP9 (8 RISC-V cores, 128 KB L1, 1.5 MB L2, 8 MB off-chip RAM); Siracusa is supported in GVSoC with a public toolchain.

TrainDeeploy is developed as part of the PULP project, a joint effort between ETH Zurich and the University of Bologna.

## The Paper and Where Its Experiments Are

This repository accompanies *TrainDeeploy: A Compiler Framework for Hardware-Accelerated On-Device Training on Heterogeneous Ultra-Low-Power SoCs* (submitted to IEEE Transactions on Computers). Every number in the paper comes from a test, a runner flag, a fixture or a script in this tree; the full per-figure table with the exact commands is in [README_TRAINING.md, Reproducing the Paper](README_TRAINING.md#reproducing-the-paper). In short:

| Paper | Where |
|---|---|
| Fig. 4: end-to-end training of DS-CNN, ResNet-8, Autoencoder, MobileNetV1 and CCT-2 (latency, memory, power, energy) | The GAP9 CI jobs `gap9-training-tiled-l2-singlebuffer` and `gap9-training-tiled-promote-doublebuffer` are the deployed configurations; the same builds run on the board with `-s board` |
| Fig. 5: ablation of scheduling, tiling, promotion and allocation | `--identitySchedule`, `-D DEEPLOY_L1_AS_L2=1`, the promote vs. no-promote jobs, `--memAllocStrategy TetrisRandom`; CI job `gap9-training-ablation` |
| Fig. 6: memory occupancy over the schedule | `--plotMemAlloc` |
| Fig. 7(a): gradient checkpointing | `--recomputeSchedule` with the schedules in [`paper/recompute_schedules/`](paper/recompute_schedules/); solver in `DeeployTest/tools/checkmate/` |
| Fig. 7(b): trainable depth of the CNNs | Fixtures `DSCNN_LW`, `ResNet8_LW`, `MobileNetV1_LW`; CI jobs `gap9-training-experiments` and `gap9-training-tiled-l2-singlebuffer` |
| Fig. 7(c): fine-tuning strategies for CCT-2 (FT, LoRA, QLoRA on one or two blocks) | Fixtures `CCT`, `CCT_1`, `CCT_LoRA_R1`, `CCT_1_LoRA_R1`, `CCT_QLORA_FT`, `CCT_1_QLORA_FT`, all in CI |
| Table III: 50-shot transfer accuracy of those strategies | [`paper/cct_accuracy/`](paper/cct_accuracy/) |
| Section IV, Fig. 2: training-graph construction (ORT autodiff, ConvGrad split, LoRA injection, gradient accumulation, INT8 backbone export) | [Onnx4Deeploy](https://github.com/pulp-platform/Onnx4Deeploy), a separate repository; its output is committed here as the fixtures under `DeeployTest/Tests/Models/Training/`, with the export commands in [`paper/fixture_export/`](paper/fixture_export/) |

All training fixtures (ONNX training graph, optimizer graph, inputs and reference losses) are under `DeeployTest/Tests/Models/Training/`. The per-model budgets the paper used are in `DeeployTest/test_gap9_tiled_config.py`, with the measured cycle counts in the comments next to them. What is not in the repository: the GAP9 SDK (see [README_GAP9.md](README_GAP9.md)), the host-side flashing and power-analyser scripts, and the plotting scripts.

## What TrainDeeploy Adds to Deeploy

| Component | Where to look |
|---|---|
| Training and optimizer network code generation | `DeeployTest/testMVPTraining.py`, `DeeployTest/testMVPOptimizer.py`, `DeeployTest/testUtils/codeGenerateTraining.py` |
| Memory-minimising scheduling of the training graph | `DeeployTest/testMVPTraining.py` |
| Tiling of backward operators (ConvGrad, MaxPoolGrad, gradient accumulator, SGD, ...) | `Deeploy/Targets/PULPOpen/TileConstraints/`, `Deeploy/Targets/GAP9/` |
| Tensor promotion from L3 to L2 | `Deeploy/MemoryLevelExtension/OptimizationPasses/MemoryLevelAnnotationPasses.py`, `scripts/regret_promotion.py`, [`docs/regret_promotion_report.md`](docs/regret_promotion_report.md) |
| Static memory allocation (MiniMalloc and Tetris) | `Deeploy/TilingExtension/MemoryScheduler.py`, `Deeploy/TilingExtension/TilerExtension.py` |
| Gradient checkpointing (schedule solver and replay) | `DeeployTest/tools/checkmate/`, `scripts/solve_recompute_schedule.py`, [`docs/gradient_checkpointing.md`](docs/gradient_checkpointing.md) |
| Backward and optimizer kernels | `TargetLibraries/PULPOpen/src/`, `TargetLibraries/GAP9/inc/kernel/`, `TargetLibraries/PULPOpen/third_party/pulp-trainlib` |
| Training harness for GVSoC and the GAP9 board, with power-measurement hooks | `DeeployTest/Platforms/GAP9/src/deeploytraintest.c`, `cmake/gap9/` |
| Training test fixtures (ONNX graphs and reference losses) | `DeeployTest/Tests/Models/Training/` |
| Test and CI configuration | `DeeployTest/test_gap9_tiled_config.py`, `DeeployTest/test_siracusa_tiled_config.py`, `DeeployTest/test_platforms.py`, `.github/workflows/ci-platform-gap9.yml` |

The training graphs and reference values are exported with [Onnx4Deeploy](https://github.com/pulp-platform/Onnx4Deeploy), the frontend of Section IV of the paper (automatic differentiation with onnxruntime-training and the training-aware graph rewrites); TrainDeeploy consumes its ONNX output. See [Test Artifacts](README_TRAINING.md#test-artifacts).

## Getting Started

Download the repository and its submodules:
```
git clone https://github.com/runwangdl/TrainDeeploy.git && cd TrainDeeploy
git submodule update --init --recursive
```

Running the generated code requires the toolchains and simulators of the target platform. The Deeploy Docker image ships them for all platforms except GAP9:
```
docker pull ghcr.io/pulp-platform/deeploy:devel
docker run -it --name traindeeploy -v $(pwd):/app/Deeploy ghcr.io/pulp-platform/deeploy:devel
```
Inside the container, install the package in editable mode:
```
cd Deeploy
pip install -e .
```

To check the installation, compile and simulate four training steps of ResNet-8 on Siracusa (GVSoC):
```
cd DeeployTest
python deeployTrainingRunner_tiled_siracusa.py \
    -t Tests/Models/Training/ResNet8/resnet8_train \
    --cores 8 --l1 128000 --l2 2000000 --defaultMemLevel L3
```
The runner generates C code under `DeeployTest/TEST_SIRACUSA/`, builds it, runs it in GVSoC, and compares the per-step loss with the reference stored next to the ONNX graph. The GAP9 flow is the same with `deeployTrainingRunner_tiled_gap9.py` inside the GAP9 container; see [Training on GAP9](README_TRAINING.md#training-on-gap9).

## Supported Training Targets

| Platform | Simulator / Hardware | Toolchain availability |
|---|---|---|
| **GAP9** | GVSoC and the GAP9 evaluation kit | The GAP9 SDK is not publicly distributed; see [README_GAP9.md](README_GAP9.md) |
| **Siracusa** | [GVSoC](https://github.com/gvsoc/gvsoc) | Public, included in the Deeploy Docker image |

Inference is supported on every platform of upstream Deeploy (Generic, Cortex-M, MemPool, Siracusa, Snitch, SoftHier, Chimera, GAP9). See the [Deeploy documentation](https://pulp-platform.github.io/Deeploy/) for the inference flow and tutorials.

## Publications

If you use TrainDeeploy in your work or research, please cite:

```
@inproceedings{wang2026traindeeploy,
  title = {{TrainDeeploy}: Hardware-Accelerated Parameter-Efficient Fine-Tuning of Small Transformer Models at the Extreme Edge},
  author = {Wang, Run and Jung, Victor J. B. and Wiese, Philip and Conti, Francesco and Burrello, Alessio and Benini, Luca},
  booktitle = {Proc. Design, Automation and Test in Europe Conference (DATE)},
  year = {2026},
  doi = {10.23919/DATE69613.2026.11539322},
}
```

TrainDeeploy builds on Deeploy:

```
@article{schererDeeployEnablingEnergyEfficient2024,
  title = {Deeploy: {{Enabling Energy-Efficient Deployment}} of {{Small Language Models}} on {{Heterogeneous Microcontrollers}}},
  shorttitle = {Deeploy},
  author = {Scherer, Moritz and Macan, Luka and Jung, Victor J. B. and Wiese, Philip and Bompani, Luca and Burrello, Alessio and Conti, Francesco and Benini, Luca},
  year = {2024},
  month = nov,
  journal = {IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems},
  volume = {43},
  number = {11},
  pages = {4009--4020},
  issn = {1937-4151},
  doi = {10.1109/TCAD.2024.3443718},
}
```

## License
All licenses used in this repository are listed under the `LICENSES` folder. Unless specified otherwise in the respective file headers, all code checked into this repository is made available under a permissive license.
- Most software sources and tool scripts are licensed under the [Apache 2.0 license](https://opensource.org/licenses/Apache-2.0).
- Some files in the `scripts` directory are licensed under the [MIT license](https://opensource.org/license/mit).
- Markdown, JSON, text files, pictures, and files in the `DeeployTest/Tests` directory are licensed under the [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0) license (CC BY 4.0).

To extract license information for all files, you can use the [reuse tool](https://reuse.software/) and by running `reuse spdx` in the root directory of this repository.