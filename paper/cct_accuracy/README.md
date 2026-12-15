# CCT-2 QLoRA accuracy study

The accuracy numbers behind the fine-tuning ablation table: 50-shot transfer of a
CIFAR-10-pretrained **CCT-2/3x2** to **MNIST** and **EuroSAT**, for eight strategies
including QLoRA. 

## Results

Backbone pretrained here: **CIFAR-10 test top-1 89.77%** (the CCT paper and the DATE'26
submission both report 89.75% for this variant). 50-shot, 30 seeds, full test split.

| Strategy | trainable | MNIST (A) | EuroSAT (A) | MNIST (B) | EuroSAT (B) |
|---|---:|---:|---:|---:|---:|
| Full FT | 283,979 | **95.56 ± 0.46** | **81.87 ± 0.87** | 92.49 ± 1.12 | 69.79 ± 1.42 |
| LP | 1,290 | 88.19 ± 0.64 | 77.75 ± 0.53 | 86.64 ± 0.56 | 77.77 ± 0.53 |
| FT-1 | 101,003 | 93.19 ± 0.72 | 79.11 ± 0.68 | 92.88 ± 0.42 | 79.52 ± 0.85 |
| LoRA-1 | 7,434 | 92.52 ± 0.66 | 77.37 ± 0.82 | 91.87 ± 0.65 | 77.53 ± 1.00 |
| QLoRA-1 | 7,434 | 92.45 ± 0.64 | 77.42 ± 0.74 | 91.99 ± 0.65 | 77.45 ± 0.86 |
| FT-2 | 208,523 | 95.23 ± 0.46 | 81.66 ± 0.55 | **95.47 ± 0.46** | **81.35 ± 0.69** |
| LoRA-2 | 13,578 | 94.64 ± 0.49 | 79.59 ± 1.03 | 93.91 ± 0.57 | 81.12 ± 0.73 |
| QLoRA-2 | 13,578 | 94.61 ± 0.60 | 80.06 ± 0.87 | 93.95 ± 0.62 | 80.99 ± 1.10 |

A = AdamW, learning rate tuned per strategy on a validation split (50 epochs, batch 32).
B = the DATE'26 protocol (SGD, one shared lr 0.01 cosine to 5e-4, batch 8, 100 epochs, mean
of the last five epochs, LoRA alpha 8).

Three things this settles:

- **Quantising the frozen backbone is free.** QLoRA - LoRA is within ±0.5 points in both
  protocols, well inside the seed spread.
- **LoRA does not beat full fine-tuning here**, under any fair search: not by seed (FT-2
  wins 26/30 and 30/30 paired seeds), not by shot count (1..50 with the learning rate
  re-tuned per cell — FT's lead *grows* as shots shrink), not by tuning learning rate and
  epoch budget jointly. What flips the ranking is one shared learning rate: at 1e-2, which
  suits adapters, FT-2 collapses to 77.1 on MNIST.
- **`lora_alpha=16` (the repository default) is wrong for training.** It scales the
  attention adapters 4x; under the DATE'26 protocol MNIST LoRA-2 diverges (59.93 ± 25.22).
  At alpha 8 both EuroSAT LoRA rows reproduce the published table. Rank stays 4.

## Files

| file | what |
|---|---|
| `common.py` | model construction, int8 fake-quantisation, per-strategy freezing, checkpoint loading |
| `data.py` | CIFAR-10 / MNIST / EuroSAT, few-shot sampling, the validation carve-out |
| `pretrain_cifar10.py` | CCT-2 backbone pretraining |
| `fewshot.py` | one transfer run per (dataset, strategy, seed); every knob is a flag |
| `sweep_lr.sh`, `pick_lr.py`, `run_final.sh` | the AdamW pipeline: validation sweep, selection, 30 seeds |
| `shots_study.py` | shot-count sweep, learning rate re-selected per cell |
| `tune_study.py` | (learning rate x epoch budget) selected jointly per cell |
| `cost_table.py` | FLOP/step, trainable parameters and stored parameter memory, measured |
| `consolidate.py` | folds the per-experiment JSON dumps into the two CSVs below |
| `tables.py` | regenerates every reported table (and the LaTeX) from those CSVs |
| `cct_src/` | copy of Onnx4Deeploy's CCT at `c0bb97a`, reformatted to this repository's style |

`results/runs.csv` — 1,935 test-split runs, one row per (experiment, dataset, strategy,
seed) with the hyper-parameters that produced it. `results/sweeps.csv` — 815 validation
hyper-parameter points as (mean, std, n). `results/*_best*.json` — the selected values.

## Running it

The study needs a GPU (one GTX 1080 Ti ran the full protocol; Pascal GPUs need a
`torch` build with sm_61 kernels, e.g. `torch==2.5.1+cu121`).

```bash
python3 -m venv qlora_env && source qlora_env/bin/activate
pip install torch torchvision scikit-learn pandas

python pretrain_cifar10.py --epochs 300 --out ckpt/cct2_cifar10.pth   # ~1.8 h on one GPU
bash sweep_lr.sh && bash run_final.sh                                 # protocol A
python fewshot.py --strategies lp ft1 ft2 lora1 lora2 qlora1 qlora2 \
    --seeds 30 --epochs 100 --batch 8 --optimizer sgd --momentum 0.9 \
    --lr 0.01 --lr-full 0.01 --lr-min 5e-4 --wd 0 --avg-last 5 --lora-alpha 8 \
    --out results/date30.json                                         # protocol B
python consolidate.py && python tables.py
```

CIFAR-10 and MNIST are downloaded by `torchvision` into `data/`; set `CIFAR10_DIR` to
reuse an existing CIFAR-10 copy. EuroSAT comes from the HuggingFace mirror
`torchgeo/eurosat` (`data.py`).

`results/runs.csv` and `results/sweeps.csv` are the runs behind the table in the paper;
`python tables.py` regenerates the table from them without a GPU.
