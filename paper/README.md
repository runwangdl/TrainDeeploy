# Material behind the paper

Everything needed to reproduce the experiments is a test, a runner flag or a fixture of
the main tree; [README_TRAINING.md, Reproducing the Paper](../README_TRAINING.md#reproducing-the-paper)
maps each figure and table to it. This directory holds the pieces that are not tests:

| Path | Used for |
|---|---|
| `recompute_schedules/<model>/*.json` | Gradient-checkpointing schedules behind the Pareto points of Fig. 7(a), replayed with `--recomputeSchedule`. File names carry the activation budget (`m<KB>`) or the recomputed unit; each is tied to the graph it was solved on |
| `cct_accuracy/` | The 50-shot transfer study of Table III (PyTorch), with the per-run results and the script that regenerates the table |
| `train_macs.py` | MACs per training step and trainable parameters of an exported training graph (Table II) |
