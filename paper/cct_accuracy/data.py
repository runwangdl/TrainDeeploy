# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Datasets for the CCT-2 QLoRA accuracy study.

  CIFAR-10   backbone pretraining (32x32 RGB).  On the IIS machines it is already on
             local disk: $CIFAR10_DIR (default data/CIFAR-10).
  MNIST      transfer task 1. Greyscale 28x28 -> 3 x 32 x 32 (replicated channels).
  EuroSAT    transfer task 2. RGB 64x64 -> 32x32, 10 classes, 27,000 images. dfki.de (the
             torchvision URL) is unreachable from IIS, so it is pulled from the HuggingFace
             mirror torchgeo/eurosat (the same EuroSAT.zip) with the official
             eurosat-{train,val,test}.txt splits.

Every transfer task is normalised with its own channel statistics and uses the same
few-shot protocol: `shots` images per class drawn from the training split with a per-seed
RNG, evaluated on the full test split.
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

CIFAR_LOCAL = os.environ.get("CIFAR10_DIR", "data/CIFAR-10")
EUROSAT_URL = "https://huggingface.co/datasets/torchgeo/eurosat/resolve/main/EuroSAT.zip"
EUROSAT_SPLITS = {
    s: f"https://huggingface.co/datasets/torchgeo/eurosat/resolve/main/eurosat-{s}.txt"
    for s in ("train", "val", "test")
}

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
MNIST_MEAN, MNIST_STD = (0.1307,) * 3, (0.3081,) * 3
EUROSAT_MEAN, EUROSAT_STD = (0.3444, 0.3803, 0.4078), (0.2037, 0.1366, 0.1148)


# --------------------------------------------------------------------------- CIFAR-10
def cifar10(root: str, train: bool, augment: bool):
    tf = [
        transforms.RandomCrop(32, padding = 4),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops = 2, magnitude = 9)
    ] if augment else []
    tf += [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    src = CIFAR_LOCAL if Path(CIFAR_LOCAL, "cifar-10-batches-py").is_dir() else root
    return datasets.CIFAR10(src, train = train, transform = transforms.Compose(tf), download = src == root)


# --------------------------------------------------------------------------- EuroSAT
class EuroSAT(Dataset):
    """EuroSAT RGB from the torchgeo HuggingFace mirror, official splits."""

    def __init__(self, root: str, split: str, transform = None):
        self.root, self.transform = Path(root) / "eurosat", transform
        self._fetch()
        names = (self.root / f"eurosat-{split}.txt").read_text().split()
        classes = sorted({n.split("_")[0] for n in (self.root / "eurosat-train.txt").read_text().split()})
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples = [(self.root / "2750" / n.split("_")[0] / n, self.class_to_idx[n.split("_")[0]]) for n in names]
        self.targets = [t for _, t in self.samples]

    def _fetch(self):
        self.root.mkdir(parents = True, exist_ok = True)
        for split, url in EUROSAT_SPLITS.items():
            f = self.root / f"eurosat-{split}.txt"
            if not f.exists():
                _download(url, f)
        if not (self.root / "2750").is_dir():
            zp = self.root / "EuroSAT.zip"
            if not zp.exists():
                _download(EUROSAT_URL, zp)
            with zipfile.ZipFile(zp) as z:
                z.extractall(self.root)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, target = self.samples[i]
        img = Image.open(path).convert("RGB")
        return (self.transform(img) if self.transform else img), target


def _download(url: str, dst: Path):
    import ssl
    import urllib.request
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE  # IIS: some mirrors have stale certs
    print(f"[data] downloading {url} -> {dst}", flush = True)
    with urllib.request.urlopen(url, context = ctx, timeout = 300) as r, open(dst, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


# --------------------------------------------------------------------------- transfer tasks
MNIST_VAL_SIZE = 5000  # carved out of the MNIST training split; EuroSAT has an official val split


def transfer_task(name: str, root: str, split: str, norm: str = "task"):
    """(dataset, n_classes) at 3 x 32 x 32, no augmentation (50 shots, deterministic eval).

    split = "train" | "val" | "test". Hyper-parameters are chosen on "val" and only the final
    runs touch "test". For MNIST, "val" is a fixed 5,000-image subset of the training split
    (seed 12345) which `few_shot_indices` never draws from; EuroSAT uses its official
    eurosat-val.txt.
    """
    if isinstance(split, bool):  # tolerate the old train=True API
        split = "train" if split else "test"
    mean, std = {"mnist": (MNIST_MEAN, MNIST_STD), "eurosat": (EUROSAT_MEAN, EUROSAT_STD)}[name]
    if norm == "cifar":
        # the conv tokenizer is frozen, so feeding it a distribution it never saw during
        # pretraining costs accuracy that only a full fine-tune can recover
        mean, std = CIFAR_MEAN, CIFAR_STD
    if name == "mnist":
        tf = transforms.Compose(
            [transforms.Resize(32),
             transforms.Grayscale(3),
             transforms.ToTensor(),
             transforms.Normalize(mean, std)])
        ds = datasets.MNIST(root, train = split != "test", transform = tf, download = True)
        if split == "val":
            ds = torch.utils.data.Subset(ds, _mnist_val_idx(len(ds)))
        return ds, 10
    if name == "eurosat":
        tf = transforms.Compose([transforms.Resize(32), transforms.ToTensor(), transforms.Normalize(mean, std)])
        return EuroSAT(root, split, transform = tf), 10
    raise ValueError(name)


def _mnist_val_idx(n: int) -> np.ndarray:
    return np.random.default_rng(12345).choice(n, size = MNIST_VAL_SIZE, replace = False)


def few_shot_indices(dataset, shots: int, seed: int, dataset_name: str = "") -> list[int]:
    """`shots` indices per class, drawn without replacement with a per-seed RNG.

    The validation images are never drawn: for MNIST they are excluded explicitly, for
    EuroSAT they are not in the training split to begin with.
    """
    targets = getattr(dataset, "targets", None)
    y = np.asarray(targets if targets is not None else [t for _, t in dataset])
    banned = set(_mnist_val_idx(len(y)).tolist()) if dataset_name == "mnist" else set()
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        pool = np.array([i for i in np.flatnonzero(y == c) if i not in banned])
        idx += list(rng.choice(pool, size = min(shots, len(pool)), replace = False))
    rng.shuffle(idx)
    return [int(i) for i in idx]
