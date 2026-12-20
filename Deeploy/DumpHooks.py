# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Measurement-only hooks, all switched on by environment variables and inert otherwise.

DEEPLOY_STAGE_TIMING=<csv>     append "stage,seconds,pid" per timed mid-end stage
                               (incl. tiling_solve and one minimalloc_<level> row per call)
DEEPLOY_PROMOTE_DUMP=<base>    PromoteTensorsToL2 writes <base>.callN.json, the
                               deployer writes <base>.schedule.json
DEEPLOY_MEMORYMAP_DUMP=<json>  the tiler writes the final memory map (all levels)
DEEPLOY_HARVEST_PER_NODE=1     the fetch harvest also records per-node traffic
DEEPLOY_TILING_DUMP=<json>     the tiler writes every node's resolved tiles per level

Nothing here changes a decision of the compiler; the hooks only observe.
"""
import contextlib
import json
import os
import time


@contextlib.contextmanager
def stageTimer(stage: str):
    path = os.environ.get("DEEPLOY_STAGE_TIMING")
    if not path:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        recordStage(stage, time.perf_counter() - t0)


def recordStage(stage: str, seconds: float) -> None:
    """Append one timing row; inert unless DEEPLOY_STAGE_TIMING is set."""
    path = os.environ.get("DEEPLOY_STAGE_TIMING")
    if not path:
        return
    with open(path, "a") as fh:
        fh.write(f"{_tag()},{stage},{seconds:.6f},{os.getpid()}\n")


def _tag() -> str:
    """The generating script's name: the training and optimizer networks are generated
    by separate processes that would otherwise overwrite each other's dumps."""
    import sys
    return os.path.splitext(os.path.basename(sys.argv[0] or "python"))[0]


def dumpJson(envVar: str, suffix: str, payload) -> None:
    base = os.environ.get(envVar)
    if not base:
        return
    root, ext = os.path.splitext(base)
    path = (f"{root}.{_tag()}{suffix}" if suffix else f"{root}.{_tag()}{ext}")
    with open(path, "w") as fh:
        json.dump(payload, fh, default = _default)


def nextCallSuffix(envVar: str, prefix: str = ".call") -> str:
    base = os.environ.get(envVar)
    if not base:
        return ""
    root, _ = os.path.splitext(base)
    n = 0
    while os.path.exists(f"{root}.{_tag()}{prefix}{n}.json"):
        n += 1
    return f"{prefix}{n}.json"


def _default(obj):
    try:
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)
