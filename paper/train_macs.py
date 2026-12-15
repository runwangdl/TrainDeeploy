#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""cct_flops.py <train_dir> [...] — FLOPs of one training step from the exported ONNX graph.

Counts the multiply-accumulate operators of the *deployed* training graph (network.onnx, which
holds forward, backward and gradient accumulation): Conv, MatMul and Gemm. 1 MAC = 2 FLOPs.
Nodes are split into

  forward   the inference path
  dX        backward nodes that propagate the gradient (needed by every trainable layer below)
  dW        backward nodes that produce a weight gradient

so that the cost of "which layers are trainable" is visible. Elementwise work (LayerNorm,
Softmax, GELU, requantisation, the optimizer's SGD update) is not a MAC and is reported
separately as element counts, not FLOPs.
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

MAC_OPS = ("Conv", "MatMul", "Gemm", "ConvGrad")


def shapes(model):
    try:  # the exported graph already carries shapes; inference only fills gaps and can fail
        m = shape_inference.infer_shapes(model, strict_mode = False)
    except Exception:
        m = model
    out = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        d = [x.dim_value for x in vi.type.tensor_type.shape.dim]
        if all(isinstance(v, int) and v > 0 for v in d):
            out[vi.name] = d
    for init in m.graph.initializer:
        out[init.name] = list(init.dims)
    for n in m.graph.node:  # Constant nodes carry their value as an attribute
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    out[n.output[0]] = list(numpy_helper.to_array(a.t).shape)
    return out


def node_macs(n, sh):
    """MACs of one node, or None when its shapes are unknown. ConvGrad(dY, X, W) is the fused
    backward of a conv: it emits dX (a conv of dY with W) and dW (a conv of X with dY), each of
    which costs the same MACs as the forward conv, so it is counted as two convolutions."""
    ins = [sh.get(i) for i in n.input if i]
    out = sh.get(n.output[0]) if n.output else None
    if out is None or any(s is None for s in ins[:2]):
        return None
    if n.op_type == "Conv":
        w = ins[1]  # [Cout, Cin/group, kH, kW]
        return int(np.prod(out)) * int(np.prod(w[1:]))
    if n.op_type == "ConvGrad":
        dy, w = ins[0], ins[2]
        return int(np.prod(dy)) * int(np.prod(w[1:]))  # per emitted gradient; split by caller
    if n.op_type in ("MatMul", "Gemm"):
        a, b = ins[0], ins[1]
        k = a[-1] if n.op_type == "MatMul" else (a[-2] if _attr(n, "transA") else a[-1])
        if n.op_type == "Gemm" and _attr(n, "transB"):
            k = b[-1]
        return int(np.prod(out)) * int(k)
    return None


def _attr(n, name):
    for a in n.attribute:
        if a.name == name:
            return a.i
    return 0


def kind(n):
    s = n.name + " " + " ".join(n.output)
    if "Grad" not in s and "backward" not in s:
        return "forward"
    return "dW" if any(o.endswith("_grad") or "_grad." in o for o in n.output) else "dX"


def count(train_dir):
    model = onnx.load(os.path.join(train_dir, "network.onnx"))
    sh = shapes(model)
    macs = {"forward": 0, "dX": 0, "dW": 0}
    unknown = []
    for n in model.graph.node:
        if n.op_type not in MAC_OPS:
            continue
        m = node_macs(n, sh)
        if m is None:
            unknown.append((n.op_type, n.name[-40:]))
            continue
        if n.op_type == "ConvGrad":  # one node, both gradients (dX only when it is consumed)
            macs["dW"] += m
            if n.output[0]:
                macs["dX"] += m
        else:
            macs[kind(n)] += m
    # trainable state: the optimizer graph's weight inputs
    opt = os.path.join(os.path.dirname(train_dir.rstrip("/")),
                       os.path.basename(train_dir.rstrip("/")).replace("_train", "_optimizer"), "network.onnx")
    params = 0
    if os.path.isfile(opt):
        g = onnx.load(opt).graph
        params = sum(
            int(np.prod([d.dim_value
                         for d in i.type.tensor_type.shape.dim]))
            for i in g.input
            if not i.name.endswith("_grad.accumulation.buffer"))
    return dict(dir = os.path.basename(train_dir.rstrip("/")),
                forward = macs["forward"],
                dX = macs["dX"],
                dW = macs["dW"],
                total = sum(macs.values()),
                trainable_params = params,
                unknown = unknown)


if __name__ == "__main__":
    rows = [count(d) for d in sys.argv[1:] if not d.startswith("--")]
    if "--json" in sys.argv:
        print(json.dumps(rows, indent = 1))
    else:
        print(
            f"{'variant':16s}{'fwd MFLOP':>11s}{'dX MFLOP':>10s}{'dW MFLOP':>10s}{'step MFLOP':>12s}{'train par':>11s}")
        for r in rows:
            f = lambda k: r[k] * 2 / 1e6
            print(f"{r['dir'][:16]:16s}{f('forward'):11.2f}{f('dX'):10.2f}{f('dW'):10.2f}{f('total'):12.2f}"
                  f"{r['trainable_params']:11,d}" + ("  ?" + str(len(r["unknown"])) if r["unknown"] else ""))
