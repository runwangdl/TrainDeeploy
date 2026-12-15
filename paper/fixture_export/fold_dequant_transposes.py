#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""fold_dequant_transposes.py <network.onnx> — in place.

Like tools/qlora/fold_transpose_qlora.py, but also when the dequantised weight feeds
SEVERAL Transposes with the same perm (the exporter emits one per consumer: the
forward MatMul and the backward Gemm each get their own). The int8 constant is
transposed offline once, the Dequant takes over the Transposes' role, and every
consumer of every Transpose reads the Dequant output. FoldDequantIntoMatMulPass
can then fold the Dequant into those matmuls, which it cannot do while a Transpose
sits in between.
"""
import sys

import numpy as np
import onnx
import onnx_graphsurgeon as gs

path = sys.argv[1]
g = gs.import_onnx(onnx.load(path))
const_node = {n.outputs[0].name: n for n in g.nodes if n.op == "Constant" and n.outputs}
folded = 0
for dq in [n for n in g.nodes if n.op == "Dequant"]:
    out = dq.outputs[0]
    tps = list(out.outputs)
    if not tps or any(t.op != "Transpose" for t in tps):
        continue
    perms = {tuple(int(p) for p in t.attrs.get("perm", [])) for t in tps}
    src = dq.inputs[0]
    cn = const_node.get(src.name)
    if len(perms) != 1 or cn is None:
        continue
    perm = list(perms.pop())
    arr = np.asarray(cn.attrs["value"].values)
    if not perm:
        perm = list(reversed(range(arr.ndim)))
    arr_t = np.ascontiguousarray(np.transpose(arr, perm))
    cn.attrs["value"] = gs.Constant(name = f"{cn.name}_T", values = arr_t)
    src.shape = list(arr_t.shape)
    new_out = gs.Variable(name = f"{out.name}_T", dtype = np.float32, shape = list(arr_t.shape))
    dq.outputs = [new_out]
    for t in tps:
        for c in list(t.outputs[0].outputs):
            c.inputs = [new_out if i is t.outputs[0] else i for i in c.inputs]
        t.inputs.clear()
        t.outputs.clear()
    folded += 1
g.cleanup().toposort()
onnx.save(gs.export_onnx(g), path)
print(f"folded {folded} Dequant -> Transpose fans")
