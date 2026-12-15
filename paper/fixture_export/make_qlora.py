# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""Build a QLoRA-style CCT: int8 frozen base weights + fp32 LoRA adapters.

What this is, precisely, so the paper does not overclaim: GAP9's Deeploy backend binds
`Dequant` only for int8->float32 and int32->float32 (Targets/PULPOpen/Bindings.py:580),
and its kernel is per-tensor symmetric, `out[i] = (in[i] - zero_point) * scale`
(Targets/Generic/Templates/DequantTemplate.py). So this is INT8 PER-TENSOR, not the
NF4 blockwise double quantization of the QLoRA paper -- the idea (quantized frozen
base, full-precision adapters) at the precision the hardware actually supports.

Each frozen weight constant W feeding a Gemm/MatMul is replaced by

    Constant(int8 Wq)  ->  Dequant(scale, zero_point=0, bit_width=8)  ->  W_hat  ->  Gemm

so the PERSISTENT cost drops to a quarter while the dequantized fp32 copy is only
transient. The dequantization is an ordinary ONNX node, which means the rematerializer
can also recompute it rather than keeping W_hat live -- quantization and recompute
compose here rather than competing.

Trainable LoRA A/B and every bias are left in fp32.

usage: make_qlora.py <src_dir> <dst_dir>
"""
import os
import shutil
import sys

import numpy as np
import onnx
import onnx_graphsurgeon as gs

SRC, DST = sys.argv[1], sys.argv[2]
if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

P = f'{DST}/network.onnx'
g = gs.import_onnx(onnx.load(P))
prod = {o.name: n for n in g.nodes for o in n.outputs if o is not None and o.name}


# The weights live in `op='Constant'` NODES (their array is the node's `value`
# attribute), not as gs.Constant tensors hanging off a consumer's input list, so
# scanning node inputs finds only the little int64 shape vectors.
def frozen_value(node):
    if node.op != 'Constant':
        return None
    n = node.name.lower()
    if 'lora' in n or 'bias' in n:
        return None
    v = node.attrs.get('value')
    if v is None:
        return None
    a = np.asarray(v.values)
    # threshold in ELEMENTS: ResNet8's early conv weights are 16x16x3x3 = 2304, so a
    # 4096 floor silently skipped every layer1 kernel and half the saving with it.
    _min = int(os.environ.get('QUANT_MIN_ELEMS', '1024'))
    if a.dtype != np.float32 or a.size < _min or a.ndim < 2:
        return None
    return a


targets = [(nd, a) for nd in g.nodes if (a := frozen_value(nd)) is not None]
print(f'{len(targets)} frozen weight constants to quantize')
saved = 0
for nd, a in targets:
    amax = float(np.max(np.abs(a)))
    scale = amax / 127.0 if amax > 0 else 1.0
    q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
    err = float(np.max(np.abs(q.astype(np.float32) * scale - a)))

    # Keep the ORIGINAL output tensor (name, dtype, consumers) as the Dequant's output,
    # so every consumer is untouched; the Constant now emits the int8 array instead.
    orig_out = nd.outputs[0]
    q_out = gs.Variable(name = f'{orig_out.name}_int8', dtype = np.int8, shape = list(a.shape))
    nd.attrs['value'] = gs.Constant(name = f'{nd.name}_int8_val', values = q)
    nd.outputs = [q_out]
    g.nodes.append(
        gs.Node(op = 'Dequant',
                name = f'{nd.name}_Dequant',
                attrs = {
                    'scale': float(scale),
                    'zero_point': 0.0,
                    'bit_width': 8,
                    'signed': True
                },
                inputs = [q_out],
                outputs = [orig_out]))
    saved += a.size * 4 - q.size
    print(f'  {a.size*4/1024:7.1f}KB -> {q.size/1024:6.1f}KB  max_abs_err={err:.2e}  {nd.name[-44:]}')

g.cleanup().toposort()
onnx.save(gs.export_onnx(g), P)
print(f'\npersistent weight bytes saved: {saved/1024:.1f}KB')
print(f'wrote {P}')
