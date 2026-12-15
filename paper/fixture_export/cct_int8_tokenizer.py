#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0
"""cct_int8_tokenizer.py — QLoRA CCT with a fully integer (W8A8) conv tokenizer.

The tokenizer is frozen and comes first, so no gradient ever flows through it: it can run the
cluster's integer pulp-nn kernels (RequantizedConv, uint8 MaxPool) while the backbone keeps
int8 weights with fp32 activations. The deployed graph becomes

  input(fp32) -> Quant(int8) -> Conv(int8 W) -> RequantShift(uint8 = ReLU) -> MaxPool(uint8)
              -> Conv(int8 W) -> RequantShift(uint8) -> MaxPool(uint8) -> Dequant -> Reshape ...

Every requant ratio is mul / 2^shift with an integer mul, and each activation scale is DEFINED
from it (s_out = s_w * s_in * 2^shift / mul), so the integer network below is the model -- not
an approximation of a float one. The reference losses are then produced by running the
backbone's ORT training graph on the exact integer tokenizer features.

  build <deployed_train_dir> <out_train_dir>
      reads network.onnx / inputs.npz of a deployed QLoRA fixture, writes the rewritten
      network.onnx, tokenizer_int8.json (the quantization) and tok_features.npz (per mini-batch).
  sim <export_dir> <features.npz|float> <deployed_train_dir> <out outputs.npz>
      (x86 chroot, onnxruntime-training) cuts network_train.onnx at the tokenizer output,
      replays the exporter's 4-step SGD on the given features and writes outputs.npz.
      `float` recomputes the original fp32 tokenizer with ORT -- it must reproduce the
      fixture's existing losses, which validates the cut.
"""
import json
import os
import shutil
import sys

import numpy as np

TOK_OUT = "node_0_tokenizer_conv_layers_conv_layers_1_conv_layers_1_2_MaxPool__0"
CONV = ["tokenizer_conv_layers_0_0_weight", "tokenizer_conv_layers_1_0_weight"]
LR = 1e-3


def minibatches(inp):
    """(image, label) per mini-batch in the harness order."""
    out = [(inp["arr_0000"], inp["arr_0001"])]
    k = 1
    while f"mb{k}_arr_0000" in inp:
        out.append((inp[f"mb{k}_arr_0000"], inp[f"mb{k}_arr_0001"]))
        k += 1
    return out


# --------------------------------------------------------------------------- integer model
def quant_input(x, inv_scale):
    """QuantTemplate: round half away from zero of x * inv_scale (double), clamp to int8."""
    v = x.astype(np.float64) * inv_scale
    q = np.trunc(v + np.where(v >= 0, 0.5, -0.5))
    return np.clip(q, -128, 127).astype(np.int64)


def conv_int(x, w, pad = 1):
    """x [C,H,W] int, w [F,C,3,3] int -> [F,H,W] int64 accumulators (stride 1, zero pad)."""
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    cols = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis = (1, 2))  # C,H,W,3,3
    cols = cols.transpose(1, 2, 0, 3, 4).reshape(H, W, -1)  # H,W,C*9
    return np.einsum("hwk,fk->fhw", cols, w.reshape(w.shape[0], -1).astype(np.int64))


def requant_u8(acc, mul, shift):
    """pulp_nn_bn_quant_u8 after PULPConvRequantMergePass: (mul*acc + 2^(shift-1)) >> shift, clip [0,255]."""
    v = mul * acc + (1 << (shift - 1))
    assert np.abs(v).max() < 2**31, "int32 overflow in requant"
    return np.clip(v >> shift, 0, 255)


def maxpool(x, k = 3, s = 2, pad = 1):
    """uint8 max pool; padding never wins because every value is >= 0."""
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), constant_values = 0)
    win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis = (1, 2))[:, ::s, ::s]
    return win.max(axis = (-1, -2))


def pick_requant(ratio, lo = 32):
    """integer mul in [lo, 2*lo) and shift with mul / 2^shift ~= ratio."""
    shift = int(np.floor(np.log2(lo / ratio))) + 1
    mul = int(round(ratio * 2**shift))
    while mul >= 2 * lo:
        shift -= 1
        mul = int(round(ratio * 2**shift))
    assert shift >= 1 and lo <= mul < 2 * lo, (ratio, mul, shift)
    return mul, shift


def float_tokenizer(x, w0, w1):
    """fp32 reference tokenizer (calibration only)."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(x.astype(np.float32))
    a0 = F.relu(F.conv2d(t, torch.from_numpy(w0), padding = 1))
    p0 = F.max_pool2d(a0, 3, 2, 1)
    a1 = F.relu(F.conv2d(p0, torch.from_numpy(w1), padding = 1))
    return a0.numpy(), a1.numpy()


def build(dep, out):
    import onnx
    import onnx_graphsurgeon as gs

    name = os.path.basename(dep.rstrip("/"))
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(dep, out)
    g = gs.import_onnx(onnx.load(os.path.join(dep, "network.onnx")))
    deq = {n.outputs[0].name: n for n in g.nodes if n.op == "Dequant"}
    by_out = {t.name: n for n in g.nodes for t in n.outputs}

    def values(t):  # an initializer, or the output of a Constant node
        if isinstance(t, gs.Constant):
            return np.asarray(t.values)
        v = by_out[t.name].attrs["value"]
        return np.asarray(v.values if hasattr(v, "values") else v)

    wq = [values(deq[c].inputs[0]).astype(np.int64) for c in CONV]
    sw = [float(deq[c].attrs["scale"]) for c in CONV]
    inp = np.load(os.path.join(dep, "inputs.npz"))
    mbs = minibatches(inp)

    # calibration on the fixture's own mini-batches (max of each activation)
    xs = np.concatenate([m[0] for m in mbs])
    a0, a1 = float_tokenizer(xs, (wq[0] * sw[0]).astype(np.float32), (wq[1] * sw[1]).astype(np.float32))
    s_in = float(np.abs(xs).max()) / 127.0
    mul0, sh0 = pick_requant(sw[0] * s_in / (float(a0.max()) / 255.0), lo = 64)
    s_a0 = sw[0] * s_in * 2**sh0 / mul0
    mul1, sh1 = pick_requant(sw[1] * s_a0 / (float(a1.max()) / 255.0), lo = 32)
    s_a1 = sw[1] * s_a0 * 2**sh1 / mul1

    feats, sat = [], []
    for x, _ in mbs:
        q = quant_input(x[0], 1.0 / s_in)
        y0 = requant_u8(conv_int(q, wq[0]), mul0, sh0)
        p0 = maxpool(y0)
        y1 = requant_u8(conv_int(p0, wq[1]), mul1, sh1)
        p1 = maxpool(y1)
        sat.append([float((y0 == 255).mean()), float((y1 == 255).mean())])
        feats.append(np.float32(p1.astype(np.float64) * s_a1)[None])
    np.savez(os.path.join(out, "tok_features.npz"), *feats)
    meta = dict(fixture = name,
                s_in = s_in,
                inv_s_in = 1.0 / s_in,
                w_scale = sw,
                mul = [mul0, mul1],
                shift = [sh0, sh1],
                s_a0 = s_a0,
                s_a1 = s_a1,
                saturated_fraction = sat,
                calib_max = [float(np.abs(xs).max()), float(a0.max()),
                             float(a1.max())])
    json.dump(meta, open(os.path.join(out, "tokenizer_int8.json"), "w"), indent = 1)

    # ---- graph rewrite
    tok_out = [t for t in g.tensors().values() if t.name == TOK_OUT][0]
    x_in = [t for t in g.inputs if t.name == "input"][0]
    old = [n for n in g.nodes if "tokenizer_conv_layers" in n.name and n.op in ("Conv", "Relu", "MaxPool", "Dequant")]
    for n in old:
        n.outputs.clear()
        n.inputs.clear()

    def const(nm, arr):
        return gs.Constant(nm, np.asarray(arr))

    qx = gs.Variable("tok_q_input", dtype = np.int8, shape = [1, 3, 32, 32])
    nodes = [
        gs.Node("Quant",
                "tok_Quant",
                attrs = dict(scale = 1.0 / s_in, zero_point = 0.0, bit_width = 8, signed = 1),
                inputs = [x_in],
                outputs = [qx])
    ]
    cur, C, HW = qx, [64, 128], [32, 16]
    for i in range(2):
        full, half = [1, C[i], HW[i], HW[i]], [1, C[i], HW[i] // 2, HW[i] // 2]
        c = gs.Variable(f"tok_conv{i}_acc", dtype = np.int32, shape = full)
        r = gs.Variable(f"tok_act{i}", dtype = np.uint8, shape = full)
        p = gs.Variable(f"tok_pool{i}", dtype = np.uint8, shape = half)
        k = C[i]
        nodes += [
            gs.Node("Conv",
                    f"tok_Conv{i}",
                    attrs = dict(pads = [1, 1, 1, 1],
                                 strides = [1, 1],
                                 kernel_shape = [3, 3],
                                 group = 1,
                                 dilations = [1, 1]),
                    inputs = [cur, const(f"tok_conv{i}_weight", wq[i].astype(np.int8))],
                    outputs = [c]),
            gs.Node("RequantShift",
                    f"tok_RQS{i}",
                    attrs = dict(div = const(f"tok_rqs{i}_div", np.array(2**[sh0, sh1][i], dtype = np.int64)),
                                 n_levels_out = const(f"tok_rqs{i}_nl", np.array(256, dtype = np.int64)),
                                 signed = const(f"tok_rqs{i}_signed", np.array(0, dtype = np.int64))),
                    inputs = [
                        c,
                        const(f"tok_rqs{i}_mul", np.full((k, 1, 1), [mul0, mul1][i], dtype = np.int32)),
                        const(f"tok_rqs{i}_add", np.zeros((k, 1, 1), dtype = np.int32))
                    ],
                    outputs = [r]),
            gs.Node("MaxPool",
                    f"tok_MaxPool{i}",
                    attrs = dict(pads = [1, 1, 1, 1],
                                 kernel_shape = [3, 3],
                                 strides = [2, 2],
                                 ceil_mode = 0,
                                 dilations = [1, 1]),
                    inputs = [r],
                    outputs = [p]),
        ]
        cur = p
    nodes.append(
        gs.Node("Dequant",
                "tok_Dequant",
                attrs = dict(scale = s_a1, zero_point = 0.0, bit_width = 8, signed = 0),
                inputs = [cur],
                outputs = [tok_out]))
    g.nodes.extend(nodes)
    g.cleanup().toposort()
    onnx.save(gs.export_onnx(g), os.path.join(out, "network.onnx"))
    print(json.dumps(meta, indent = 1))


# --------------------------------------------------------------------------- reference
def sim(export_dir, feats_arg, dep, out_npz):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(os.path.join(export_dir, "network_train.onnx"))
    init = {
        i.name: numpy_helper.to_array(i)
        for i in onnx.load(os.path.join(export_dir, "network_infer.onnx")).graph.initializer
    }
    inp = np.load(os.path.join(dep, "inputs.npz"))
    mbs = minibatches(inp)

    if feats_arg == "float":  # ORT on the fp32 tokenizer of the training graph itself
        sub = onnx.utils.Extractor(m).extract_model(["input"] + CONV, [TOK_OUT])
        s = ort.InferenceSession(sub.SerializeToString(), providers = ["CPUExecutionProvider"])
        feats = [s.run(None, {"input": x, CONV[0]: init[CONV[0]], CONV[1]: init[CONV[1]]})[0] for x, _ in mbs]
    else:
        f = np.load(feats_arg)
        feats = [f[f"arr_{i}"] for i in range(len(mbs))]

    g = m.graph
    drop = [n for n in g.node if any(o.startswith("node_0_tokenizer_conv_layers") for o in n.output)]
    for n in drop:
        g.node.remove(n)
    used = {i for n in g.node for i in n.input}
    for i in [i for i in g.input if i.name not in used]:
        g.input.remove(i)
    g.input.append(helper.make_tensor_value_info(TOK_OUT, TensorProto.FLOAT, list(feats[0].shape)))

    grads = {}
    for n in g.node:
        if "InPlaceAccumulator" in n.op_type and n.input[1].endswith("_grad"):
            grads[n.input[1][:-5]] = n.input[1]
    for gn in grads.values():
        g.output.append(helper.make_tensor_value_info(gn, TensorProto.FLOAT, None))
    s = ort.InferenceSession(m.SerializeToString(), providers = ["CPUExecutionProvider"])
    outs = [o.name for o in s.get_outputs()]
    w = {k: v.copy() for k, v in init.items()}
    losses = []
    for mb, (feat, (_, y)) in enumerate(zip(feats, mbs)):
        feed = {}
        for i in s.get_inputs():
            shape = [d for d in i.shape if isinstance(d, int) and d > 0]
            if i.name == TOK_OUT:
                feed[i.name] = feat
            elif i.type == "tensor(int64)":
                feed[i.name] = y
            elif i.type == "tensor(bool)":
                feed[i.name] = np.array([True])
            elif i.name in w:
                feed[i.name] = w[i.name]
            else:
                feed[i.name] = np.zeros(shape, dtype = np.float32)
        r = dict(zip(outs, s.run(None, feed)))
        losses.append(
            float(
                np.array([v for k, v in r.items() if "loss" in k.lower() and "grad" not in k.lower()][0]).flatten()[0]))
        for p, gn in grads.items():
            w[p] = w[p] - LR * r[gn]
    ref = dict(np.load(os.path.join(dep, "outputs.npz")))
    new = {k: (w[k] if k in w else v) for k, v in ref.items() if k != "loss"}
    new["loss"] = np.array(losses, dtype = np.float32)
    np.savez(out_npz, **new)
    print("losses", losses, "fixture", ref["loss"].tolist())


if __name__ == "__main__":
    {"build": build, "sim": sim}[sys.argv[1]](*sys.argv[2:])
