#!/usr/bin/env python3
"""Convert ai4bharat/indic-conformer-600m-multilingual (the official ONNX
export: assets/*.onnx with per-tensor external data) into the folder
models.LoadIndicConformer reads:

  config.json        model_type "indicconformer", encoder_config in
                     transformers' Parakeet keys, languages, offsets, SOS
  model.safetensors  encoder.* (Parakeet names), ctc_head.*, decoder.*
                     (embedding, lstm, decoder_projector), encoder_projector.*,
                     joint.heads.<lang>.*
  vocab.json         the per-language token pieces (assets/vocab.json)

    python -I scripts/verify/convert_indicconformer.py <snapshot> <out_dir> [--xscale auto|on|off] [--dump]

snapshot is a local copy of the gated repo (accept its terms on the Hub,
then e.g. `hf download ai4bharat/indic-conformer-600m-multilingual
--local-dir <snapshot>`). Needs numpy, onnx and safetensors (torch not
needed). --dump prints every initializer with the nodes that read it, to
adapt the mapping if an export names things differently.

Weights are matched by the PyTorch names the exporter kept
(layers.N.conv.pointwise_conv1.weight, layers.N.feed_forward1.linear1.bias,
pre_encode.conv.K.weight, ...) and, for the anonymous ones
(onnx::MatMul_*, onnx::Conv_*), by the scope of the node that reads them
(/layers.N/self_attn/linear_q/MatMul, /layers.N/conv/depthwise_conv/Conv
with the BatchNorm folded in, ...). MatMul weights are stored (in, out) and
transposed; the LSTM gates are reordered from ONNX's i, o, f, c to
PyTorch's i, f, g, o.
"""
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = [a for a in sys.argv[1:] if a.startswith("--")]
snap, out_dir = args[0], args[1]
dump = "--dump" in flags
xscale_mode = "auto"
for i, a in enumerate(sys.argv):
    if a == "--xscale" and i + 1 < len(sys.argv):
        xscale_mode = sys.argv[i + 1]
A = os.path.join(snap, "assets")
os.makedirs(out_dir, exist_ok=True)


class Graph:
    """Initializers (and Constant node values) of one ONNX file, with their readers."""

    def __init__(self, name):
        self.name = name
        m = onnx.load(os.path.join(A, name + ".onnx"), load_external_data=False)
        onnx.load_external_data_for_model(m, A)
        self.g = m.graph
        self.init = {t.name: numpy_helper.to_array(t) for t in self.g.initializer}
        for n in self.g.node:
            if n.op_type == "Constant":
                for at in n.attribute:
                    if at.name == "value":
                        self.init[n.output[0]] = numpy_helper.to_array(at.t)
        self.readers = defaultdict(list)  # initializer -> [(node, input index)]
        for n in self.g.node:
            for i, x in enumerate(n.input):
                if x in self.init:
                    self.readers[x].append((n, i))
        if dump:
            print(f"== {name}.onnx")
            for k, v in self.init.items():
                rd = ", ".join(f"{n.op_type}:{n.name}[{i}]" for n, i in self.readers.get(k, []))
                print(f"  {k} {v.dtype} {tuple(v.shape)} <- {rd}")

    def get(self, name):
        return self.init.get(name)

    def by_scope(self, op, scope, idx):
        """The initializer read at input idx by the op node whose name contains scope."""
        hits = []
        for n in self.g.node:
            if n.op_type == op and scope in n.name and len(n.input) > idx and n.input[idx] in self.init:
                hits.append(n.input[idx])
        if len(hits) != 1:
            return None
        return self.init[hits[0]]

    def matmul_weight(self, scope):
        """A Linear exported as MatMul(x, W) (W is (in, out)) and Add(·, b)."""
        w = self.by_scope("MatMul", scope + "/", 1)
        if w is None:
            w = self.by_scope("Gemm", scope + "/", 1)
            return w
        return w.T

    def matmul_bias(self, scope):
        for i in (0, 1):
            b = self.by_scope("Add", scope + "/", i)
            if b is not None and b.ndim == 1:
                return b
        return None


def need(x, what):
    if x is None:
        sys.exit(f"convert_indicconformer: {what} not found (run with --dump to see the export's names)")
    return np.ascontiguousarray(x.astype(np.float32))


sd = {}
enc = Graph("encoder")

# Subsampling (dw_striding): pre_encode.conv.{0,2,3,5,6}, pre_encode.out.
for k in (0, 2, 3, 5, 6):
    w = enc.get(f"pre_encode.conv.{k}.weight")
    if w is None:
        w = enc.by_scope("Conv", f"/pre_encode/conv/conv.{k}/", 1)
    sd[f"encoder.subsampling.layers.{k}.weight"] = need(w, f"pre_encode.conv.{k}.weight")
    b = enc.get(f"pre_encode.conv.{k}.bias")
    if b is None:
        b = enc.by_scope("Conv", f"/pre_encode/conv/conv.{k}/", 2)
    sd[f"encoder.subsampling.layers.{k}.bias"] = need(b, f"pre_encode.conv.{k}.bias")
sd["encoder.subsampling.linear.weight"] = need(enc.get("pre_encode.out.weight") if enc.get("pre_encode.out.weight") is not None
                                              else enc.matmul_weight("/pre_encode/out"), "pre_encode.out weight")
sd["encoder.subsampling.linear.bias"] = need(enc.get("pre_encode.out.bias") if enc.get("pre_encode.out.bias") is not None
                                            else enc.matmul_bias("/pre_encode/out"), "pre_encode.out bias")

layers = sorted({int(m.group(1)) for k in enc.init for m in [re.match(r"layers\.(\d+)\.", k)] if m}
                | {int(m.group(1)) for n in enc.g.node for m in [re.search(r"/layers\.(\d+)/", n.name)] if m})
LINEARS = {"feed_forward1.linear1": "feed_forward1.linear1", "feed_forward1.linear2": "feed_forward1.linear2",
           "feed_forward2.linear1": "feed_forward2.linear1", "feed_forward2.linear2": "feed_forward2.linear2",
           "self_attn.linear_q": "self_attn.q_proj", "self_attn.linear_k": "self_attn.k_proj",
           "self_attn.linear_v": "self_attn.v_proj", "self_attn.linear_out": "self_attn.o_proj",
           "self_attn.linear_pos": "self_attn.relative_k_proj"}
NORMS = ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"]
heads = None
for L in layers:
    p, q = f"layers.{L}.", f"encoder.layers.{L}."
    for src, dst in LINEARS.items():
        scope = f"/layers.{L}/" + src.replace(".", "/")
        w = enc.get(p + src + ".weight")
        sd[q + dst + ".weight"] = need(w if w is not None else enc.matmul_weight(scope), p + src + ".weight")
        b = enc.get(p + src + ".bias")
        if b is None:
            b = enc.matmul_bias(scope)
        if b is not None:
            sd[q + dst + ".bias"] = need(b, p + src + ".bias")
        elif src != "self_attn.linear_pos":
            sys.exit(f"convert_indicconformer: no bias for {p + src} (run with --dump)")
    for n in NORMS:
        for kind in ("weight", "bias"):
            v = enc.get(p + n + "." + kind)
            if v is None:
                v = enc.by_scope("LayerNormalization", f"/layers.{L}/{n}/", 1 if kind == "weight" else 2)
            sd[q + n + "." + kind] = need(v, p + n + "." + kind)
    for u, dst in (("pos_bias_u", "bias_u"), ("pos_bias_v", "bias_v")):
        v = enc.get(p + "self_attn." + u)
        if v is None:
            v = enc.by_scope("Add", f"/layers.{L}/self_attn/", 1)
        sd[q + "self_attn." + dst] = need(v, p + "self_attn." + u)
        heads = sd[q + "self_attn." + dst].shape[0]
    for pc in ("pointwise_conv1", "pointwise_conv2"):
        scope = f"/layers.{L}/conv/{pc}/"
        w = enc.get(p + f"conv.{pc}.weight")
        sd[q + f"conv.{pc}.weight"] = need(w if w is not None else enc.by_scope("Conv", scope, 1), p + f"conv.{pc}.weight")
        b = enc.get(p + f"conv.{pc}.bias")
        if b is None:
            b = enc.by_scope("Conv", scope, 2)
        sd[q + f"conv.{pc}.bias"] = need(b, p + f"conv.{pc}.bias")
    # Depthwise conv, with the BatchNorm folded in by the exporter (or not).
    scope = f"/layers.{L}/conv/depthwise_conv/"
    w = enc.get(p + "conv.depthwise_conv.weight")
    sd[q + "conv.depthwise_conv.weight"] = need(w if w is not None else enc.by_scope("Conv", scope, 1),
                                                p + "conv.depthwise_conv.weight")
    b = enc.get(p + "conv.depthwise_conv.bias")
    if b is None:
        b = enc.by_scope("Conv", scope, 2)
    sd[q + "conv.depthwise_conv.bias"] = need(b, p + "conv.depthwise_conv.bias")
    if enc.get(p + "conv.batch_norm.running_mean") is not None:
        for a, bname in (("weight", "weight"), ("bias", "bias"), ("running_mean", "running_mean"), ("running_var", "running_var")):
            sd[q + "conv.norm." + bname] = need(enc.get(p + "conv.batch_norm." + a), p + "conv.batch_norm." + a)

D = sd["encoder.subsampling.linear.weight"].shape[0]
C = sd["encoder.subsampling.layers.0.weight"].shape[0]
n_mels = sd["encoder.subsampling.linear.weight"].shape[1] // C * 8
ffn = sd["encoder.layers.0.feed_forward1.linear1.weight"].shape[0]
kernel = sd["encoder.layers.0.conv.depthwise_conv.weight"].shape[-1]
if xscale_mode == "auto":
    # NeMo's RelPositionalEncoding multiplies by sqrt(d_model) when xscaling.
    target = math.sqrt(D)
    xscale = any(n.op_type == "Mul" and any(x in enc.init and enc.init[x].size == 1
                                            and abs(float(enc.init[x].reshape(-1)[0]) - target) < 1e-3
                                            for x in n.input) for n in enc.g.node)
else:
    xscale = xscale_mode == "on"
print(f"encoder: {len(layers)} layers, d_model {D}, {heads} heads, ffn {ffn}, kernel {kernel}, "
      f"{n_mels} mels, subsampling channels {C}, xscaling {xscale}")

# CTC head: one Conv1d over every language's tokens + blank.
ctc = Graph("ctc_decoder")
convs = [n for n in ctc.g.node if n.op_type == "Conv"]
assert len(convs) == 1, "ctc_decoder: expected one Conv"
sd["ctc_head.weight"] = need(ctc.init[convs[0].input[1]], "ctc weight")
sd["ctc_head.bias"] = need(ctc.init[convs[0].input[2]], "ctc bias")
ctc_vocab = sd["ctc_head.weight"].shape[0]

# Prediction network: embedding (Gather) + stacked LSTM.
dec = Graph("rnnt_decoder")
gathers = [n for n in dec.g.node if n.op_type == "Gather" and n.input[0] in dec.init and dec.init[n.input[0]].ndim == 2]
assert len(gathers) == 1, "rnnt_decoder: expected one embedding Gather"
sd["decoder.embedding.weight"] = need(dec.init[gathers[0].input[0]], "embedding")
lstms = [n for n in dec.g.node if n.op_type == "LSTM"]
assert lstms, "rnnt_decoder: no LSTM node"
H = None
for li, n in enumerate(lstms):
    W, R = dec.init[n.input[1]][0], dec.init[n.input[2]][0]  # (4H, in), (4H, H), gates i o f c
    H = R.shape[1]
    B = dec.init[n.input[3]][0] if len(n.input) > 3 and n.input[3] in dec.init else np.zeros(8 * H, np.float32)
    order = np.concatenate([np.arange(g * H, (g + 1) * H) for g in (0, 2, 3, 1)])  # -> i f g o
    sd[f"decoder.lstm.weight_ih_l{li}"] = need(W[order], "lstm W")
    sd[f"decoder.lstm.weight_hh_l{li}"] = need(R[order], "lstm R")
    sd[f"decoder.lstm.bias_ih_l{li}"] = need(B[:4 * H][order], "lstm Wb")
    sd[f"decoder.lstm.bias_hh_l{li}"] = need(B[4 * H:][order], "lstm Rb")


def single_linear(name, din, dout):
    g = Graph(name)
    mats = [v for v in g.init.values() if v.ndim == 2]
    vecs = [v for v in g.init.values() if v.ndim == 1 and v.shape[0] == dout]
    assert len(mats) == 1 and len(vecs) == 1, f"{name}: expected one weight and one bias"
    w = mats[0]
    if w.shape == (din, dout) and din != dout or (din == dout and any(n.op_type == "MatMul" for n in g.g.node)):
        w = w.T
    assert w.shape == (dout, din), f"{name}: weight {w.shape}"
    return need(w, name), need(vecs[0], name)


sd["encoder_projector.weight"], sd["encoder_projector.bias"] = single_linear("joint_enc", D, H)
sd["decoder.decoder_projector.weight"], sd["decoder.decoder_projector.bias"] = single_linear("joint_pred", H, H)

masks = json.load(open(os.path.join(A, "language_masks.json")))
vocab = json.load(open(os.path.join(A, "vocab.json"), encoding="utf-8"))
cfg_in = json.load(open(os.path.join(snap, "config.json")))
langs, offsets, lang_vocab = [], {}, None
for lang, mask in masks.items():
    idx = [i for i, b in enumerate(mask) if b]
    assert idx[-1] == ctc_vocab - 1, f"{lang}: mask does not end at the shared blank"
    toks = idx[:-1]
    assert toks == list(range(toks[0], toks[0] + len(toks))), f"{lang}: tokens not contiguous"
    lang_vocab = lang_vocab or len(toks)
    assert len(toks) == lang_vocab
    langs.append(lang)
    offsets[lang] = toks[0]
    if os.path.exists(os.path.join(A, f"joint_post_net_{lang}.onnx")):
        sd[f"joint.heads.{lang}.weight"], sd[f"joint.heads.{lang}.bias"] = single_linear(f"joint_post_net_{lang}", H, lang_vocab + 1)
assert cfg_in["BLANK_ID"] == lang_vocab

config = dict(
    model_type="indicconformer",
    encoder_config=dict(hidden_size=D, num_hidden_layers=len(layers), num_attention_heads=heads, intermediate_size=ffn,
                        hidden_act="silu", attention_bias=True, convolution_bias=True, conv_kernel_size=kernel,
                        subsampling_factor=8, subsampling_conv_channels=C, num_mel_bins=n_mels,
                        subsampling_conv_kernel_size=3, subsampling_conv_stride=2, scale_input=xscale),
    languages=langs, language_offsets=offsets, lang_vocab_size=lang_vocab, ctc_vocab_size=ctc_vocab,
    blank_token_id=ctc_vocab - 1, pred_vocab_size=sd["decoder.embedding.weight"].shape[0],
    decoder_hidden_size=H, num_decoder_layers=len(lstms), sos_token_id=cfg_in["SOS"],
    max_symbols_per_step=cfg_in["RNNT_MAX_SYMBOLS"], hidden_act="relu",
    source="ai4bharat/indic-conformer-600m-multilingual (MIT), converted by scripts/verify/convert_indicconformer.py")
save_file(sd, os.path.join(out_dir, "model.safetensors"))
with open(os.path.join(out_dir, "config.json"), "w") as f:
    json.dump(config, f, indent=1)
with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)
print(f"wrote {out_dir}: {len(sd)} tensors, {sum(v.size for v in sd.values()) / 1e6:.0f}M params, {len(langs)} languages")
