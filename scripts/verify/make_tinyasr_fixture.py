#!/usr/bin/env python3
"""Tiny random-weight TinyASR checkpoints for models/tinyasr_test.go.

    python -I scripts/verify/make_tinyasr_fixture.py <out_dir>

Writes two models in the release's float32 checkpoint layout (config.json,
model.safetensors, tokens.json) plus the same weights as .tzf runtime files:
model.tzf (every tensor f32) and model-q.tzf (2-D+ weights as int4 groups of
16 with f16 scales, the decoder and joiner int8 per row, as
train/support/export_tzf2.py writes them). A 3 s synthetic clip goes to
audio.f32 (16 kHz little-endian float32).

  tdt   TDT joiner (5 durations), LSTM decoder, per-language decoder vector,
        Ukrainian-style own letters for the second language
  rnnt  RNN-T joiner, stateless decoder, first_block_all = 0

The Rust library's outputs on these files (scripts/verify/ref_tinyasr_real.py
fixture <out_dir>) are the test's expected values.
"""
import json
import os
import struct
import sys

import numpy as np
from safetensors.numpy import save_file

rng = np.random.default_rng(1234)

SHARED, SIZE = 8, 12
SPECIAL = ["<blk>", "<sos/eos>", "<unk>", "▁", ",", ".", "?", "!"]


def pieces(n_langs):
    out = list(SPECIAL)
    letters = ["abcdefghijkl", "mnopqrstuvwґ"]
    for k in range(n_langs):
        for i, c in enumerate(letters[k]):
            out.append(("▁" if i % 3 == 0 else "") + c + ("." if i == 7 else ""))
    return out


def stack_cfg():
    return {
        "num_encoder_layers": [1, 1, 1], "downsampling_factor": [1, 2, 1], "feedforward_dim": [32, 48, 32],
        "num_heads": [2, 2, 2], "encoder_dim": [16, 24, 16], "query_head_dim": [4, 4, 4], "value_head_dim": [4, 4, 4],
        "pos_head_dim": [2, 2, 2], "cnn_module_kernel": [5, 3, 5],
    }


def w(*shape, scale=1.0):
    fan = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    return (rng.standard_normal(shape) * scale / np.sqrt(max(fan, 1))).astype(np.float32)


def model(kind):
    sc = stack_cfg()
    pos_dim, dec, jd, ctx, n_langs = 8, 16, 16, 2, 2
    t = {}
    t["encoder_embed.conv.0.weight"], t["encoder_embed.conv.0.bias"] = w(8, 1, 3, 3), w(8, scale=0.1)
    t["encoder_embed.conv.4.weight"], t["encoder_embed.conv.4.bias"] = w(32, 8, 3, 3), w(32, scale=0.1)
    t["encoder_embed.conv.7.weight"], t["encoder_embed.conv.7.bias"] = w(128, 32, 3, 3), w(128, scale=0.1)
    t["encoder_embed.convnext.depthwise_conv.weight"] = w(128, 1, 7, 7)
    t["encoder_embed.convnext.depthwise_conv.bias"] = w(128, scale=0.1)
    t["encoder_embed.convnext.pointwise_conv1.weight"] = w(32, 128, 1, 1)
    t["encoder_embed.convnext.pointwise_conv1.bias"] = w(32, scale=0.1)
    t["encoder_embed.convnext.pointwise_conv2.weight"] = w(128, 32, 1, 1, scale=0.5)
    t["encoder_embed.convnext.pointwise_conv2.bias"] = w(128, scale=0.1)
    d0 = sc["encoder_dim"][0]
    t["encoder_embed.out.weight"], t["encoder_embed.out.bias"] = w(d0, 19 * 128), w(d0, scale=0.1)
    t["encoder_embed.out_norm.bias"] = w(d0, scale=0.3)
    t["encoder_embed.out_norm.log_scale"] = np.array(0.1, dtype=np.float32)
    for s in range(3):
        dim, ff, h = sc["encoder_dim"][s], sc["feedforward_dim"][s], sc["num_heads"][s]
        qd, vd, pd, k = sc["query_head_dim"][s], sc["value_head_dim"][s], sc["pos_head_dim"][s], sc["cnn_module_kernel"][s]
        ds = sc["downsampling_factor"][s]
        base = f"encoder.encoders.{s}" + (".encoder" if ds != 1 else "")
        for l in range(sc["num_encoder_layers"][s]):
            p = f"{base}.layers.{l}."
            for i, f in ((1, ff * 3 // 4), (2, ff), (3, ff * 5 // 4)):
                t[p + f"feed_forward{i}.in_proj.weight"], t[p + f"feed_forward{i}.in_proj.bias"] = w(f, dim), w(f, scale=0.1)
                t[p + f"feed_forward{i}.out_proj.weight"], t[p + f"feed_forward{i}.out_proj.bias"] = w(dim, f, scale=0.5), w(dim, scale=0.1)
            hid = 3 * dim // 4
            t[p + "nonlin_attention.in_proj.weight"], t[p + "nonlin_attention.in_proj.bias"] = w(3 * hid, dim), w(3 * hid, scale=0.1)
            t[p + "nonlin_attention.out_proj.weight"], t[p + "nonlin_attention.out_proj.bias"] = w(dim, hid, scale=0.5), w(dim, scale=0.1)
            t[p + "self_attn_weights.in_proj.weight"] = w(2 * h * qd + h * pd, dim, scale=2.0)
            t[p + "self_attn_weights.in_proj.bias"] = w(2 * h * qd + h * pd, scale=0.1)
            t[p + "self_attn_weights.linear_pos.weight"] = w(h * pd, pos_dim)
            for n in ("self_attn1", "self_attn2"):
                t[p + n + ".in_proj.weight"], t[p + n + ".in_proj.bias"] = w(h * vd, dim), w(h * vd, scale=0.1)
                t[p + n + ".out_proj.weight"], t[p + n + ".out_proj.bias"] = w(dim, h * vd, scale=0.5), w(dim, scale=0.1)
            for n in ("conv_module1", "conv_module2"):
                q = p + n + "."
                t[q + "in_proj.weight"], t[q + "in_proj.bias"] = w(2 * dim, dim), w(2 * dim, scale=0.1)
                t[q + "depthwise_conv.causal_conv.weight"] = w(dim, 1, k // 2 + 1)
                t[q + "depthwise_conv.causal_conv.bias"] = w(dim, scale=0.1)
                t[q + "depthwise_conv.chunkwise_conv.weight"] = w(dim, 1, k)
                t[q + "depthwise_conv.chunkwise_conv.bias"] = w(dim, scale=0.1)
                t[q + "depthwise_conv.chunkwise_conv_scale"] = (rng.standard_normal((2, dim, k)) * 0.1).astype(np.float32)
                t[q + "out_proj.weight"], t[q + "out_proj.bias"] = w(dim, dim, scale=0.5), w(dim, scale=0.1)
            t[p + "norm.bias"] = w(dim, scale=0.3)
            t[p + "norm.log_scale"] = np.array(-0.2, dtype=np.float32)
            for n in ("bypass.bypass_scale", "bypass_mid.bypass_scale"):
                t[p + n] = rng.uniform(0.3, 0.9, dim).astype(np.float32)
        if ds != 1:
            t[f"encoder.encoders.{s}.downsample.bias"] = rng.standard_normal(ds).astype(np.float32)
            t[f"encoder.encoders.{s}.out_combiner.bypass_scale"] = rng.uniform(0.3, 0.9, dim).astype(np.float32)
    t["encoder.downsample_output.bias"] = rng.standard_normal(2).astype(np.float32)
    enc_dim = max(sc["encoder_dim"])
    vocab = SHARED + n_langs * SIZE
    t["lang_embed.weight"] = w(n_langs, d0, scale=3.0)
    t["decoder.embedding.weight"] = w(vocab, dec, scale=4.0)
    t["decoder.conv.weight"] = w(dec, 4, ctx)
    t["joiner.encoder_proj.weight"], t["joiner.encoder_proj.bias"] = w(jd, enc_dim, scale=2.0), w(jd, scale=0.1)
    t["joiner.decoder_proj.weight"], t["joiner.decoder_proj.bias"] = w(jd, dec, scale=2.0), w(jd, scale=0.1)
    t["joiner.output_linear.weight"], t["joiner.output_linear.bias"] = w(vocab, jd, scale=3.0), w(vocab, scale=0.3)
    t["joiner.output_linear.bias"][0] += 1.0  # some blanks
    t["simple_am_proj.weight"] = w(vocab, jd)  # ignored by the runtime, as in the release's checkpoints
    rc = {"shared": SHARED, "lang_size": SIZE, "n_langs": n_langs, "vocab": vocab, "pos_dim": pos_dim,
          "decoder_dim": dec, "joiner_dim": jd, "context": ctx, "blank": 0, "left_context": 8, "chunk": 8}
    for key, v in sc.items():
        for i, x in enumerate(v):
            rc[f"{key}.{i}"] = x
    rc["n_stacks"] = 3
    text = {"lang.0": "en", "lang.1": "uk"}
    fmt = "TZF3"
    if kind == "tdt":
        t["joiner.duration_linear.weight"], t["joiner.duration_linear.bias"] = w(5, jd, scale=2.0), w(5, scale=0.3)
        hd = 8
        t["decoder.lstm.weight_ih_l0"], t["decoder.lstm.weight_hh_l0"] = w(4 * hd, dec), w(4 * hd, hd)
        t["decoder.lstm.bias_ih_l0"], t["decoder.lstm.bias_hh_l0"] = w(4 * hd, scale=0.1), w(4 * hd, scale=0.1)
        t["decoder.lstm_proj.weight"] = w(dec, hd)
        t["decoder.lstm_gate_m.g"] = np.array(0.7, dtype=np.float32)
        t["lang_dec.weight"] = w(n_langs, dec, scale=2.0)
        text["lang.1.own"] = "ґҐ"
        text["lang.1.quotes"] = "“”"
        fmt = "TZF4"
    else:
        rc["first_block_all"] = 0
        rc["chunk"] = 4
        fmt = "TZF5"
    return fmt, rc, text, t


def quant(v, bits, group):
    """export_tzf2.quant: codes and scales (f16 for groups, f32 per row)."""
    q = 2 ** (bits - 1) - 1
    x = v.reshape(v.shape[0], -1).astype(np.float32)
    n, k = x.shape
    if group:
        x = np.pad(x, ((0, 0), (0, (-k) % group))).reshape(n, -1, group)
        s = np.maximum(np.abs(x).max(-1, keepdims=True) / q, 1e-12).astype(np.float16)
        c = np.clip(np.round(x / s.astype(np.float32)), -q, q).astype(np.int8).reshape(n, -1)
        return c, s.reshape(n, -1), group, 1
    s = np.maximum(np.abs(x).max(-1, keepdims=True) / q, 1e-12).astype(np.float32)
    c = np.clip(np.round(x / s), -q, q).astype(np.int8)
    return c, s.reshape(n, 1), k, 0


def scheme(name):
    if name.startswith(("joiner.", "decoder.")) or name == "lang_dec.weight":
        return 8, 0
    return 4, 16


SKIP = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder")


def write_tzf(path, fmt, rc, text, tensors, toks, quantize):
    with open(path, "wb") as f:
        f.write(fmt.encode())
        f.write(struct.pack("<I", len(rc)))
        for k, v in rc.items():
            b = k.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<i", v))
        f.write(struct.pack("<I", len(text)))
        for k, v in text.items():
            b, s = k.encode(), v.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<H", len(s)) + s)
        items = [(k, v) for k, v in tensors.items() if not k.startswith(SKIP)]
        f.write(struct.pack("<I", len(items)))
        for k, v in items:
            b = k.encode()
            integer = quantize and v.ndim >= 2
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<BB", int(integer), v.ndim))
            f.write(struct.pack(f"<{v.ndim}I", *v.shape))
            if not integer:
                f.write(b"\0" * (-f.tell() % 4))
                f.write(np.ascontiguousarray(v, dtype="<f4").tobytes())
                continue
            bits, group = scheme(k)
            codes, scales, g, st = quant(v, bits, group)
            f.write(struct.pack("<BIB", bits, g, st))
            f.write(b"\0" * (-f.tell() % 4))
            cb = codes.ravel()
            if bits == 4:
                u = (cb.astype(np.int16) + 8).astype(np.uint8)
                if len(u) % 2:
                    u = np.append(u, 0)
                data = (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()
            else:
                data = cb.astype(np.int8).tobytes()
            f.write(data)
            f.write(b"\0" * (-f.tell() % 4))
            f.write(scales.astype(np.float16 if st else np.float32).tobytes())
        f.write(struct.pack("<I", len(toks)))
        for p in toks:
            b = p.encode()
            f.write(struct.pack("<H", len(b)) + b)


def main(out):
    for kind in ("tdt", "rnnt"):
        d = os.path.join(out, kind)
        os.makedirs(d, exist_ok=True)
        fmt, rc, text, t = model(kind)
        toks = pieces(rc["n_langs"])
        cfg = {"format": fmt, "architecture": "zipformer", "runtime_config": rc, "text_config": text}
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        with open(os.path.join(d, "tokens.json"), "w", encoding="utf-8") as f:
            json.dump(toks, f, ensure_ascii=False, indent=2)
        save_file(t, os.path.join(d, "model.safetensors"), metadata={"format": "pt", "precision": "float32"})
        write_tzf(os.path.join(d, "model.tzf"), fmt, rc, text, t, toks, False)
        write_tzf(os.path.join(d, "model-q.tzf"), fmt, rc, text, t, toks, True)
    sr = 16000
    n = 3 * sr
    tt = np.arange(n) / sr
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 1.3 * tt)
    x = 0.3 * env * np.sin(2 * np.pi * (220 + 180 * np.sin(2 * np.pi * 0.7 * tt)) * tt)
    x += 0.02 * rng.standard_normal(n)
    x[int(1.4 * sr):int(1.7 * sr)] *= 0.01
    x.astype("<f4").tofile(os.path.join(out, "audio.f32"))


if __name__ == "__main__":
    main(sys.argv[1])
