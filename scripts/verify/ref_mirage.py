"""Tiny-weight reference for Mirage (Cactus-Compute/mirage, ROADMAP 1.3 #9).

Usage: python -I ref_mirage.py <light models/testdata>

Mirage has no official model code (Cactus runs it in a closed engine), so
the reference is the CPU path of the only open port, swedishembedded/brain
crates/mirage (Apache 2.0, commit 5e6fa48), transcribed to numpy (float64)
operation by operation, unfolded: the Walsh rotation and band convolutions
of HConvGLU, the Kronecker factors and permutations of the Hadamard MLP and
the Sinkhorn lane mixing run as written there, while Light folds them into
dense matrices. Builds a tiny random checkpoint with the released file's
Flax names and layouts, a tiny SentencePiece-BPE blob and charset in a
.cact container, and writes under <testdata>/mirage-tiny/:

  config.json, mirage.safetensors, mirage.cact   the model directory
  ref.safetensors                                inputs and outputs
"""
import heapq
import json
import math
import os
import struct
import sys

import numpy as np
from safetensors.numpy import save_file

LANGUAGE_TAGS = 11
BOX_DIM = 64
DENSE_OUT = 10
MASK_RANK = 32
DENSE_BLOCKS = 3
MASK_BLOCKS = 2
READER_STAGES = [32, 64, 128]
READER_MIX = 5
READER_CLASSES = 307
COND_RANK = 8
ENGRAM_TAPS = 4
ENGRAM_DIL = 3
EPS = 1e-6
CANVAS = 512
LANGS = ["en", "es", "fr", "pt", "de", "it", "nl", "pl", "ru", "ar", "zh"]

CFG = dict(
    text=64, dim=32, kv_heads=2, qk_dim=4, v_dim=8, dec_layers=2, taps=3, lanes=4,
    sites=[1], orders=[2, 3], slots=16, hashes=2, rope=10000.0, canvas=512,
    stem=[4, 8, 8, 16, 32], body_layers=2, hconv_kernel=5, mix_kernel=3,
    attn_layers=2, attn_heads=2, attn_kv_heads=1, attn_qk_dim=4, attn_v_dim=8,
    enc_rope=10000.0, registers=2, pooled_slots=True, grn=True, neck=True,
    level_memory=True, conv_norm=True, max_tokens=64, buckets=[32, 64],
    form_share=0.1, trace_share=0.2, name_loss=0.5, seg_loss=0.0, detections=4,
    regions=2, reads=2, heat_alpha=0.5, head_grad=0.1, stride=8, dense_dim=8,
    reader_dim=16, reader_blocks=1, read_width=320, pad=0, eos=1, bos=2,
    dtype="float32",
)

rng = np.random.default_rng(20261210)


# --- weights -------------------------------------------------------------------


def manifest(c):
    t = {}
    d = c["dim"]

    def dw(k, ch):
        return [k, k, 1, ch]

    t["stem/w0"] = [3, 3, 3, c["stem"][0]]
    t["stem/norm_0/scale"] = [c["stem"][0]]
    for k in range(1, len(c["stem"])):
        ci, co = c["stem"][k - 1], c["stem"][k]
        t[f"stem/dw_{k}"] = dw(3, ci)
        t[f"stem/pw_{k}/kernel"] = [ci, co]
        t[f"stem/norm_{k}/scale"] = [co]

    def hconv(p):
        t[f"{p}/hconv_norm/scale"] = [d]
        for n in ["gate_conv", "value_conv", "out_conv"]:
            t[f"{p}/hconv/{n}"] = [d, c["hconv_kernel"]]
        t[f"{p}/hconv/gate_bias"] = [d]

    for i in range(c["body_layers"]):
        p = f"body_{i}"
        t[f"{p}/mix_norm/scale"] = [d]
        for n in ["value", "gate"]:
            t[f"{p}/mix/dw_{n}"] = dw(c["mix_kernel"], d)
            t[f"{p}/mix/b_{n}"] = [d]
        t[f"{p}/mix/dw_down"] = dw(c["mix_kernel"], d)
        hconv(p)
        t[f"{p}/grn/gamma"] = [d]
        t[f"{p}/grn/beta"] = [d]
    q, kv, v = c["attn_heads"] * c["attn_qk_dim"], c["attn_kv_heads"] * c["attn_qk_dim"], c["attn_kv_heads"] * c["attn_v_dim"]
    g = c["attn_heads"] * c["attn_v_dim"]
    for i in range(c["attn_layers"]):
        p = f"top_{i}"
        t[f"{p}/attn_norm/scale"] = [d]
        t[f"{p}/self_attn/q_proj/kernel"] = [d, q]
        t[f"{p}/self_attn/k_proj/kernel"] = [d, kv]
        t[f"{p}/self_attn/v_proj/kernel"] = [d, v]
        t[f"{p}/self_attn/gate_proj/kernel"] = [d, g]
        t[f"{p}/self_attn/out_proj/kernel"] = [g, d]
        t[f"{p}/self_attn/q_norm/scale"] = [c["attn_qk_dim"]]
        t[f"{p}/self_attn/k_norm/scale"] = [c["attn_qk_dim"]]
        t[f"{p}/post_attn_norm/scale"] = [d]
        t[f"{p}/attn_gate"] = [1]
        hconv(p)
    t["enc_norm/scale"] = [d]
    t["registers"] = [c["registers"], d]
    for i in range(c["attn_layers"]):
        t[f"level_norm_{i}/scale"] = [d]
    t["level_gates"] = [c["attn_layers"], d]
    dd = c["dense_dim"]
    fine = int(math.log2(c["stride"])) - 1
    edge, mid = fine - 1, fine + 1
    t["dense/coarse/kernel"] = [d, dd]
    t["dense/fine/kernel"] = [c["stem"][fine], dd]
    t["dense/mid/kernel"] = [c["stem"][mid], dd]
    t["dense/neck_norm/scale"] = [dd]
    t["dense/neck_dw"] = dw(3, dd)
    t["dense/neck_pw/kernel"] = [dd, dd]

    def trunk(norm, dwn, pw, n):
        for i in range(n):
            t[f"dense/{norm}_{i}/scale"] = [dd]
            t[f"dense/{dwn}_{i}"] = dw(3, dd)
            t[f"dense/{pw}_{i}/kernel"] = [dd, dd]

    trunk("block_norm", "dw", "pw", DENSE_BLOCKS)
    t["dense/final_norm/scale"] = [dd]
    t["dense/out/kernel"] = [dd, DENSE_OUT]
    t["dense/bias"] = [DENSE_OUT]
    t["dense/edge/kernel"] = [c["stem"][edge], dd]
    trunk("proto_norm", "proto_dw", "proto_pw", MASK_BLOCKS)
    t["dense/proto_final_norm/scale"] = [dd]
    t["dense/protos/kernel"] = [dd, MASK_RANK]
    trunk("coef_norm", "coef_dw", "coef_pw", MASK_BLOCKS)
    t["dense/coef_final_norm/scale"] = [dd]
    t["dense/coef/kernel"] = [dd, MASK_RANK]
    t["slot_proj/kernel"] = [dd + BOX_DIM, d]
    t["slot_norm/scale"] = [d]
    t["slot_pool/kernel"] = [d, d]
    widths = READER_STAGES + [c["reader_dim"]]
    t["reader/w0"] = [3, 3, 3, widths[0]]
    for k, w in enumerate(widths):
        t[f"reader/stage_norm_{k}/scale"] = [w]
    for k in range(3):
        t[f"reader/dw_{k}"] = dw(3, widths[k])
        t[f"reader/pw_{k}/kernel"] = [widths[k], widths[k + 1]]
    r = c["reader_dim"]
    for i in range(c["reader_blocks"]):
        t[f"reader/norm_{i}/scale"] = [r]
        t[f"reader/mix_{i}"] = [1, READER_MIX, 1, r]
        t[f"reader/up_{i}/kernel"] = [r, 2 * r]
        t[f"reader/down_{i}/kernel"] = [r, r]
    t["reader/final_norm/scale"] = [r]
    t["reader/out/kernel"] = [r, READER_CLASSES]
    t["reader/out/bias"] = [READER_CLASSES]
    # decoder
    L, n = c["dec_layers"], c["lanes"]
    heads = d // c["v_dim"]
    qd, kd, vd = heads * c["qk_dim"], c["kv_heads"] * c["qk_dim"], c["kv_heads"] * c["v_dim"]
    width = heads * c["v_dim"]
    hn = 1 << (d - 1).bit_length()
    qq = int(math.log2(hn))
    fa, fb = 1 << (qq // 2), 1 << (qq - qq // 2)
    rows = c["text"] + LANGUAGE_TAGS + c["detections"] + c["regions"]
    t["embedding/embedding"] = [rows, d]
    t["pe_gate"] = [1]
    b = "stack/layers/block/"
    blk = {
        "ZCRMSNorm_0/scale": [d], "self_attn/q_proj/kernel": [d, qd], "self_attn/k_proj/kernel": [d, kd],
        "self_attn/v_proj/kernel": [d, vd], "self_attn/q_taps": [c["taps"], qd], "self_attn/k_taps": [c["taps"], kd],
        "self_attn/v_taps": [c["taps"], vd], "self_attn/q_norm/scale": [c["qk_dim"]], "self_attn/k_norm/scale": [c["qk_dim"]],
        "self_attn/gate_proj/kernel": [d, width], "self_attn/out_proj/kernel": [width, d], "post_attn_norm/scale": [d],
        "attn_gate": [], "cross_gate": [], "pre_hada_norm/scale": [d],
        "hadamard_mlp/cond_v": [d, COND_RANK], "hadamard_mlp/cond_u": [COND_RANK, hn],
        "cross_norm/scale": [d], "cross_attn/q_proj/kernel": [d, qd], "cross_attn/k_proj/kernel": [d, qd],
        "cross_attn/v_proj/kernel": [d, width], "cross_attn/gate_proj/kernel": [d, width], "cross_attn/out_proj/kernel": [width, d],
        "cross_attn/q_norm/scale": [c["qk_dim"]], "cross_attn/k_norm/scale": [c["qk_dim"]], "post_cross_norm/scale": [d],
    }
    for nm in ["d1", "d2", "b2", "d3", "d4"]:
        blk[f"hadamard_mlp/{nm}"] = [hn]
    for s in [1, 2, 3]:
        blk[f"hadamard_mlp/w{s}a"] = [fa, fa]
        blk[f"hadamard_mlp/w{s}b"] = [fb, fb]
    for k, v in blk.items():
        t[b + k] = [L] + v
    t["stack/final_norm/scale"] = [d]
    for nm in ["a_pre", "a_post", "a_res"]:
        t[f"stack/mhc_{nm}"] = [L]
    t["stack/mhc_b_pre"] = [L, n]
    t["stack/mhc_b_post"] = [L, n]
    t["stack/mhc_b_res"] = [L, n, n]
    t["stack/mhc_phi_pre"] = [L, n * d, n]
    t["stack/mhc_phi_post"] = [L, n * d, n]
    t["stack/mhc_phi_res"] = [L, n * d, n * n]
    tables = len(c["orders"]) * c["hashes"]
    for i in range(len(c["sites"])):
        t[f"engrams_{i}/embedding"] = [tables, c["slots"], d // tables]
        t[f"engrams_{i}/key_proj/kernel"] = [d, d]
        t[f"engrams_{i}/value_proj/kernel"] = [d, d]
        t[f"engrams_{i}/taps"] = [ENGRAM_TAPS, d]
    # a training-only tensor the loader must ignore
    t["name_head/kernel"] = [d, d]
    return t


def random_weights(c):
    w = {}
    for name, shape in manifest(c).items():
        last = name.split("/")[-1]
        if last in ("scale", "gamma", "beta", "gate_bias", "bias") or name.endswith(("b_value", "b_gate", "pe_gate", "attn_gate", "cross_gate")) or "mhc_a_" in name or "mhc_b_" in name:
            a = rng.normal(0, 0.3, shape)
        elif name.endswith(("d1", "d2", "d3", "d4", "b2")):
            a = 1 + rng.normal(0, 0.3, shape) if not name.endswith("b2") else rng.normal(0, 0.3, shape)
        elif name == "embedding/embedding":
            a = rng.normal(0, 0.03, shape)
        elif name in ("registers",) or "embedding" in name or "level_gates" in name or "taps" in name:
            a = rng.normal(0, 0.5, shape)
        elif "_conv" in name:
            a = rng.normal(0, 0.5, shape)
        else:
            fan = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
            if name.startswith("stack/") and len(shape) == 3 and "kernel" in name:
                fan = shape[1]
            if name.startswith("stack/mhc_phi"):
                fan = shape[1]
            if "hadamard_mlp/w" in name:
                fan = shape[-1]
            if name.startswith(("stem/dw", "reader/dw", "reader/mix", "dense/")) and len(shape) == 4 and shape[2] == 1:
                fan = shape[0] * shape[1]
            a = rng.normal(0, 1.0 / math.sqrt(max(fan, 1)), shape)
        w[name] = np.asarray(a, dtype=np.float32)
    # A strong first-row bias so the object and text heads find peaks.
    w["dense/bias"][[0, 1]] = 0.5
    return w


# --- ops (row-major, channel-last, float64) -------------------------------------


def zc(x, s):
    d = s.shape[0]
    r = x.reshape(-1, d)
    inv = 1 / np.sqrt((r * r).mean(-1, keepdims=True) + EPS)
    return (r * (1 + s) * inv).reshape(x.shape)


def rms_unit(x, d):
    r = x.reshape(-1, d)
    return (r / np.sqrt((r * r).mean(-1, keepdims=True) + EPS)).reshape(x.shape)


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def out_len(n, k, s):
    return (n + 2 * (k // 2) - k) // s + 1


def depthwise(x, kernel, kh, kw, sy, sx):
    h, w, c = x.shape
    k = kernel.reshape(kh, kw, c)
    ho, wo = out_len(h, kh, sy), out_len(w, kw, sx)
    ph, pw = kh // 2, kw // 2
    p = np.zeros((h + 2 * ph + sy * 2, w + 2 * pw + sx * 2, c))
    p[ph:ph + h, pw:pw + w] = x
    y = np.zeros((ho, wo, c))
    for ky in range(kh):
        for kx in range(kw):
            y += p[ky:ky + sy * ho:sy, kx:kx + sx * wo:sx][:ho, :wo] * k[ky, kx]
    return y


def conv_dense(x, kernel, cout, sy, sx):
    h, w, c = x.shape
    k = kernel.reshape(3, 3, c, cout)
    ho, wo = out_len(h, 3, sy), out_len(w, 3, sx)
    p = np.zeros((h + 2 + sy * 2, w + 2 + sx * 2, c))
    p[1:1 + h, 1:1 + w] = x
    y = np.zeros((ho, wo, cout))
    for ky in range(3):
        for kx in range(3):
            y += p[ky:ky + sy * ho:sy, kx:kx + sx * wo:sx][:ho, :wo] @ k[ky, kx]
    return y


def upsample2(x):
    return x.repeat(2, 0).repeat(2, 1)


def valid_cells(h, w, size):
    stride = 512 // size
    rows, cols = -(-h // stride), -(-w // stride)
    m = np.zeros((size, size), bool)
    m[:rows, :cols] = True
    return m.reshape(-1)


def walsh(x, n):
    x = x.reshape(-1, n).copy()
    width = 1
    while width < n:
        out = np.empty_like(x)
        for b0 in range(0, n, 2 * width):
            left = x[:, b0:b0 + width]
            right = x[:, b0 + width:b0 + 2 * width].copy()
            right[:, 1::2] *= -1
            out[:, b0:b0 + 2 * width:2] = left + right
            out[:, b0 + 1:b0 + 2 * width:2] = left - right
        x = out
        width *= 2
    return x / math.sqrt(n)


def band(u, n, w, k):
    r = k // 2
    u = u.reshape(-1, n)
    p = np.zeros((u.shape[0], n + 2 * r))
    p[:, r:r + n] = u
    y = np.zeros_like(u)
    for t in range(k):
        y += p[:, t:t + n] * w[:, t]
    return y


def hconv(W, pre, x, n, k):
    u = walsh(zc(x, W[f"{pre}/hconv_norm/scale"]), n)
    a = band(u, n, W[f"{pre}/hconv/gate_conv"], k)
    v = band(u, n, W[f"{pre}/hconv/value_conv"], k)
    a = gelu_tanh(a + W[f"{pre}/hconv/gate_bias"]) * v
    return walsh(band(a, n, W[f"{pre}/hconv/out_conv"], k), n)


# --- vision ---------------------------------------------------------------------


def area_taps(n_out, n_in):
    scale = n_in / n_out
    out = []
    for o in range(n_out):
        a, b = o * scale, (o + 1) * scale
        first, last = math.floor(a), min(math.ceil(b), n_in)
        w = [max(min(b, i + 1) - max(a, i), 0.0) for i in range(first, last)]
        tot = sum(w)
        out.append((first, [v / tot for v in w]))
    return out


def bilinear_taps(n_out, n_in):
    scale = n_in / n_out
    out = []
    for o in range(n_out):
        x = min(max((o + 0.5) * scale - 0.5, 0.0), n_in - 1)
        i0 = math.floor(x)
        i1 = min(i0 + 1, n_in - 1)
        f = x - i0
        out.append((i0, [1.0]) if i1 == i0 else (i0, [1 - f, f]))
    return out


def resample(rgb, h, w, oh, ow, ty, tx):
    rows = np.zeros((oh, w, 3))
    for o, (first, ws) in enumerate(ty):
        for k, wt in enumerate(ws):
            rows[o] += wt * rgb[min(first + k, h - 1)].astype(np.float64)
    out = np.zeros((oh, ow, 3), np.uint8)
    for x, (first, ws) in enumerate(tx):
        v = sum(wt * rows[:, first + k] for k, wt in enumerate(ws))
        out[:, x] = np.clip(np.floor(v + 0.5), 0, 255).astype(np.uint8)
    return out


def letterbox(rgb):
    h, w = rgb.shape[:2]
    scale = min(CANVAS / w, CANVAS / h)

    def side(dim):
        t = scale * dim
        up = min(math.ceil(t / 32) * 32, CANVAS)
        if up < 1 or up / max(t, 1e-6) > 1.08:
            return max(math.floor(t / 32) * 32, 32)
        return up

    oh, ow = side(h), side(w)
    if ow < w or oh < h:
        return resample(rgb, h, w, oh, ow, area_taps(oh, h), area_taps(ow, w))
    return resample(rgb, h, w, oh, ow, bilinear_taps(oh, h), bilinear_taps(ow, w))


def rope_axial(t, heads, hd, live, grid, base):
    pairs = hd // 2
    per = pairs // 2
    freq = np.array([base ** (-(j) / per) for j in range(per)], np.float32).astype(np.float64)
    out = t.copy()
    for r, cell in enumerate(live):
        cy, cx = cell // grid, cell % grid
        for h in range(heads):
            v = out[r, h * hd:(h + 1) * hd].copy()
            for j in range(pairs):
                pos = cy if j < per else cx
                ang = np.float32(np.float32(pos) * np.float32(freq[j % per]))
                s, co = math.sin(ang), math.cos(ang)
                a, b = v[j], v[j + pairs]
                out[r, h * hd + j] = a * co - b * s
                out[r, h * hd + j + pairs] = b * co + a * s
    return out


def encoder(W, c, canvas, h, w):
    st = c["stem"]
    stages = []
    x = conv_dense(canvas, W["stem/w0"], st[0], 2, 2)
    for k in range(len(st)):
        if k > 0:
            x = depthwise(x, W[f"stem/dw_{k}"], 3, 3, 2, 2)
            x = x @ W[f"stem/pw_{k}/kernel"]
        x = silu(zc(x, W[f"stem/norm_{k}/scale"]))
        m = valid_cells(h, w, x.shape[0]).reshape(x.shape[0], x.shape[1], 1)
        x = x * m
        stages.append(x.copy())
    grid, d = x.shape[0], c["dim"]
    valid = valid_cells(h, w, grid)
    x = x.reshape(-1, d)
    mk = c["mix_kernel"]
    for i in range(c["body_layers"]):
        p = f"body_{i}"
        hh = zc(x, W[f"{p}/mix_norm/scale"]) * valid[:, None]
        hm = hh.reshape(grid, grid, d)
        g = depthwise(hm, W[f"{p}/mix/dw_gate"], mk, mk, 1, 1).reshape(-1, d)
        v = depthwise(hm, W[f"{p}/mix/dw_value"], mk, mk, 1, 1).reshape(-1, d)
        g = silu(g + W[f"{p}/mix/b_gate"]) * (v + W[f"{p}/mix/b_value"])
        down = depthwise(g.reshape(grid, grid, d), W[f"{p}/mix/dw_down"], mk, mk, 1, 1).reshape(-1, d)
        x = x + down * valid[:, None]
        y = hconv(W, p, x, d, c["hconv_kernel"])
        energy = np.sqrt((y[valid] ** 2).sum(0) + EPS)
        mean = energy.mean()
        scale = W[f"{p}/grn/gamma"] * energy / (mean + EPS) + 1
        x = x + (y * scale + W[f"{p}/grn/beta"]) * valid[:, None]
    body = x.copy()
    live = np.nonzero(valid)[0]
    nv, regs = len(live), c["registers"]
    xt = np.concatenate([x[live], W["registers"].astype(np.float64)])
    tokens = nv + regs
    acc = np.zeros((nv, d))
    H, KV, QK, VH = c["attn_heads"], c["attn_kv_heads"], c["attn_qk_dim"], c["attn_v_dim"]
    for l in range(c["attn_layers"]):
        p = f"top_{l}"
        level = zc(xt[:nv], W[f"level_norm_{l}/scale"])
        acc = acc + W["level_gates"][l] * level
        hh = zc(xt, W[f"{p}/attn_norm/scale"])
        q = zc(hh @ W[f"{p}/self_attn/q_proj/kernel"], W[f"{p}/self_attn/q_norm/scale"])
        k = zc(hh @ W[f"{p}/self_attn/k_proj/kernel"], W[f"{p}/self_attn/k_norm/scale"])
        v = hh @ W[f"{p}/self_attn/v_proj/kernel"]
        q[:nv] = rope_axial(q[:nv], H, QK, live, grid, c["enc_rope"])
        k[:nv] = rope_axial(k[:nv], KV, QK, live, grid, c["enc_rope"])
        att = np.zeros((tokens, H * VH))
        group = H // KV
        for hd in range(H):
            kvh = hd // group
            s = q[:, hd * QK:(hd + 1) * QK] @ k[:, kvh * QK:(kvh + 1) * QK].T / math.sqrt(QK)
            att[:, hd * VH:(hd + 1) * VH] = softmax(s) @ v[:, kvh * VH:(kvh + 1) * VH]
        att = att * sigmoid(hh @ W[f"{p}/self_attn/gate_proj/kernel"])
        o = zc(att @ W[f"{p}/self_attn/out_proj/kernel"], W[f"{p}/post_attn_norm/scale"])
        x2 = xt + sigmoid(W[f"{p}/attn_gate"][0]) * o
        xt = hconv(W, p, x2, d, c["hconv_kernel"]) + x2
    encoded = zc(xt[:nv], W["enc_norm/scale"]) + acc
    e = np.zeros((grid * grid, d))
    e[live] = encoded
    top = np.zeros((grid * grid + regs, d))
    top[live] = xt[:nv]
    top[grid * grid:] = xt[nv:]
    return stages, body, top, e


def dense_levels(c):
    fine = int(math.log2(c["stride"])) - 1
    return fine - 1, fine, fine + 1


def dense_forward(W, c, stages, enc, h, w):
    dd = c["dense_dim"]
    edge, fine, mid = dense_levels(c)
    grid = int(math.isqrt(enc.shape[0]))
    coarse = (enc @ W["dense/coarse/kernel"]).reshape(grid, grid, dd)
    d32 = upsample2(coarse) + stages[mid] @ W["dense/mid/kernel"]
    v32 = valid_cells(h, w, d32.shape[0]).reshape(d32.shape[0], d32.shape[1], 1)
    d32 = d32 * v32
    n = silu(zc(d32, W["dense/neck_norm/scale"]))
    neck = depthwise(n, W["dense/neck_dw"], 3, 3, 1, 1) @ W["dense/neck_pw/kernel"]
    d32 = d32 + neck * v32
    d64 = upsample2(d32) + stages[fine] @ W["dense/fine/kernel"]
    for i in range(DENSE_BLOCKS):
        a = silu(zc(d64, W[f"dense/block_norm_{i}/scale"]))
        d64 = d64 + depthwise(a, W[f"dense/dw_{i}"], 3, 3, 1, 1) @ W[f"dense/pw_{i}/kernel"]
    v64 = valid_cells(h, w, d64.shape[0]).reshape(d64.shape[0], d64.shape[1], 1)
    head_in = silu(zc(d64, W["dense/final_norm/scale"])) * v64
    head = head_in @ W["dense/out/kernel"] + W["dense/bias"]
    return head_in, head


def branch(W, pre, out, y, h, w):
    v = valid_cells(h, w, y.shape[0]).reshape(y.shape[0], y.shape[1], 1)
    for i in range(MASK_BLOCKS):
        a = silu(zc(y, W[f"dense/{pre}_norm_{i}/scale"]))
        r = depthwise(a, W[f"dense/{pre}_dw_{i}"], 3, 3, 1, 1) @ W[f"dense/{pre}_pw_{i}/kernel"]
        y = (r + y) * v
    a = silu(zc(y, W[f"dense/{pre}_final_norm/scale"]))
    return a @ W[f"dense/{out}/kernel"]


def mask_maps(W, c, stages, head_in, h, w):
    edge, _, _ = dense_levels(c)
    u = upsample2(head_in) + stages[edge] @ W["dense/edge/kernel"]
    u = u * valid_cells(h, w, u.shape[0]).reshape(u.shape[0], u.shape[1], 1)
    protos = branch(W, "proto", "protos", u, h, w)
    cin = head_in * valid_cells(h, w, head_in.shape[0]).reshape(head_in.shape[0], head_in.shape[1], 1)
    coefs = branch(W, "coef", "coef", cin, h, w)
    return protos, coefs


def find_proposals(head, side, kind, thr, cap, valid):
    lc, wc, hc, dxc, dyc = [0, 2, 3, 6, 7] if kind == "object" else [1, 4, 5, 8, 9]
    head = head.astype(np.float32)
    prob = 1 / (1 + np.exp(-head[:, lc].astype(np.float32)))
    found = []

    def usable(y, x):
        return 0 <= y < side and 0 <= x < side and valid[y * side + x]

    for y in range(side):
        for x in range(side):
            if not usable(y, x):
                continue
            p = prob[y * side + x]
            peak = all(not usable(y + dy, x + dx) or prob[(y + dy) * side + x + dx] <= p for dy in (-1, 0, 1) for dx in (-1, 0, 1))
            if not (peak and p > thr):
                continue
            v = head[y * side + x]
            cx, cy = np.float32(x) + v[dxc], np.float32(y) + v[dyc]
            bw, bh = abs(v[wc]), abs(v[hc])
            s = np.float32(side)
            two = np.float32(2)
            b = [np.clip((cx - bw / two) / s, 0, 1), np.clip((cy - bh / two) / s, 0, 1), np.clip((cx + bw / two) / s, 0, 1), np.clip((cy + bh / two) / s, 0, 1)]
            found.append((float(p), y, x, [np.float32(v) for v in b]))
    found.sort(key=lambda f: -f[0])
    found = found[:cap]

    def key(f):
        b = f[3]
        return math.floor(16.0 * float(np.float32(b[1] + b[3])) / 2.0) * 10000.0 + float(np.float32(b[0] + b[2])) / 2.0 * 1000.0

    found.sort(key=key)
    return found


def sinusoid(pos, dim):
    half = dim // 2
    step = -math.log(1e4) / (half - 1)
    ang = [pos * math.exp(step * i) for i in range(half)]
    return [np.float32(math.sin(a)) for a in ang] + [np.float32(math.cos(a)) for a in ang]


def box_code(b):
    code = []
    for coord in b:
        ang = [float(coord) * math.pi * 2.0 ** k for k in range(BOX_DIM // 8)]
        code += [np.float32(math.sin(a)) for a in ang] + [np.float32(math.cos(a)) for a in ang]
    return code


def round3(b):
    return [np.float32(np.float32(round_half_away(float(np.float32(min(max(v, 0), 1)) * np.float32(1000)))) * np.float32(0.001)) for v in b]


def round_half_away(v):
    return math.floor(v + 0.5) if v >= 0 else -math.floor(-v + 0.5)


def memory(W, c, enc, valid, head_in, slots):
    d, g = c["dim"], int(math.isqrt(enc.shape[0]))
    side = c["canvas"] // c["stride"]
    cell_px = c["canvas"] // g
    gate = sigmoid(np.float64(W["pe_gate"][0]))
    rows = []
    for cell in range(g * g):
        if valid[cell]:
            pos = np.array(sinusoid(cell // g, d // 2) + sinusoid(cell % g, d // 2), np.float64)
            rows.append(enc[cell] + np.float32(gate) * pos)
    if not slots:
        return np.array(rows)
    hd = c["dense_dim"]
    hin = head_in.reshape(-1, hd)
    proj, pooled = [], []
    for bbox, _ in slots:
        b = round3(bbox)

        def cellf(lo, hi):
            return min(int(np.float32(side) * np.float32(lo + hi) / np.float32(2)), side - 1)

        cy, cx = cellf(b[1], b[3]), cellf(b[0], b[2])
        proj.append(np.concatenate([hin[cy * side + cx], np.array(box_code(b), np.float64)]))
        canvas = np.float32(g) * np.float32(cell_px)
        px = [np.float32(v) * canvas for v in b]
        picked = []
        for cc in range(g * g):
            ccx = np.float32(cc % g) * np.float32(cell_px) + np.float32(cell_px) / np.float32(2)
            ccy = np.float32(cc // g) * np.float32(cell_px) + np.float32(cell_px) / np.float32(2)
            if valid[cc] and px[0] <= ccx <= px[2] and px[1] <= ccy <= px[3]:
                picked.append(cc)
        if not picked:
            def cg(lo, hi):
                return min(int(np.float32(g) * np.float32(lo + hi) / np.float32(2)), g - 1)
            picked.append(cg(b[1], b[3]) * g + cg(b[0], b[2]))
        pooled.append(enc[picked].mean(0))
    u = np.array(proj) @ W["slot_proj/kernel"] + np.array(pooled) @ W["slot_pool/kernel"]
    m = zc(u, W["slot_norm/scale"])
    m = m + np.array([math.sqrt(d) * W["embedding/embedding"][tok].astype(np.float64) for _, tok in slots])
    return np.concatenate([np.array(rows), m])


def reader_forward(W, c, window):
    x = window.astype(np.float64) / 127.5 - 1
    x = silu(zc(conv_dense(x, W["reader/w0"], READER_STAGES[0], 2, 2), W["reader/stage_norm_0/scale"]))
    for i, (sy, sx) in enumerate([(2, 2), (2, 1), (2, 1)]):
        x = depthwise(x, W[f"reader/dw_{i}"], 3, 3, sy, sx) @ W[f"reader/pw_{i}/kernel"]
        x = silu(zc(x, W[f"reader/stage_norm_{i + 1}/scale"]))
    seq = x.mean(0)
    r = c["reader_dim"]
    for i in range(c["reader_blocks"]):
        n = zc(seq, W[f"reader/norm_{i}/scale"])
        hh = depthwise(n[None], W[f"reader/mix_{i}"], 1, READER_MIX, 1, 1)[0]
        uv = hh @ W[f"reader/up_{i}/kernel"]
        seq = seq + (uv[:, :r] * silu(uv[:, r:])) @ W[f"reader/down_{i}/kernel"]
    return zc(seq, W["reader/final_norm/scale"]) @ W["reader/out/kernel"] + W["reader/out/bias"]


def read_line(W, c, rgb, rect, charset):
    x0, y0, x1, y1 = rect
    crop = rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    width = max(int(round(48 * cw / ch)), 1)  # Python round is ties-to-even
    strip = resample(crop, ch, cw, 48, width, bilinear_taps(48, ch), bilinear_taps(width, cw))
    count = 1 if width <= 320 else -(-(width - 320) // 224) + 1
    text, prev = "", 0
    logits_all = []
    for j in range(count):
        x0w = j * 224
        win = np.full((48, 320, 3), 127, np.uint8)
        nn = min(max(width - x0w, 0), 320)
        win[:, :nn] = strip[:, x0w:x0w + nn]
        lg = reader_forward(W, c, win)
        logits_all.append(lg)
        lo = 0 if x0w == 0 else 12
        hi = -(-(width - x0w) // 4) if x0w + 320 >= width else 68
        for f in range(lo, min(hi, 80)):
            lab = int(np.argmax(lg[f]))
            if lab != 0 and lab != prev:
                text += charset[lab - 1]
            prev = lab
    return text, logits_all


# --- decoder --------------------------------------------------------------------


def mt_permutation(seed, n):
    return np.random.RandomState(seed).permutation(n)


ENGRAM_SEED = 0x9E3779B9
ENGRAM_PRIME = 0x01000193


def engram_index(c, tokens, t):
    out = []
    for oi, order in enumerate(c["orders"]):
        for hh in range(c["hashes"]):
            acc = (ENGRAM_SEED * (oi * c["hashes"] + hh + 1)) & 0xFFFFFFFF
            for j in range(order):
                tok = tokens[t - j] if t >= j else 0
                acc = ((acc ^ tok) * ENGRAM_PRIME) & 0xFFFFFFFF
            acc ^= acc >> 15
            out.append(acc % c["slots"])
    return out


class Decoder:
    def __init__(self, W, c):
        self.W, self.c = W, c
        d = c["dim"]
        self.d, self.n = d, c["lanes"]
        self.heads = d // c["v_dim"]
        self.hn = 1 << (d - 1).bit_length()
        q = int(math.log2(self.hn))
        self.fa, self.fb = 1 << (q // 2), 1 << (q - q // 2)
        self.perms = (mt_permutation(11, self.hn), mt_permutation(13, self.hn))

    def L(self, name, l):
        return self.W["stack/layers/block/" + name][l].astype(np.float64)

    def new_state(self):
        c = self.c
        return dict(tokens=[], k=[None] * c["dec_layers"], v=[None] * c["dec_layers"], raw=[[None] * 3 for _ in range(c["dec_layers"])],
                    engram=[np.zeros((0, self.d)) for _ in c["sites"]])

    def clone(self, st):
        return dict(tokens=list(st["tokens"]), k=list(st["k"]), v=list(st["v"]), raw=[list(r) for r in st["raw"]], engram=list(st["engram"]))

    def cross(self, mem):
        c = self.c
        ks, vs = [], []
        for l in range(c["dec_layers"]):
            ks.append(zc(mem @ self.L("cross_attn/k_proj/kernel", l), self.L("cross_attn/k_norm/scale", l)))
            vs.append(mem @ self.L("cross_attn/v_proj/kernel", l))
        return ks, vs

    def rope(self, x, heads, p0):
        hd = self.c["qk_dim"]
        half = hd // 2
        freq = np.array([1 / np.float32(self.c["rope"]) ** np.float32(2 * i / hd) for i in range(half)], np.float32)
        out = x.copy()
        for r in range(x.shape[0]):
            pos = np.float32(p0 + r)
            for h in range(heads):
                for i in range(half):
                    ang = np.float32(pos * freq[i])
                    s, co = math.sin(ang), math.cos(ang)
                    a, b = x[r, h * hd + i], x[r, h * hd + i + half]
                    out[r, h * hd + i] = a * co - b * s
                    out[r, h * hd + i + half] = b * co + a * s
        return out

    def kron(self, z, a, b):
        fa, fb = self.fa, self.fb
        zz = z.reshape(-1, fa, fb)
        tmp = zz @ b
        return np.einsum("ik,ril->rkl", a, tmp).reshape(z.shape)

    def mlp(self, x, l):
        n = self.hn
        p = lambda nm: self.L("hadamard_mlp/" + nm, l)
        probs = softmax(x @ p("cond_v"))
        z = x * p("d1")
        z = self.kron(z, p("w1a"), p("w1b"))[:, self.perms[0]]
        cond = 1 + probs @ p("cond_u")
        z = silu(p("d2") * cond * z + p("b2"))
        z = self.kron(z, p("w2a"), p("w2b"))[:, self.perms[1]]
        z = z * p("d3")
        z = self.kron(z, p("w3a"), p("w3b"))
        return z * p("d4")

    def taps(self, raw, prev, taps, t):
        full = raw if prev is None else np.concatenate([prev, raw])
        hist = 0 if prev is None else prev.shape[0]
        out = np.zeros_like(raw)
        for r in range(t):
            for j in range(taps.shape[0]):
                idx = hist + r - j
                if idx >= 0:
                    out[r] += taps[j] * full[idx]
        return out, full[-2:]

    def engram(self, st, s, p0, t):
        c, d = self.c, self.d
        tables = len(c["orders"]) * c["hashes"]
        sub = d // tables
        tab = self.W[f"engrams_{s}/embedding"].astype(np.float64)
        g = np.zeros((t, d))
        for r in range(t):
            pos = p0 + r
            idx = engram_index(c, st["tokens"], pos)
            for ti, slot in enumerate(idx):
                if pos + 1 >= c["orders"][ti // c["hashes"]]:
                    g[r, ti * sub:(ti + 1) * sub] = tab[ti, slot]
        key = g @ self.W[f"engrams_{s}/key_proj/kernel"]
        val = g @ self.W[f"engrams_{s}/value_proj/kernel"]
        hist = st["engram"][s]
        full = np.concatenate([hist, val])
        hrows = hist.shape[0]
        taps = self.W[f"engrams_{s}/taps"]
        conv = np.zeros((t, d))
        for r in range(t):
            for j in range(ENGRAM_TAPS):
                idx = hrows + r - j * ENGRAM_DIL
                if idx >= 0 and (p0 + r) - j * ENGRAM_DIL >= 0:
                    conv[r] += taps[j] * full[idx]
        st["engram"][s] = full[-ENGRAM_DIL * (ENGRAM_TAPS - 1):]
        return key, conv

    def block(self, l, st, cross, u, eng, p0, t):
        c, d = self.c, self.d
        y = u.copy()
        if eng is not None:
            key, val = eng
            ny, nk = rms_unit(y, d), rms_unit(key, d)
            alpha = sigmoid((ny * nk).sum(-1, keepdims=True) / math.sqrt(d))
            y = y + alpha * val
        skip = y
        h = zc(y, self.L("ZCRMSNorm_0/scale", l))
        heads, kvh, hd, vh = self.heads, c["kv_heads"], c["qk_dim"], c["v_dim"]
        raws = [h @ self.L("self_attn/q_proj/kernel", l), h @ self.L("self_attn/k_proj/kernel", l), h @ self.L("self_attn/v_proj/kernel", l)]
        names = ["q_taps", "k_taps", "v_taps"]
        conv = []
        for i in range(3):
            o, keep = self.taps(raws[i], st["raw"][l][i], self.L("self_attn/" + names[i], l), t)
            conv.append(o)
            st["raw"][l][i] = keep
        q = zc(conv[0], self.L("self_attn/q_norm/scale", l))
        k = zc(conv[1], self.L("self_attn/k_norm/scale", l))
        v = conv[2]
        q, k = self.rope(q, heads, p0), self.rope(k, kvh, p0)
        st["k"][l] = k if st["k"][l] is None else np.concatenate([st["k"][l], k])
        st["v"][l] = v if st["v"][l] is None else np.concatenate([st["v"][l], v])
        K, V = st["k"][l], st["v"][l]
        group = heads // kvh
        att = np.zeros((t, heads * vh))
        for r in range(t):
            vis = p0 + r + 1
            for hh in range(heads):
                g = hh // group
                s = K[:vis, g * hd:(g + 1) * hd] @ q[r, hh * hd:(hh + 1) * hd] / math.sqrt(hd)
                att[r, hh * vh:(hh + 1) * vh] = softmax(s) @ V[:vis, g * vh:(g + 1) * vh]
        o = (att * sigmoid(h @ self.L("self_attn/gate_proj/kernel", l))) @ self.L("self_attn/out_proj/kernel", l)
        y = skip + sigmoid(self.W["stack/layers/block/attn_gate"][l]) * zc(o, self.L("post_attn_norm/scale", l))
        skip = y
        h = zc(y, self.L("cross_norm/scale", l))
        q = zc(h @ self.L("cross_attn/q_proj/kernel", l), self.L("cross_attn/q_norm/scale", l))
        K, V = cross[0][l], cross[1][l]
        att = np.zeros((t, heads * vh))
        for hh in range(heads):
            s = q[:, hh * hd:(hh + 1) * hd] @ K[:, hh * hd:(hh + 1) * hd].T / math.sqrt(hd)
            att[:, hh * vh:(hh + 1) * vh] = softmax(s) @ V[:, hh * vh:(hh + 1) * vh]
        o = (att * sigmoid(h @ self.L("cross_attn/gate_proj/kernel", l))) @ self.L("cross_attn/out_proj/kernel", l)
        y = skip + sigmoid(self.W["stack/layers/block/cross_gate"][l]) * zc(o, self.L("post_cross_norm/scale", l))
        return y + self.mlp(zc(y, self.L("pre_hada_norm/scale", l)), l)

    def forward(self, st, cross, tokens, last):
        c, d, n = self.c, self.d, self.n
        t = len(tokens)
        p0 = len(st["tokens"])
        st["tokens"] = st["tokens"] + list(tokens)
        E = self.W["embedding/embedding"].astype(np.float64)
        x = E[tokens] * np.float32(math.sqrt(d))
        engs = [self.engram(st, s, p0, t) for s in range(len(c["sites"]))]
        lanes = np.repeat(x[:, None, :], n, 1)
        for l in range(c["dec_layers"]):
            nx = rms_unit(lanes.reshape(t, n * d), n * d)
            lane_id = l % n
            phi = lambda nm: self.W[f"stack/mhc_phi_{nm}"][l].astype(np.float64)
            pre, post, res = nx @ phi("pre"), nx @ phi("post"), nx @ phi("res")
            a = [self.W[f"stack/mhc_a_{nm}"][l] for nm in ("pre", "post", "res")]
            one = (np.arange(n) == lane_id).astype(np.float64)
            hpre = sigmoid(a[0] * pre + self.W["stack/mhc_b_pre"][l] + (8 * one - 4))
            u = np.einsum("tj,tjd->td", hpre, lanes)
            site = c["sites"].index(l) if l in c["sites"] else None
            y = self.block(l, st, cross, u, engs[site] if site is not None else None, p0, t)
            hpost = 2 * sigmoid(a[1] * post + self.W["stack/mhc_b_post"][l] + (-4 * (1 - one)))
            logits = a[2] * res.reshape(t, n, n) + self.W["stack/mhc_b_res"][l]
            for _ in range(20):
                logits = logits - logsumexp(logits, 2)[:, :, None]
                logits = logits - logsumexp(logits, 1)[:, None, :]
            hres = np.exp(logits)
            lanes = np.einsum("tij,tjd->tid", hres, lanes) + hpost[:, :, None] * (y - u)[:, None, :]
        first = t - 1 if last else 0
        mean = lanes[first:].mean(1)
        normed = zc(mean, self.W["stack/final_norm/scale"])
        return normed @ E.T


def logsumexp(x, axis):
    m = x.max(axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis, keepdims=True))).squeeze(axis)


# --- tokenizer ------------------------------------------------------------------

SPACE = "▁"


class Tokenizer:
    def __init__(self, pieces, scores, types, pad, eos, bos, unk, dummy):
        self.pieces, self.scores, self.types = pieces, scores, types
        self.ids = {p: i for i, p in enumerate(pieces)}
        self.eos, self.unk, self.dummy = eos, unk, dummy
        self.markers = sorted([i for i, t in enumerate(types) if t == 3], key=lambda i: -len(pieces[i]))
        self.blob_header = (pad, eos, bos, unk)

    def blob(self):
        out = struct.pack("<IIIIIBBxx", len(self.pieces), *self.blob_header, 1 if self.dummy else 0, 0)
        for p, s, t in zip(self.pieces, self.scores, self.types):
            b = p.encode()
            out += struct.pack("<fBH", s, t, len(b)) + b
        return out

    def encode(self, text):
        if not text:
            return []
        marked = (SPACE if self.dummy else "") + text.replace(" ", SPACE)
        out, seg, i = [], 0, 0
        while i < len(marked):
            m = next((m for m in self.markers if marked.startswith(self.pieces[m], i)), None)
            if m is not None:
                self.merge(marked[seg:i], out)
                out.append(m)
                i += len(self.pieces[m])
                seg = i
            else:
                i += 1
        self.merge(marked[seg:], out)
        return out

    def merge(self, seg, out):
        if not seg:
            return
        syms = [[i, i + 1, i - 1, i + 1 if i + 1 < len(seg) else -1, True] for i in range(len(seg))]
        heap = []

        def cand(l, r):
            j = seg[syms[l][0]:syms[r][1]]
            if j in self.ids:
                heapq.heappush(heap, (-self.scores[self.ids[j]], l, r, syms[l][1], syms[r][1]))

        for i in range(len(seg) - 1):
            cand(i, i + 1)
        while heap:
            _, l, r, le, re = heapq.heappop(heap)
            if not (syms[l][4] and syms[r][4] and syms[l][3] == r and syms[l][1] == le and syms[r][1] == re):
                continue
            syms[l][1] = syms[r][1]
            syms[r][4] = False
            nx = syms[r][3]
            syms[l][3] = nx
            if nx != -1:
                syms[nx][2] = l
            pv = syms[l][2]
            if pv != -1:
                cand(pv, l)
            if nx != -1:
                cand(l, nx)
        i = 0
        while i != -1:
            p = seg[syms[i][0]:syms[i][1]]
            out.append(self.ids.get(p, self.unk))
            i = syms[i][3]

    def decode(self, ids):
        s = "".join(self.pieces[i] for i in ids if self.types[i] in (0, 3)).replace(SPACE, " ")
        return s[1:] if self.dummy and s.startswith(" ") else s


def tiny_tokenizer(text):
    pieces = ["<pad>", "</s>", "<s>", "<unk>", "<think>", "</think>"]
    types = [2, 2, 2, 1, 3, 3]
    base = [SPACE] + list("abcdefghijklmnopqrstuvwxyz0123456789=|-;?#$.*\n")
    merges = [SPACE + "a", "ab", "yz", SPACE + "x", "xy", "12", "..", "a="]
    for p in base + merges:
        if len(pieces) < text:
            pieces.append(p)
            types.append(0)
    k = 0
    while len(pieces) < text:
        pieces.append(f"zq{k}")
        types.append(0)
        k += 1
    for lg in LANGS:
        pieces.append(f"<|{lg}|>")
        types.append(3)
    scores = [0.0] * len(pieces)
    for i, p in enumerate(pieces):
        if types[i] == 0 and len(p) > 1:
            scores[i] = -float(i) / 10
        elif types[i] == 0:
            scores[i] = -100.0
    return Tokenizer(pieces, scores, types, 0, 1, 2, 3, True)


def render(tok, tokens, object_slots):
    vocab = len(tok.pieces)
    out, run = "", []
    for t in tokens:
        if t < vocab:
            run.append(t)
        else:
            out += tok.decode(run)
            run = []
            k = t - vocab
            out += str(k if k < object_slots else k - object_slots)
    return out + tok.decode(run)


# --- forms ----------------------------------------------------------------------


def log_softmax(x):
    m = x.max()
    return x - (m + math.log(np.exp(x - m).sum()))


def extract(dec, cross, tok, prompt, fields, max_tokens):
    st = dec.new_state()
    spec = []
    for name, kind, arg in fields:
        if kind == "choice":
            spec.append(f"{name}={'|'.join(arg)};")
        elif kind == "count":
            spec.append(f"{name}#{arg[0]}..{arg[1]}")
        else:
            spec.append(f"{name}${arg}")
    dec.forward(st, cross, prompt + tok.encode("? " + " ".join(spec) + "\n"), True)
    newline = tok.encode("\n")
    answers = []
    for i, (name, kind, arg) in enumerate(fields):
        term = [tok.eos] if i + 1 == len(fields) else newline
        logits = dec.forward(st, cross, tok.encode(f"{name}="), True)[-1]
        if kind == "text":
            out, prob = [], 1.0
            done = False
            for _ in range(max(min(arg, max_tokens), 1)):
                lp = log_softmax(logits)
                nxt = int(np.argmax(lp))
                prob *= math.exp(lp[nxt])
                if term[0] == nxt:
                    dec.forward(st, cross, term, True)
                    done = True
                    break
                out.append(nxt)
                logits = dec.forward(st, cross, [nxt], True)[-1]
            if not done:
                dec.forward(st, cross, term, True)
            answers.append((name, tok.decode(out), prob))
            continue
        labels = list(arg) + ["-"] if kind == "choice" else [str(v) for v in range(arg[0], arg[1] + 1)]
        first = log_softmax(logits)
        scores = []
        for lab in labels:
            seq = tok.encode(lab) + term
            s = first[seq[0]]
            if len(seq) > 1:
                rows = dec.forward(dec.clone(st), cross, seq[:-1], False)
                for t, row in enumerate(rows):
                    s += log_softmax(row)[seq[t + 1]]
            scores.append(s)
        scores = np.array(scores)
        e = np.exp(scores - scores.max())
        probs = e / e.sum()
        best = int(np.argmax(probs))
        dec.forward(st, cross, tok.encode(labels[best]) + term, True)
        answers.append((name, labels[best], probs))
    return answers


# --- container ------------------------------------------------------------------


def cact(entries):
    """entries: list of (dtype, shape, bytes); dtype 2 = fp32, 4 = raw."""
    header = [0] * 48
    header[0] = 0x05E12A84
    header[1] = len(entries)
    header[2] = 28
    head = struct.pack("<48I", *header) + struct.pack("<f", 0.0) + struct.pack("<28f", *([0.0] * 28))
    start = len(head) + 44 * len(entries)
    off = (start + 63) // 64 * 64
    recs, blobs = b"", b""
    pos = off
    for dt, shape, data in entries:
        dims = list(shape) + [0] * (4 - len(shape))
        recs += struct.pack("<BBxx4IQQII", dt, len(shape), *dims, pos, len(data), 0, 0)
        pad = (len(data) + 63) // 64 * 64 - len(data)
        blobs += data + b"\0" * pad
        pos += len(data) + pad
    return head + recs + b"\0" * (off - start) + blobs


def pattern(h, w, seed):
    """A deterministic test image (Light builds the same one)."""
    y, x, c = np.meshgrid(np.arange(h), np.arange(w), np.arange(3), indexing="ij")
    img = ((x * (7 + seed) + y * 13 + c * 50 + (x * y) % (29 + seed)) % 256).astype(np.uint8)
    if seed == 1:
        img[40:120, 60:200] = [250, 30, 30]
    return img


# --- main -----------------------------------------------------------------------


def main():
    root = os.path.join(sys.argv[1], "mirage-tiny")
    os.makedirs(root, exist_ok=True)
    c = CFG
    W = random_weights(c)
    tok = tiny_tokenizer(c["text"])
    charset = [chr(0x41 + (i % 26)) if i < 200 else chr(0x3B1 + (i % 20)) for i in range(READER_CLASSES - 1)]
    save_file(W, os.path.join(root, "mirage.safetensors"))
    cfg = {"model_type": "mirage", "architecture": c, "training_step": 1, "source_checkpoint_sha256": "0" * 64,
           "cact_bits": 2, "cact_bits_map": {"embedding": 4, "mhc": 4, "default": 2}}
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    cs = np.array([ord(ch) for ch in charset], np.float32)
    with open(os.path.join(root, "mirage.cact"), "wb") as f:
        f.write(cact([(2, [4], np.ones(4, np.float32).tobytes()), (2, [len(cs)], cs.tobytes()), (4, [], tok.blob())]))

    W64 = {k: v.astype(np.float64) for k, v in W.items()}
    ref = {}
    # A 300 x 200 image (bilinear up to 512 x 352) and a 700 x 400 one (area down to 512 x 288).
    img = pattern(200, 300, 1)
    img[40:120, 60:200] = [250, 30, 30]
    big = pattern(120, 600, 2)
    ref["letterbox_big"] = letterbox(big)
    lb = letterbox(img)
    ref["letterbox_sample"] = lb[::7, ::5].copy()
    ref["letterbox_size"] = np.array(lb.shape[:2], np.int64)
    h, w = lb.shape[:2]
    canvas = np.zeros((CANVAS, CANVAS, 3))
    canvas[:h, :w] = lb.astype(np.float32) / np.float32(127.5) - np.float32(1)
    stages, body, top, enc = encoder(W64, c, canvas, h, w)
    for i, s in enumerate(stages):
        if i >= 3:
            ref[f"stage_{i}"] = s.reshape(-1, s.shape[-1])
    ref["body"], ref["top"], ref["encoder"] = body, top, enc
    head_in, head = dense_forward(W64, c, stages, enc, h, w)
    ref["head_in"], ref["head"] = head_in.reshape(-1, c["dense_dim"]), head.reshape(-1, DENSE_OUT)
    side = c["canvas"] // c["stride"]
    v64 = valid_cells(h, w, side)
    objs = find_proposals(head.reshape(-1, DENSE_OUT), side, "object", 0.3, c["detections"], v64)
    texts = find_proposals(head.reshape(-1, DENSE_OUT), side, "text", 0.3, c["regions"], v64)
    ref["objects"] = np.array([[p, y, x] + b for p, y, x, b in objs], np.float64).reshape(-1, 7)
    ref["texts"] = np.array([[p, y, x] + b for p, y, x, b in texts], np.float64).reshape(-1, 7)
    print(f"{len(objs)} objects, {len(texts)} text lines")
    protos, coefs = mask_maps(W64, c, stages, head_in, h, w)
    ref["protos_rows"] = protos.reshape(-1, MASK_RANK)[::97].copy()
    ref["coefs_rows"] = coefs.reshape(-1, MASK_RANK)[::61].copy()
    base = c["text"] + LANGUAGE_TAGS
    slots = [(b, base + k) for k, (_, _, _, b) in enumerate(objs)] + [(b, base + c["detections"] + j) for j, (_, _, _, b) in enumerate(texts)]
    grid = c["canvas"] >> len(c["stem"])
    mem = memory(W64, c, enc, valid_cells(h, w, grid), head_in, slots)
    ref["memory"] = mem
    # Reader: one window and a whole line read from the image.
    win = pattern(48, 320, 3)
    ref["reader_logits"] = reader_forward(W64, c, win)
    text, _ = read_line(W64, c, img, (20, 30, 290, 70), charset)
    ref["read_line"] = np.frombuffer(text.encode("utf-32-le"), np.uint32).copy() if text else np.zeros(0, np.uint32)
    long_img = pattern(40, 700, 4)
    text2, _ = read_line(W64, c, long_img, (0, 0, 700, 40), charset)
    ref["read_line_long"] = np.frombuffer(text2.encode("utf-32-le"), np.uint32).copy()
    print("read:", ascii(text), ascii(text2))

    dec = Decoder(W64, c)
    cross = dec.cross(mem)
    seq = [2, tok.ids["<|en|>"], 10, 11, 4, 20, base + 1, 33, 5, 7, 12]
    ref["dec_tokens"] = np.array(seq, np.int64)
    ref["dec_logits"] = dec.forward(dec.new_state(), cross, seq, False)
    # incremental: prompt of 3, then one at a time, last row only
    st = dec.new_state()
    rows = [dec.forward(st, cross, seq[:3], True)]
    for tkn in seq[3:]:
        rows.append(dec.forward(st, cross, [tkn], True))
    ref["dec_logits_inc"] = np.concatenate(rows)
    # greedy generation (guard off), banned absent references
    banned = list(range(base + len(objs), base + c["detections"])) + list(range(base + c["detections"] + len(texts), base + c["detections"] + c["regions"]))
    st = dec.new_state()
    logits = dec.forward(st, cross, [2, tok.ids["<|en|>"]], True)[-1]
    gen = []
    for _ in range(12):
        logits = logits.copy()
        logits[banned] = -np.inf
        nxt = int(np.argmax(logits))
        gen.append(nxt)
        if nxt == tok.eos:
            break
        logits = dec.forward(st, cross, [nxt], True)[-1]
    ref["gen_tokens"] = np.array(gen, np.int64)
    rendered = render(tok, gen, c["detections"])
    ref["gen_text"] = np.frombuffer(rendered.encode("utf-32-le"), np.uint32).copy() if rendered else np.zeros(0, np.uint32)
    print("generated:", gen, ascii(rendered))
    # tokenizer
    samples = ["hello world", "a=x|yz; n#0..2", "? <think>ab</think> xyz 12.5", "qué tal"]
    enc_ids = [tok.encode(s) for s in samples]
    ref["tok_lens"] = np.array([len(e) for e in enc_ids], np.int64)
    ref["tok_ids"] = np.array(sum(enc_ids, []), np.int64)
    # form extraction
    fields = [("a", "choice", ["x", "yz"]), ("n", "count", (0, 2)), ("t", "text", 3)]
    ans = extract(dec, cross, tok, [2, tok.ids["<|en|>"]], fields, 64)
    ref["form_a"] = ans[0][2]
    ref["form_n"] = ans[1][2]
    ref["form_t_prob"] = np.array([ans[2][2]])
    ref["form_t_text"] = np.frombuffer(ans[2][1].encode("utf-32-le"), np.uint32).copy() if ans[2][1] else np.zeros(0, np.uint32)
    print("form:", ascii([(a[0], a[1]) for a in ans]))
    # mask field of the first object
    if objs:
        b = round3(objs[0][3])
        cy = min(int(np.float32(64) * np.float32(b[1] + b[3]) / np.float32(2)), 63)
        cx = min(int(np.float32(64) * np.float32(b[0] + b[2]) / np.float32(2)), 63)
        coef = coefs.reshape(-1, MASK_RANK)[cy * 64 + cx]
        pr = protos.reshape(128, 128, MASK_RANK)
        cr = min(int(np.float32(128) * np.float32(b[1] + b[3]) / np.float32(2)), 127)
        cc = min(int(np.float32(128) * np.float32(b[0] + b[2]) / np.float32(2)), 127)
        field = np.zeros((128, 128))
        for r in range(128):
            y = (np.float32(r) + np.float32(0.5)) / np.float32(128)
            for cl in range(128):
                x = (np.float32(cl) + np.float32(0.5)) / np.float32(128)
                if (b[0] <= x <= b[2] and b[1] <= y <= b[3]) or (r == cr and cl == cc):
                    field[r, cl] = sigmoid(pr[r, cl] @ coef)
        ref["mask_field"] = field
    out = {}
    for k, v in ref.items():
        if v.dtype == np.float64:
            v = v.astype(np.float32)
        out[k] = np.ascontiguousarray(v)
    save_file(out, os.path.join(root, "ref.safetensors"))
    print("wrote", root)


if __name__ == "__main__":
    main()
