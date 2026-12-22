"""Tiny-weight reference for Light's Caramel-2 port.

Runs the release's own caramel.py (MLX; the Linux CPU build works) with
mx.bfloat16 mapped to float32, on a tiny random model written in the
release's file layout: config.json, model.safetensors (unfused q/k/v and
gate/up, feat_decoder.estimator.* names), vocoder.safetensors and
voices.safetensors. It drives CaramelEngine._patches for fixed text ids and
decodes the patches with CaramelVocoder, and writes to <out_dir>:
  ids.npy        the text ids (BOS ... AUDIO_START)
  noise.npy      the flow noise _patches drew (cap, 1, P, F)
  prefix.npy     lm_h and res_h after the prefill (2, hidden)
  steps.npy      the first patch after each flow step (steps - zero, P, F)
  preds.npy      every generated patch (n, P, F)
  wav.npy        the vocoder's samples for all patches
  case.json      voice, seed, steps, schedule

Usage: python -I ref_caramel.py <caramel.py> <out_dir>
"""

import importlib.util
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.bfloat16 = mx.float32  # the release casts to BF16 everywhere; compare in F32

spec = importlib.util.spec_from_file_location("caramel", sys.argv[1])
caramel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(caramel)
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

F, P, HD = 8, 4, 8
cfg = {
    "model": "caramel-2", "sample_rate": 48000, "patch_size": P, "feat_dim": F, "max_length": 1024,
    "fsq_dim": 12, "fsq_scale": 9,
    "backbone": {"vocab_size": 120, "hidden_size": 32, "intermediate_size": 48, "num_layers": 2, "num_heads": 4,
                 "num_kv_heads": 2, "head_dim": HD, "rms_eps": 1e-5, "rope_theta": 10000, "max_pos": 32768,
                 "rope_orig_max_pos": 32768,
                 "rope_short_factor": [1.0, 1.3, 2.1, 3.7], "rope_long_factor": [1.0, 1.5, 2.5, 4.0],
                 "residual_layers": 1, "residual_no_rope": True},
    "encoder": {"hidden_size": 24, "intermediate_size": 40, "num_layers": 2, "num_heads": 4, "head_dim": HD},
    "flow": {"hidden_size": 24, "intermediate_size": 40, "num_layers": 2, "num_heads": 4, "head_dim": HD},
    "vocoder_rates": [3, 2],
}
(out / "config.json").write_text(json.dumps(cfg, indent=1))


def rnd(*shape, s=0.2):
    return (rng.standard_normal(shape) * s).astype(np.float32)


b, e, fl = cfg["backbone"], cfg["encoder"], cfg["flow"]
W = {}


def stack(prefix, hidden, inter, layers, heads, kvh, vocab=0):
    if vocab:
        W[prefix + "embed_tokens.weight"] = rnd(vocab, hidden, s=1.0)
    for i in range(layers):
        p = f"{prefix}layers.{i}."
        W[p + "input_layernorm.weight"] = 1 + rnd(hidden, s=0.1)
        W[p + "post_attention_layernorm.weight"] = 1 + rnd(hidden, s=0.1)
        W[p + "self_attn.q_proj.weight"] = rnd(heads * HD, hidden)
        W[p + "self_attn.k_proj.weight"] = rnd(kvh * HD, hidden)
        W[p + "self_attn.v_proj.weight"] = rnd(kvh * HD, hidden)
        W[p + "self_attn.o_proj.weight"] = rnd(hidden, heads * HD)
        W[p + "mlp.gate_proj.weight"] = rnd(inter, hidden)
        W[p + "mlp.up_proj.weight"] = rnd(inter, hidden)
        W[p + "mlp.down_proj.weight"] = rnd(hidden, inter)
    W[prefix + "norm.weight"] = 1 + rnd(hidden, s=0.1)


def lin(name, i, o, bias=True):
    W[name + ".weight"] = rnd(o, i)
    if bias:
        W[name + ".bias"] = rnd(o, s=0.05)


kvh = b["num_kv_heads"]
stack("base_lm.", b["hidden_size"], b["intermediate_size"], b["num_layers"], b["num_heads"], kvh, b["vocab_size"])
stack("residual_lm.", b["hidden_size"], b["intermediate_size"], b["residual_layers"], b["num_heads"], kvh)
stack("feat_encoder.encoder.", e["hidden_size"], e["intermediate_size"], e["num_layers"], e["num_heads"], kvh)
stack("feat_decoder.estimator.decoder.", fl["hidden_size"], fl["intermediate_size"], fl["num_layers"], fl["num_heads"], kvh)
W["feat_encoder.special_token"] = rnd(1, 1, 1, e["hidden_size"], s=1.0)
lin("feat_encoder.in_proj", F, e["hidden_size"])
for n, i, o in [("cond_proj", F, fl["hidden_size"]), ("in_proj", F, fl["hidden_size"]), ("out_proj", fl["hidden_size"], F)]:
    lin("feat_decoder.estimator." + n, i, o)
for t in ("time_mlp", "delta_time_mlp"):
    lin(f"feat_decoder.estimator.{t}.linear_1", fl["hidden_size"], fl["hidden_size"])
    lin(f"feat_decoder.estimator.{t}.linear_2", fl["hidden_size"], fl["hidden_size"])
lin("fsq_layer.in_proj", b["hidden_size"], cfg["fsq_dim"])
lin("fsq_layer.out_proj", cfg["fsq_dim"], b["hidden_size"])
lin("enc_to_lm_proj", e["hidden_size"], b["hidden_size"])
lin("lm_to_dit_proj", b["hidden_size"], fl["hidden_size"])
lin("res_to_dit_proj", b["hidden_size"], fl["hidden_size"])
lin("fusion_concat_proj", 2 * b["hidden_size"], b["hidden_size"])
lin("stop_proj", b["hidden_size"], b["hidden_size"])
W["stop_head.weight"] = rnd(2, b["hidden_size"], s=1.0)
mx.save_safetensors(str(out / "model.safetensors"), {k: mx.array(v) for k, v in W.items()})

# Vocoder: F -> 16 channels, x3 to 8, x2 to 4, then one channel.
V = {"in0.w": rnd(F, 7, 1, s=0.4), "in0.b": rnd(F, s=0.05), "in1.w": rnd(16, 1, F, s=0.4), "in1.b": rnd(16, s=0.05)}
ch = 16
for bi, s in enumerate(cfg["vocoder_rates"]):
    o = ch // 2
    p = f"b{bi}."
    V[p + "sr_scale"] = 1 + rnd(1, 1, ch, s=0.1)
    V[p + "sr_bias"] = rnd(1, 1, ch, s=0.05)
    V[p + "up_a"] = (0.5 + rng.random((1, 1, ch))).astype(np.float32)
    V[p + "up_w"] = rnd(o, 2 * s, ch, s=0.3)
    V[p + "up_b"] = rnd(o, s=0.05)
    for ri in range(3):
        r = f"{p}r{ri}."
        V[r + "a0"] = (0.5 + rng.random((1, 1, o))).astype(np.float32)
        V[r + "w1"] = rnd(o, 7, 1, s=0.4)
        V[r + "b1"] = rnd(o, s=0.05)
        V[r + "a2"] = (0.5 + rng.random((1, 1, o))).astype(np.float32)
        V[r + "w3"] = rnd(o, 1, o, s=0.4)
        V[r + "b3"] = rnd(o, s=0.05)
    ch = o
V["out.a"] = (0.5 + rng.random((1, 1, ch))).astype(np.float32)
V["out.w"] = rnd(1, 7, ch, s=0.05)
V["out.b"] = rnd(1, s=0.05)
mx.save_safetensors(str(out / "vocoder.safetensors"), {k: mx.array(v) for k, v in V.items()})

voice, Lp = "caramel-2-female", 5
VO = {f"{voice}.bk": rnd(b["num_layers"], 1, kvh, Lp, HD, s=1.0), f"{voice}.bv": rnd(b["num_layers"], 1, kvh, Lp, HD, s=1.0),
      f"{voice}.rk": rnd(b["residual_layers"], 1, kvh, Lp, HD, s=1.0), f"{voice}.rv": rnd(b["residual_layers"], 1, kvh, Lp, HD, s=1.0),
      f"{voice}.vec": rnd(F, s=1.0)}
mx.save_safetensors(str(out / "voices.safetensors"), {k: mx.array(v) for k, v in VO.items()})

ids = [1, 5, 9, 17, 33, 7]


class FixedTokenizer:
    def encode(self, text):
        return list(ids)


eng = caramel.CaramelEngine.__new__(caramel.CaramelEngine)
eng.cfg, eng.patch_size, eng.feat_dim, eng.max_length = cfg, P, F, cfg["max_length"]
eng.tokenizer = FixedTokenizer()
raw = mx.load(str(out / "voices.safetensors"))
eng.voices = {voice: {k: raw[f"{voice}.{k}"] for k in ("bk", "bv", "rk", "rv")}}
eng.voices[voice]["vec"] = np.array(raw[f"{voice}.vec"])
eng.model = caramel.CaramelAcousticModel(cfg)
eng.model.load_checkpoint(out / "model.safetensors")
eng.vocoder = caramel.CaramelVocoder(out / "vocoder.safetensors", cfg["vocoder_rates"])
eng._flow_steps, eng._ar_steps, eng._sched_cache = {}, {}, {}

seed, steps, schedule = 697, 6, "cosine125_180"
lm_h, res_h, *_ , prefix_len, cap, cache_len = eng._prepare_prefix("x", voice, "normal", schedule)
np.save(out / "prefix.npy", np.concatenate([np.array(lm_h), np.array(res_h)], axis=0))
mx.random.seed(seed)
noise = mx.random.normal((cap, 1, P, F), dtype=mx.float32)
np.save(out / "noise.npy", np.array(noise))

# The first patch's flow steps, as _patches runs them.
dts, ws, t_embs, zero = eng._get_schedule(steps, schedule)
m = eng.model
mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
cp = m.estimator.cond_proj(mx.zeros((1, P, F)))
both_cond = mx.concatenate([cp, cp], axis=0)
x = noise[0]
trace = []
flow = eng._get_flow_step(1)
for j in range(zero, steps):
    x = flow(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
    trace.append(np.array(x)[0])
np.save(out / "steps.npy", np.stack(trace))

preds, stops = [], []
gen = eng._patches("x", voice, seed, steps, "normal", schedule)
for p in gen:
    preds.append(np.array(p)[0])
np.save(out / "preds.npy", np.stack(preds))
wav = eng.vocoder.decode(mx.array(np.stack(preds)[None].reshape(1, -1, F)))
np.save(out / "wav.npy", wav)
(out / "case.json").write_text(json.dumps({"voice": voice, "seed": seed, "steps": steps, "schedule": schedule,
                                           "ids": ids, "prefix_len": prefix_len, "cap": cap, "zero": zero,
                                           "patches": len(preds)}, indent=1))
print("patches", len(preds), "of cap", cap, "wav", wav.shape, "rms", float(np.sqrt((wav ** 2).mean())))
