"""Tiny random-weight fixtures for Kyutai STT (kyutai/stt-1b-en_fr,
kyutai/stt-2.6b-en) from the release's own code: the `moshi` package
(LMModel, LMGen, MimiModel with the loaders' layout) and julius.

Writes to OUT (default models/testdata/kyutai-stt-tiny):
  config.json         the release's config.json fields at toy size
  model.safetensors   tiny LMModel (n_q 4, dep_q 0), BF16 like the release
  mimi.safetensors    tiny Mimi under the release's moshi names (F32)
  ref.safetensors     audio, streaming codes, text tokens, text logits,
                      julius resample in/out
  ref.json            sizes and the stt_config chunk counts

The flow is delayed-streams-modeling scripts/stt_from_file_pytorch.py:
silence prefix chunks, the audio padded to whole 1920-sample frames, silence
suffix chunks; each chunk through streaming mimi.encode then LMGen.step
(greedy).

usage: python -I ref_kyutai_stt_tiny.py [OUT]
"""
import json
import math
import os
import sys

import julius
import torch
from safetensors.torch import save_file

from moshi.models import LMGen
from moshi.models.lm import LMModel
from moshi.models.loaders import get_mimi


def release_names(state):
    """The released files keep the older attention names (moshi maps them
    to in_projs.0 / out_projs.0 when loading)."""
    return {k.replace(".self_attn.in_projs.0.weight", ".self_attn.in_proj_weight")
             .replace(".self_attn.out_projs.0.weight", ".self_attn.out_proj.weight"): v.contiguous()
            for k, v in state.items()}

OUT = sys.argv[1] if len(sys.argv) > 1 else "models/testdata/kyutai-stt-tiny"
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)

# ---- tiny Mimi in the loaders' layout ----
D = 16
mimi_cfg = {
    "sample_rate": 24000, "channels": 1, "frame_rate": 12.5,
    "seanet": {
        "channels": 1, "dimension": D, "causal": True, "n_filters": 4, "n_residual_layers": 1,
        "activation": "ELU", "compress": 2, "dilation_base": 2, "disable_norm_outer_blocks": 0,
        "kernel_size": 7, "residual_kernel_size": 3, "last_kernel_size": 3, "norm": "none",
        "pad_mode": "constant", "ratios": [8, 6, 5, 4], "true_skip": True,
    },
    "quantizer": {"dimension": 8, "n_q": 4, "bins": 16, "input_dimension": D, "output_dimension": D},
    "transformer": {
        "d_model": D, "num_heads": 2, "num_layers": 2, "causal": True, "layer_scale": 0.01,
        "context": 6, "conv_layout": True, "max_period": 10000, "gating": "none", "norm": "layer_norm",
        "positional_embedding": "rope", "dim_feedforward": 32, "input_dimension": D, "output_dimensions": [D],
    },
}
mimi = get_mimi(None, mimi_cfg, device="cpu", num_codebooks=4)
with torch.no_grad():
    for name, p in mimi.named_parameters():
        if "layer_scale" in name:
            p.copy_(torch.randn_like(p) * 0.3)
        elif name.endswith(".bias"):
            p.copy_(torch.randn_like(p) * 0.05)
        elif "norm" in name and name.endswith("weight"):
            p.copy_(1 + torch.randn_like(p) * 0.1)
    for name, b in mimi.named_buffers():
        if name.endswith("embedding_sum"):
            b.copy_(torch.randn_like(b))
        elif name.endswith("cluster_usage"):
            b.copy_(torch.rand_like(b) * 1.5 + 0.5)
        elif name.endswith("_initialized"):
            b.fill_(1)
save_file(release_names(mimi.state_dict()), os.path.join(OUT, "mimi.safetensors"))

# ---- tiny LM (no depformer: an ASR model) ----
NQ, CARD, TEXT_CARD = 4, 16, 24
lm_kwargs = {
    "card": CARD, "n_q": NQ, "dep_q": 0, "delays": [0] * (NQ + 1), "dim": 32, "text_card": TEXT_CARD,
    "existing_text_padding_id": 3, "num_heads": 4, "num_layers": 2, "hidden_scale": 4.125,
    "causal": True, "layer_scale": None, "context": 5, "max_period": 100000.0, "gating": "silu",
    "norm": "rms_norm_f32", "positional_embedding": "rope", "depformer_dim": 16,
    "depformer_num_heads": 2, "depformer_num_layers": 1, "depformer_dim_feedforward": None,
    "depformer_multi_linear": True, "depformer_pos_emb": "none", "depformer_weights_per_step": True,
    "cross_attention": False,
}
lm = LMModel(device="cpu", dtype=torch.float32, **lm_kwargs)
lm.eval()
with torch.no_grad():
    for name, p in lm.named_parameters():
        if name.endswith("alpha"):
            p.copy_(1 + torch.randn_like(p) * 0.3)
        elif "emb" in name:
            p.copy_(torch.randn_like(p) * 0.5)
        else:
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
        p.copy_(p.bfloat16().float())  # the release ships BF16
save_file(release_names({k: v.bfloat16() for k, v in lm.state_dict().items()}), os.path.join(OUT, "model.safetensors"))

stt_config = {"audio_delay_seconds": 0.24, "audio_silence_prefix_seconds": 0.16}
cfg = dict(lm_kwargs)
cfg.pop("cross_attention")
cfg.update({"conditioners": {}, "cross_attention": False, "stt_config": stt_config, "model_type": "stt",
            "mimi_name": "mimi.safetensors", "tokenizer_name": "", "lm_gen_config": {"temp": 0.0, "temp_text": 0.0}})
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump(cfg, f, indent=1)

# ---- audio and the streaming flow ----
SR, FS = 24000, mimi.frame_size
n = 13 * FS + 700  # not a whole number of frames: the script pads
t = torch.arange(n) / SR
audio = 0.3 * torch.sin(2 * math.pi * 220 * t) * torch.sin(2 * math.pi * 1.3 * t) + 0.05 * torch.randn(n)
audio = audio[None].float()  # (C=1, n) as sphn.read gives
x = audio
if x.shape[-1] % FS != 0:
    x = torch.nn.functional.pad(x, (0, FS - x.shape[-1] % FS))
n_prefix = math.ceil(stt_config["audio_silence_prefix_seconds"] * mimi.frame_rate)
n_suffix = math.ceil(stt_config["audio_delay_seconds"] * mimi.frame_rate)
silence = torch.zeros((1, 1, FS))
chunks = [silence] * n_prefix + list(torch.split(x[:, None], FS, dim=-1)) + [silence] * n_suffix

logits_rows = []
lm_gen = LMGen(lm, temp=0, temp_text=0.0, on_text_logits_hook=lambda l: logits_rows.append(l[0, 0, 0].float().clone()))
codes_rows, toks = [], []
with torch.no_grad(), mimi.streaming(1), lm_gen.streaming(1):
    for ch in chunks:
        codes = mimi.encode(ch)  # (1, NQ, 1)
        out = lm_gen.step(codes)
        codes_rows.append(codes[0, :, 0].clone())
        toks.append(int(out[0, 0, 0]))
with torch.no_grad():
    full_codes = mimi.encode(torch.cat(chunks, dim=-1))[0].T.contiguous()  # (steps, NQ)
# The streaming latents before quantization (the toy codebooks are too
# coarse to show small differences in the codes).
lat_rows = []
with torch.no_grad(), mimi.streaming(1):
    for ch in chunks:
        lat_rows.append(mimi._encode_to_unquantized_latent(ch)[0, :, 0].clone())
with torch.no_grad():
    full_lat = mimi._encode_to_unquantized_latent(torch.cat(chunks, dim=-1))[0].T.contiguous()

# julius: the script's resample_frac (16 kHz -> 24 kHz), on its own signal
x16 = (0.2 * torch.randn(1, 3001)).float()
y24 = julius.resample_frac(x16, 16000, 24000)

ref = {
    "audio": audio.contiguous(),
    "codes": torch.stack(codes_rows).long(),
    "full_codes": full_codes.long(),
    "tokens": torch.tensor(toks, dtype=torch.long),
    "latents": torch.stack(lat_rows).contiguous(),
    "full_latents": full_lat,
    "text_logits": torch.stack(logits_rows).contiguous(),
    "julius_in": x16.contiguous(),
    "julius_out": y24.contiguous(),
}
save_file(ref, os.path.join(OUT, "ref.safetensors"))
with open(os.path.join(OUT, "ref.json"), "w") as f:
    json.dump({"n_prefix": n_prefix, "n_suffix": n_suffix, "steps": len(chunks), "tokens": toks,
               "streaming_equals_full": bool((ref["codes"] == full_codes).all())}, f, indent=1)
print("tokens", toks)
print("streaming codes == full codes:", bool((ref["codes"] == full_codes).all()))
print("streaming latents vs full: max |diff|", float((ref["latents"] - full_lat).abs().max()))
print("wrote", OUT)
