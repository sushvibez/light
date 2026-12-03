#!/usr/bin/env python3
"""References for MiniMax-H3's few-step LoRAs (diffusers 0.42.1 + peft, CPU,
F32) on the tiny pipeline of ref_minimax_h3.py.

    python -I scripts/verify/ref_minimax_h3_lora.py <diffusion/testdata>

Writes <testdata>/minimax-h3-lora/: random adapters in the key layouts and
under the names of the published files, and ref.safetensors with, per adapter,
one transformer forward (the dit_* inputs of minimax-h3-tiny.ref) and the
latents of a short t2va trajectory (its t2va_* embeddings and noise) on the
publisher's schedule.

  larry/..._v4_...   larryvrh/MiniMax-H3-Turbo-Lora: bare original names, no
                     alpha, AdaLN, token refiner and final AdaLN included
  pika/...           Pika-Labs/Pika-H3-Flex-Turbo-LoRA: "diffusion_model." +
                     .alpha, no AdaLN
  diffusers/...      the same adapter as larry under diffusers' own names
  pi/...             Lakonik/pi-H3 (1.5 and 1.0): LoRAs + replaced AdaLN
                     projections, final norm and heads; plus pi-base

The first three go through diffusers' own loader (MiniMaxH3LoraLoaderMixin
.lora_state_dict, load_lora_adapter). diffusers does not load pi-H3 adapters:
that reference is the tiny transformer with the AdaLN path replaced by hand
after LakonLab's MiniMaxH3Pruned* modules and the LoRAs through
load_lora_adapter. Schedules are the publishers' formulas, cited below, with
MiniMaxH3Scheduler's Euler step.
"""
import json, os, shutil, sys

import numpy as np
import torch
from torch import nn
from diffusers import MiniMaxH3Transformer3DModel
from diffusers.loaders.lora_pipeline import MiniMaxH3LoraLoaderMixin
from diffusers.modular_pipelines.minimax_h3.before_denoise import (MiniMaxH3PrepareLayoutStep,
                                                                   MiniMaxH3SetTimestepsStep, patchify_video_latents)
from safetensors.torch import load_file, save_file

td = sys.argv[1]
out = os.path.join(td, "minimax-h3-lora")
shutil.rmtree(out, ignore_errors=True)
TR = os.path.join(td, "minimax-h3-tiny-pipe", "transformer")
ref0 = load_file(os.path.join(td, "minimax-h3-tiny.ref.safetensors"))
refs, summary = {}, {}


def model():
    return MiniMaxH3Transformer3DModel.from_pretrained(TR, torch_dtype=torch.float32).eval()


base = model()
cfg = base.config
D, inner, F, T = cfg.hidden_size, cfg.num_attention_heads * cfg.attention_head_dim, cfg.ffn_dim, cfg.time_embed_dim
torch.manual_seed(900)


def pair(i, o, r, std=0.25):
    return torch.randn(r, i) * std, torch.randn(o, r) * std


def save(path, sd, meta=None):
    p = os.path.join(out, path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in sd.items()}, p, metadata=meta or {"format": "pt"})
    return p


def original(prefix, rank, alpha, adaln):
    """An adapter in the original module names."""
    sd = {}

    def put(name, i, o, r=rank):
        a, b = pair(i, o, r)
        sd[f"{prefix}{name}.lora_A.weight"], sd[f"{prefix}{name}.lora_B.weight"] = a, b
        if alpha:
            sd[f"{prefix}{name}.alpha"] = torch.tensor(float(alpha))

    for p, n in (("blocks", cfg.num_layers), ("token_refiner.blocks", cfg.num_refiner_layers)):
        for i in range(n):
            put(f"{p}.{i}.attn.qkv_proj", D, 3 * inner)
            put(f"{p}.{i}.attn.out_proj", inner, D)
            put(f"{p}.{i}.mlp.fc1", D, 2 * F)
            put(f"{p}.{i}.mlp.fc2", F, D)
            if adaln and p == "blocks":
                put(f"{p}.{i}.adaln_proj.linear", T, 18 * D, 2)
    if adaln:
        put("final_layer.adaln_proj.linear", T, 2 * D, 2)
    return sd


larry = original("", 4, None, True)
save("larry/minimax_h3_turbo_v4_step600_ema.safetensors", larry,
     {"application": "W_eff = W + lora_B @ lora_A", "base_model": "MiniMax-H3"})
pika = original("diffusion_model.", 4, 4, False)
save("pika/pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors", pika)
half = original("diffusion_model.", 6, 3, False)  # alpha != rank: the factor must count
save("pika/pika_h3_flex_turbo_2step_fl2va_lite_r32.safetensors", half)

# The larry adapter in diffusers' names, as a re-save would have it.
conv = MiniMaxH3LoraLoaderMixin.lora_state_dict(dict(larry))
save("diffusers/turbo_diffusers.safetensors", conv)


def lora_model(sd):
    m = model()
    sd, meta = MiniMaxH3LoraLoaderMixin.lora_state_dict(dict(sd), return_lora_metadata=True)
    m.load_lora_adapter(sd, prefix="transformer", adapter_name="a", metadata=meta)
    return m


# --- pi-H3 ---------------------------------------------------------------
# After LakonLab lakonlab/models/architectures/diffusers/minimax_h3.py (Hansheng
# Chen, Apache-2.0): the timestep table, the AdaLN projections over it.
RANK, STEPS = 3, 64
table = torch.cumsum(torch.randn(STEPS + 1, RANK) * 0.1, 0)


class PiTime(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_1 = nn.Linear(1, 1)  # diffusers reads its dtype

    def forward(self, t):
        pos = t.float().flatten().clamp(0, 1) * STEPS
        lo = pos.floor().clamp(max=STEPS - 1).long()
        return torch.lerp(table[lo], table[lo + 1], (pos - lo).unsqueeze(-1))


class PiAda(nn.Module):
    def __init__(self, w, b):
        super().__init__()
        self.w, self.b = w, b

    def forward(self, temb):
        return nn.functional.linear(temb, self.w, self.b).reshape(-1, 6 * D).chunk(6, dim=-1)


class PiOut(nn.Module):
    def __init__(self, norm, w, b):
        super().__init__()
        self.norm, self.w, self.b = norm, w, b

    def forward(self, x, temb, idx):
        shift, scale = nn.functional.linear(temb, self.w, self.b).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale[idx]) + shift[idx]


class Identity(nn.Module):
    def forward(self, t):
        return t


pb = {"time_embedder.table": table}
for i in range(cfg.num_layers):
    pb[f"transformer_blocks.{i}.adaln_proj.folded_bias"] = torch.randn(18 * D) * 0.3
save("pi-h3-base.safetensors", pb)


def pi_adapter():
    sd = {"norm_out.norm.weight": 1 + 0.2 * torch.randn(D), "norm_out.linear.weight": torch.randn(2 * D, RANK) * 0.2,
          "norm_out.linear.bias": torch.randn(2 * D) * 0.1, "proj_out.weight": torch.randn(16, D) * 0.2,
          "proj_out.bias": torch.randn(16) * 0.1, "audio_proj_out.weight": torch.randn(6, D) * 0.2,
          "audio_proj_out.bias": torch.randn(6) * 0.1}
    for i in range(cfg.num_layers):
        p = f"transformer_blocks.{i}."
        sd[p + "adaln_proj.linear.weight"] = torch.randn(18 * D, RANK) * 0.2
        for n, a, b in (("attn.to_out.0", inner, D), ("ff.net.0.proj", D, 2 * F), ("ff.net.2", F, D)):
            x, y = pair(a, b, 4)
            sd[p + n + ".lora_A.weight"], sd[p + n + ".lora_B.weight"] = x, y
    return {k: v.to(torch.float16) for k, v in sd.items()}  # as published


def pi_model(sd):
    m = model()
    sd = {k: v.float() for k, v in sd.items()}
    m.load_lora_adapter({k: v for k, v in sd.items() if "lora" in k}, prefix=None, adapter_name="a")
    m.time_proj, m.time_embedder = Identity(), PiTime()
    for i, b in enumerate(m.transformer_blocks):
        b.adaln_proj = PiAda(sd[f"transformer_blocks.{i}.adaln_proj.linear.weight"],
                             pb[f"transformer_blocks.{i}.adaln_proj.folded_bias"])
    norm = nn.RMSNorm(D, eps=cfg.final_norm_eps)
    with torch.no_grad():
        norm.weight.copy_(sd["norm_out.norm.weight"])
        for n in ("proj_out", "audio_proj_out"):
            getattr(m, n).weight.copy_(sd[n + ".weight"])
            getattr(m, n).bias.copy_(sd[n + ".bias"])
    m.norm_out = PiOut(norm, sd["norm_out.linear.weight"], sd["norm_out.linear.bias"])
    return m


pis = {n: pi_adapter() for n in ("pi_h3_1_5_4step_adapter", "pi_h3_1_5_2step_adapter", "pi_h3_4step_adapter",
                                 "pi_h3_2step_adapter")}
for n, sd in pis.items():
    save(f"pi/{n}/diffusion_pytorch_model.safetensors", sd)


# --- schedules -------------------------------------------------------------
def shifted(b, s):
    return s * b / (1 + (s - 1) * b)


def uniform(n, s):  # larryvrh generate.py: timesteps(); sigmas in fp64
    return [float(shifted(1.0 - i / n, s)) for i in range(n + 1)]


def simple(n, s):  # ComfyUI ModelSamplingDiscreteFlow + simple_scheduler
    sig = shifted(torch.arange(1, 1001) / 1000, s)
    ss = len(sig) / n
    return [float(sig[-(1 + int(x * ss))]) for x in range(n)] + [0.0]


def pi(n, s, max_t, last):  # LakonLab FlowEulerODEScheduler.set_timesteps
    b = np.linspace(max_t, max_t * last / (n - 1 + last), n, dtype=np.float32)
    return shifted(torch.from_numpy(b), s).tolist() + [0.0]


# --- runs --------------------------------------------------------------------
def forward_once(name, m):
    with torch.no_grad():
        v, a = m(hidden_states=ref0["dit_video"], audio_hidden_states=ref0["dit_audio"],
                 encoder_hidden_states=ref0["dit_text"], timestep=ref0["dit_timesteps"],
                 timestep_indices=ref0["dit_ts_idx"], token_tags=ref0["dit_tags"], position_ids=ref0["dit_pos"],
                 video_indices=ref0["dit_vidx"], audio_indices=ref0["dit_aidx"], text_indices=ref0["dit_tidx"],
                 return_dict=False)
    refs[name + ".video"], refs[name + ".audio"] = v.contiguous().clone(), a.contiguous().clone()
    return v


def trajectory(name, m, sv, sa):
    emb, noise_v, noise_a = ref0["t2va_embeds"], ref0["t2va_noise_v"], ref0["t2va_noise_a"]
    nlat, lh, lw = noise_v.shape[2:]
    naud = noise_a.shape[0] // 2
    pos, tags, vidx, aidx, tidx, ncv, nca = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        ref0["t2va_tags"], nlat, lh, lw, naud, (1, 2, 2), 2, 2, 0, ())
    xv, xa = patchify_video_latents(noise_v, (1, 2, 2)), noise_a.clone()
    for i in range(len(sv) - 1):
        tv, ta = 1 - sv[i], 1 - sa[i]
        ts, tsi = MiniMaxH3SetTimestepsStep.build_row_timesteps(vidx, aidx, ncv, nca, tidx.numel(), tv, ta,
                                                               max(tv, 0.999), 1.0)
        with torch.no_grad():
            pv, pa = m(hidden_states=xv[None], audio_hidden_states=xa[None], encoder_hidden_states=emb, timestep=ts,
                       timestep_indices=tsi, token_tags=tags, position_ids=pos, video_indices=vidx,
                       audio_indices=aidx, text_indices=tidx, return_dict=False)
        # Euler on each stream's own clock; the output points at the data.
        xv = xv + (sv[i] - sv[i + 1]) * pv[0]
        xa = xa + (sa[i] - sa[i + 1]) * pa[0]
    rows = xv.reshape(1, nlat, lh // 2, lw // 2, 4, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
    refs[name + ".latents"] = rows.reshape(1, 4, nlat, lh, lw).contiguous().clone()
    refs[name + ".audio_latents"] = xa.reshape(2, naud, 6).permute(0, 2, 1).contiguous().clone()
    refs[name + ".sigmas"] = torch.tensor(sv, dtype=torch.float32)
    refs[name + ".asigmas"] = torch.tensor(sa, dtype=torch.float32)


v0 = forward_once("base", base)
runs = [("larry/minimax_h3_turbo_v4_step600_ema.safetensors", lora_model(larry), uniform(6, 12.0), uniform(6, 3.0)),
        ("diffusers/turbo_diffusers.safetensors", lora_model(conv), None, None),
        ("pika/pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors", lora_model(pika), simple(4, 6.0), simple(4, 3.0)),
        ("pika/pika_h3_flex_turbo_2step_fl2va_lite_r32.safetensors", lora_model(half), simple(2, 6.0), simple(2, 3.0))]
for n, (steps, mt, fs) in {"pi_h3_1_5_4step_adapter": (4, 1.0, 0.5), "pi_h3_1_5_2step_adapter": (2, 1.0, 0.5),
                           "pi_h3_4step_adapter": (4, 0.96, 0.6), "pi_h3_2step_adapter": (2, 0.93, 0.6)}.items():
    runs.append((f"pi/{n}/diffusion_pytorch_model.safetensors", pi_model(pis[n]), pi(steps, 12.0, mt, fs),
                 pi(steps, 3.0, mt, fs)))
for name, m, sv, sa in runs:
    v = forward_once(name, m)
    summary[name] = float((v - v0).abs().max())
    if sv:
        trajectory(name, m, sv, sa)
# Schedules at other counts, for the formulas alone.
for n in (3, 6, 8):
    refs[f"simple.{n}"] = torch.tensor(simple(n, 6.0), dtype=torch.float32)
    refs[f"uniform.{n}"] = torch.tensor(uniform(n, 12.0), dtype=torch.float32)
    refs[f"pi.{n}"] = torch.tensor(pi(n, 12.0, 1.0, 0.5), dtype=torch.float32)
save("ref.safetensors", refs)
print(json.dumps(summary, indent=1))
