#!/usr/bin/env python3
"""References for NVIDIA's AnyFlow 2.0 MiniMax-H3 adapters on the tiny
pipeline of ref_minimax_h3.py (diffusers 0.42.1, CPU, F32), with AnyFlow's own
transformer head and scheduler.

    python -I scripts/verify/ref_minimax_h3_anyflow.py <diffusion/testdata> <AnyFlow checkout>/AnyFlow2.0

Writes <testdata>/minimax-h3-anyflow/:
  anyflow2_h3_t2va_33b_4step_bf16.safetensors
      a random adapter in sfumato-ai/AnyFlow2-H3-safetensors' layout: LoRAs
      on the blocks' and refiner's attention and feed-forward, and on both
      heads' basis projections (K = 8 bases), with its metadata
  ref.safetensors
      coeffs.<shift>.<K>  Anyflow2CurvatureHead._coefficients at the pairs in
                          coeffs.pairs (model times t, r)
      t2va.latents, t2va.audio_latents, t2va.sigmas
                          a 4-step t2va run (the t2va_* embeddings and noise
                          of minimax-h3-tiny.ref) as
                          MiniMaxH3AnyFlow2DenoiseStep runs it

The LoRAs are merged into the F32 weights (scale 1: alpha = rank), which in
F32 is what peft's adapters compute; the basis heads are AnyFlow's
Anyflow2CurvatureHead with its forward and coefficients.
"""
import importlib.util, json, os, sys

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep, patchify_video_latents
from safetensors.torch import load_file, save_file

td, af = sys.argv[1], os.path.abspath(sys.argv[2])
sys.path.insert(0, af)  # anyflow.utils / anyflow.schedulers


def module(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(af, rel))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


tm = module("af_h3_model", "anyflow/models/transformer_minimax_h3_anyflow2_model.py")
sm = module("af_h3_sched", "anyflow/schedulers/scheduling_h3_flowmap_euler_discrete.py")

out = os.path.join(td, "minimax-h3-anyflow")
os.makedirs(out, exist_ok=True)
TR = os.path.join(td, "minimax-h3-tiny-pipe", "transformer")
ref0 = load_file(os.path.join(td, "minimax-h3-tiny.ref.safetensors"))
K, VS, AS, FS, STEPS = 8, 12.0, 3.0, 0.5, 4
refs = {}

# --- coefficients -------------------------------------------------------
pairs = [(0.0, 0.0323), (0.0, 0.3), (0.2, 0.9), (0.5, 0.5), (0.0, 1.0), (0.9, 1.0), (0.97, 0.995), (0.6, 0.6000001)]
refs["coeffs.pairs"] = torch.tensor(pairs, dtype=torch.float32)
for shift in (VS, AS):
    for k in (K, 128):
        h = tm.Anyflow2CurvatureHead(torch.nn.Linear(4, 2), k, shift)
        t = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
        r = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
        refs[f"coeffs.{int(shift)}.{k}"] = h._coefficients(t, r).float()

# --- the adapter ----------------------------------------------------------
m = tm.MiniMaxH3AnyFlow2Transformer3DModel.from_pretrained(TR, torch_dtype=torch.float32).eval()
torch.manual_seed(2026)
sd = {}


def lora(name, mod, r=4, std=0.1):
    a = torch.randn(r, mod.in_features) * std
    b = torch.randn(mod.out_features, r) * std
    sd[name + ".lora_A.weight"], sd[name + ".lora_B.weight"] = a, b
    with torch.no_grad():
        mod.weight += b @ a


for p, blocks in (("transformer_blocks", m.transformer_blocks), ("token_refiner.refiner_blocks", m.token_refiner.refiner_blocks)):
    for i, b in enumerate(blocks):
        for n in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"):
            lora(f"{p}.{i}.{n}", b.get_submodule(n))
m.setup_continuous_basis_model(K, VS, AS)
for n in ("proj_out", "audio_proj_out"):
    lora(n + ".basis_proj", getattr(m, n).basis_proj, std=0.3)
save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(out, "anyflow2_h3_t2va_33b_4step_bf16.safetensors"),
          metadata={"horizon_final_step_scale": str(FS), "horizon_steps": str(STEPS), "horizon_basis": "triangular"})

# --- a t2va run -------------------------------------------------------------
vs = sm.H3FlowMapDiscreteScheduler(shift=VS, final_step_size_scale=FS)
vs.set_timesteps(STEPS)
asch = sm.H3FlowMapDiscreteScheduler(shift=AS, final_step_size_scale=FS)
asch.set_timesteps(STEPS)
vn, an = vs.timesteps.float(), asch.timesteps.float()
emb, noise_v, noise_a = ref0["t2va_embeds"], ref0["t2va_noise_v"], ref0["t2va_noise_a"]
nlat, lh, lw = noise_v.shape[2:]
naud = noise_a.shape[0] // 2
pos, tags, vidx, aidx, tidx, ncv, nca = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
    ref0["t2va_tags"], nlat, lh, lw, naud, (1, 2, 2), 2, 2, 0, ())
assert ncv == 0 and nca == 0
S = tidx.numel() + vidx.numel() + aidx.numel()
xv, xa = patchify_video_latents(noise_v, (1, 2, 2)), noise_a.clone()
for i in range(STEPS):
    tv, rv, ta, ra = vn[i], vn[i + 1], an[i], an[i + 1]
    # pipeline_minimax_h3_anyflow2._build_row_timestep_pairs without conditioning rows
    row_t, row_r = torch.full((S,), float(tv)), torch.full((S,), float(rv))
    row_t[aidx], row_r[aidx] = float(ta), float(ra)
    uniq, idx = torch.unique(torch.stack((row_t, row_r), dim=-1), sorted=True, return_inverse=True, dim=0)
    with torch.no_grad():
        pv, pa = m(hidden_states=xv[None], audio_hidden_states=xa[None], encoder_hidden_states=emb, timestep=uniq[:, 0],
                   r_timestep=uniq[:, 1], timestep_indices=idx, token_tags=tags, position_ids=pos, video_indices=vidx,
                   audio_indices=aidx, text_indices=tidx, return_dict=False)
    # MiniMaxH3AnyFlow2LoopSchedulerStep
    xv = xv + (rv - tv).float() * pv[0].float()
    xa = xa + (ra - ta).float() * pa[0].float()
rows = xv.reshape(1, nlat, lh // 2, lw // 2, 4, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
refs["t2va.latents"] = rows.reshape(1, 4, nlat, lh, lw).contiguous().clone()
refs["t2va.audio_latents"] = xa.reshape(2, naud, 6).permute(0, 2, 1).contiguous().clone()
refs["t2va.sigmas"] = (1 - vn).contiguous()
refs["t2va.asigmas"] = (1 - an).contiguous()
save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
print(json.dumps({"video_nodes": vn.tolist(), "audio_nodes": an.tolist(),
                  "latent_abs_mean": float(refs["t2va.latents"].abs().mean())}, indent=1))
