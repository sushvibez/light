#!/usr/bin/env python3
"""Tiny SkyReels-V2 references (diffusers 0.42.1, CPU, F32) for
diffusion/skyreels_test.go and models/skyreels_test.go.

    LIGHT_TESTDATA=<light-testdata checkout> python -I scripts/verify/ref_skyreels_pipe.py

Builds diffusion/testdata/skyreels-tiny: a seeded tiny
SkyReelsV2Transformer3DModel (Wan's tiny sizes, inject_sample_info: the fps
embedding) in transformer/, model_index.json (a
SkyReelsV2DiffusionForcingPipeline) and the flow UniPC scheduler at shift
8; the test links in the tiny UMT5 and Wan2.1 VAE of light-testdata.
Records in diffusion/testdata/skyreels-tiny/ref.safetensors:

  dit_*      the DiT on per-frame timesteps (diffusion forcing) at fps 24
             and 16, with a causal block of 2 frames, and on one timestep;
  matrix_*   generate_timestep_matrix for a few settings (step rows and
             update masks);
  <case>_*   SkyReelsV2DiffusionForcing(ImageToVideo)Pipeline runs from
             fixed prompt ids at 64 x 64, 4 steps, guidance 5: every random
             draw in order (draw_<i>: the noise of randn_tensor and
             torch.randn_like) and the denoised latents; t2v also the
             decoded video in [0, 1]. Cases: t2v (sync), async (ar_step 2,
             causal block 2), long (25 frames from 13-frame windows,
             overlap 5, addnoise_condition 20) and i2v.
"""
import json, os, shutil

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from diffusers import (AutoencoderKLWan, SkyReelsV2DiffusionForcingImageToVideoPipeline,
                       SkyReelsV2DiffusionForcingPipeline, SkyReelsV2Transformer3DModel, UniPCMultistepScheduler)
import diffusers.pipelines.skyreels_v2.pipeline_skyreels_v2_diffusion_forcing as dfm
import diffusers.pipelines.skyreels_v2.pipeline_skyreels_v2_diffusion_forcing_i2v as dfi
from transformers import UMT5EncoderModel

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
full = os.environ.get("LIGHT_TESTDATA", os.path.join(root, "testdata", "full"))
td = os.path.join(full, "models", "testdata")
out = os.path.join(root, "diffusion", "testdata", "skyreels-tiny")
te = UMT5EncoderModel.from_pretrained(os.path.join(td, "umt5-tiny")).eval()
vae = AutoencoderKLWan.from_pretrained(os.path.join(td, "wan-vae-tiny", "wan21")).eval()

torch.manual_seed(11)
tr = SkyReelsV2Transformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4,
                                  out_channels=4, text_dim=64, freq_dim=256, ffn_dim=48, num_layers=2,
                                  cross_attn_norm=True, inject_sample_info=True).eval()
with torch.no_grad():  # no zero-initialised tensors: every path counts
    for n, p in tr.named_parameters():
        if "norm" in n and p.dim() == 1:
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif p.dim() == 1:
            p.copy_(0.05 * torch.randn_like(p))
sch = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000,
                              flow_shift=8.0)
refs = {}

# 1. The DiT.
torch.manual_seed(43)
B, C, F, H, W, L = 1, 4, 4, 8, 8, 16
x = torch.randn(B, C, F, H, W)
txt = torch.randn(B, L, 64)
txt[0, 9:] = 0
ft = torch.tensor([[999, 875, 500, 0]])
refs.update(dit_latents=x, dit_text=txt, dit_frame_t=ft)
with torch.no_grad():
    refs["dit_df_fps24"] = tr(x, ft, txt, enable_diffusion_forcing=True, fps=[1], return_dict=False)[0]
    refs["dit_df_fps16"] = tr(x, ft, txt, enable_diffusion_forcing=True, fps=[0], return_dict=False)[0]
    refs["dit_t"] = tr(x, torch.tensor([937]), txt, fps=[1], return_dict=False)[0]
    tr._set_ar_attention(2)
    refs["dit_df_causal2"] = tr(x, ft, txt, enable_diffusion_forcing=True, fps=[1], return_dict=False)[0]
    tr._set_ar_attention(1)

# 2. The timestep matrix.
pipe = SkyReelsV2DiffusionForcingPipeline(tokenizer=None, text_encoder=te, vae=vae, scheduler=sch, transformer=tr)
sch.set_timesteps(6)
tsteps = sch.timesteps
mats = {"sync": (5, 0, 0, 1), "async": (5, 2, 0, 1), "prefix": (6, 3, 2, 1), "block": (6, 4, 2, 2)}
for k, (n, ar, pre, cb) in mats.items():
    m, _, mask, iv = pipe.generate_timestep_matrix(n, tsteps, n, ar, pre, cb)
    refs[f"matrix_{k}"] = m
    refs[f"matrix_{k}_mask"] = mask.to(torch.int64)
    assert all(a == 0 and b >= n for a, b in iv), iv
refs["matrix_timesteps"] = tsteps
meta = {"matrices": {k: list(v) for k, v in mats.items()}, "matrix_steps": 6}

if os.path.exists(out):
    shutil.rmtree(out)
pipe.save_pretrained(out, safe_serialization=True)
for sub in ("text_encoder", "vae"):  # light-testdata's: the test links them in
    shutil.rmtree(os.path.join(out, sub))

# 3. The pipelines, recording every random draw.
draws = []
orig_rt, orig_rl = dfm.randn_tensor, torch.randn_like


def rec_rt(*a, **kw):
    t = orig_rt(*a, **kw)
    draws.append(t.clone())
    return t


def rec_rl(*a, **kw):
    t = orig_rl(*a, **kw)
    draws.append(t.clone())
    return t


dfm.randn_tensor = dfi.randn_tensor = rec_rt
torch.randn_like = rec_rl

ids = [917, 35, 402, 88, 610, 7, 253, 999, 1]
neg = [5, 77, 1]


def embeds(tok):
    x = torch.zeros(1, L, dtype=torch.long)
    m = torch.zeros(1, L, dtype=torch.long)
    x[0, :len(tok)] = torch.tensor(tok)
    m[0, :len(tok)] = 1
    with torch.no_grad():
        h = te(x, m).last_hidden_state
    h = h[:, :len(tok)]
    return torch.cat([h, h.new_zeros(1, L - len(tok), h.shape[2])], 1)


refs["ids"], refs["neg_ids"] = torch.tensor(ids), torch.tensor(neg)
kw = dict(prompt=None, prompt_embeds=embeds(ids), negative_prompt_embeds=embeds(neg), height=64, width=64,
          num_inference_steps=4, guidance_scale=5.0, max_sequence_length=L)
cases = {
    "t2v": dict(num_frames=9, base_num_frames=9, fps=24),
    "async": dict(num_frames=13, base_num_frames=13, ar_step=2, causal_block_size=2, fps=16),
    "long": dict(num_frames=25, base_num_frames=13, overlap_history=5, addnoise_condition=20, fps=24),
}
rng = np.random.default_rng(5)
yy, xx = np.mgrid[0:64, 0:64]
img = np.stack([xx / 64, yy / 64, 0.5 + 0.5 * np.sin((xx + yy) / 9.0)], -1) * 200 + rng.integers(0, 55, (64, 64, 3))
img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
img.save(os.path.join(out, "image.png"))
i2v = SkyReelsV2DiffusionForcingImageToVideoPipeline(tokenizer=None, text_encoder=te, vae=vae, scheduler=sch,
                                                     transformer=tr)
meta["cases"] = {}
for name, c in list(cases.items()) + [("i2v", dict(num_frames=9, base_num_frames=9, fps=24))]:
    draws.clear()
    p = i2v if name == "i2v" else pipe
    extra = {"image": img} if name == "i2v" else {}
    tr._set_ar_attention(1)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        refs[f"{name}_latents"] = p(generator=g, output_type="latent", **extra, **kw, **c).frames
    for i, d in enumerate(draws):
        refs[f"{name}_draw_{i}"] = d
    meta["cases"][name] = dict(c, draws=len(draws))
    if name == "t2v":
        draws.clear()
        tr._set_ar_attention(1)
        with torch.no_grad():
            v = pipe(generator=torch.Generator().manual_seed(3), output_type="pt", **kw, **c).frames
        refs["t2v_video"] = v.permute(0, 2, 1, 3, 4)
    print(name, tuple(refs[f"{name}_latents"].shape), len(draws), "draws")
torch.randn_like = orig_rl
for k, v in refs.items():
    refs[k] = v.contiguous()
save_file(refs, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"), indent=1)
print("wrote", out)
