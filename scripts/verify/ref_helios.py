#!/usr/bin/env python3
"""Tiny Helios reference (diffusers 0.42.1, CPU, F32) for models/helios_test.go,
diffusion/helios_test.go and cli/video_helios_test.go.

    python -I scripts/verify/ref_helios.py <repo root>

Writes models/testdata/helios-tiny: a seeded 2-layer HeliosTransformer3DModel
(2 heads of 12, 4 latent channels) and ref.safetensors, two forwards with a
history (one at half the history's size, odd grids, two prompts) with the
blocks' outputs. Writes diffusion/testdata/helios-tiny: the three pipelines'
model_index.json and scheduler configs as the released repos have them, and
sched.json (timesteps, sigmas and steps of every scheduler) and
<case>.safetensors per pipeline run: the random numbers drawn, in order, the
latents after every step, the final latents and some decoded frames. The runs
use the tiny UMT5 and Wan2.1 VAE of models/testdata.
"""
import json, os, sys

import numpy as np
import torch
from diffusers import (AutoencoderKLWan, HeliosDMDScheduler, HeliosPipeline, HeliosPyramidPipeline, HeliosScheduler,
                       HeliosTransformer3DModel)
from PIL import Image
from safetensors.torch import save_file
from transformers import UMT5EncoderModel

root = sys.argv[1]
td, out = os.path.join(root, "models", "testdata"), os.path.join(root, "diffusion", "testdata", "helios-tiny")
os.makedirs(out, exist_ok=True)

# ---- transformer ----
torch.manual_seed(51)
tr = HeliosTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4,
                              out_channels=4, text_dim=64, freq_dim=256, ffn_dim=48, num_layers=2, cross_attn_norm=True,
                              rope_dim=(4, 4, 4)).eval()
with torch.no_grad():
    for name, p in tr.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif "scale_shift_table" in name:
            p.normal_(0, 0.3)
        elif name.startswith("patch_long") or name.startswith("patch_mid"):
            p.normal_(0, 0.05)
        else:
            p.normal_(0, 0.15)
tr.save_pretrained(os.path.join(td, "helios-tiny", "transformer"), safe_serialization=True)

torch.manual_seed(52)
ref = {}
B, L = 2, 16
text = torch.randn(B, L, 64)
text[1, 9:] = 0
hist = {"short": (2, [0, 19]), "mid": (2, [17, 18]), "long": (16, list(range(1, 17)))}
H, W = 12, 20  # 6 x 10 tokens: mid and long patches need padding
h = {k: torch.randn(B, 4, n, H, W) for k, (n, _) in hist.items()}
ref["text"] = text
for k, v in h.items():
    ref["hist_" + k] = v
for case, (hh, ww) in {"full": (H, W), "small": (H // 2 - 2, W // 2)}.items():
    x = torch.randn(B, 4, 9, hh, ww)
    ts = torch.tensor([937.0, 250.25])
    blocks = []
    hooks = [b.register_forward_hook(lambda m, i, o: blocks.append(o.clone())) for b in tr.blocks]
    with torch.no_grad():
        y = tr(x, ts, text, torch.arange(20, 29)[None], *[torch.tensor(hist[k][1])[None] for k in ("short", "mid", "long")],
               h["short"], h["mid"], h["long"], return_dict=False)[0]
    for k in hooks:
        k.remove()
    n = 9 * hh * ww // 4
    ref[case + "_x"], ref[case + "_ts"], ref[case + "_out"] = x, ts, y
    for i, b in enumerate(blocks):
        ref[f"{case}_block{i}"] = b[:, -n:]
    print(case, tuple(y.shape), y.abs().mean().item())
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(td, "helios-tiny", "ref.safetensors"))

# ---- schedulers (the released configs; euler as the other solver) ----
third = 1 / 3
base = dict(stages=1, stage_range=[0, 1], gamma=third, use_dynamic_shifting=True, time_shift_type="exponential")
mid = dict(base, stages=3, stage_range=[0, third, 2 / 3, 1])
scheds = {
    "base": HeliosScheduler(**base),
    "base_euler": HeliosScheduler(**base, scheduler_type="euler"),
    "mid": HeliosScheduler(**mid),
    "distilled": HeliosDMDScheduler(stages=3, stage_range=[0, third, 2 / 3, 1], gamma=third, use_dynamic_shifting=True,
                                    time_shift_type="linear"),
}
runs = []
for name, s in scheds.items():
    d = os.path.join(out, name)
    s.save_pretrained(os.path.join(d, "scheduler"))
    for stage in range(s.config.stages):
        for n, mu, amp in ((2, 0.7, False), (2, 0.7, True), (5, 1.3, False)):
            if amp and name != "distilled":
                continue
            kw = dict(sigmas=np.linspace(0.999, 0, n + 1)[:-1]) if s.config.stages == 1 else {}
            s.set_timesteps(n, stage if s.config.stages > 1 else None, mu=mu, is_amplify_first_chunk=amp, **kw)
            torch.manual_seed(n)
            x = x0 = torch.randn(1, 2, 1, 2, 2)
            vs, xs = [], []
            for i, t in enumerate(s.timesteps):
                v = torch.randn(1, 2, 1, 2, 2)
                ex = {} if name != "distilled" else dict(cur_sampling_step=i, dmd_noisy_tensor=x0, dmd_sigmas=s.sigmas,
                                                         dmd_timesteps=s.timesteps, all_timesteps=s.timesteps)
                x = s.step(v, t, x, return_dict=False, **ex)[0]
                vs.append(v.flatten().tolist())
                xs.append(x.flatten().tolist())
            runs.append(dict(name=name, stage=stage, steps=n, mu=mu, amplify=amp, timesteps=s.timesteps.tolist(),
                             sigmas=s.sigmas.tolist(), x0=x0.flatten().tolist(), v=vs, x=xs,
                             ori=[s.ori_start_sigmas[i] for i in range(s.config.stages)]))
json.dump(runs, open(os.path.join(out, "sched.json"), "w"))

# ---- pipelines ----
te = UMT5EncoderModel.from_pretrained(os.path.join(td, "umt5-tiny")).eval()
vae = AutoencoderKLWan.from_pretrained(os.path.join(td, "wan-vae-tiny", "wan21")).eval()
ids, neg = [917, 35, 402, 88, 610, 7, 253, 999, 1], [5, 77, 1]


def embeds(tok):
    with torch.no_grad():
        e = te(torch.tensor([tok])).last_hidden_state
    return torch.cat([e, e.new_zeros(1, L - len(tok), e.shape[2])], 1)


def picture(f, w, h):  # the same pattern as heliosPicture in helios_test.go
    y, x = np.mgrid[0:h, 0:w]
    return Image.fromarray(np.stack([(x * 3 + f * 5) % 256, (y * 4 + f * 3) % 256, (x + y + f * 2) % 256], -1).astype(np.uint8))


draws = {"normal": [], "uniform": []}
randn, rand = torch.randn, torch.rand


def recorded(kind, f):
    def g(*a, **k):
        t = f(*a, **k)
        draws[kind].append(t.flatten().float().clone())
        return t
    return g


for cls in ("base", "mid", "distilled"):
    if cls == "base":
        pipe = HeliosPipeline(tokenizer=None, text_encoder=te, vae=vae, scheduler=scheds[cls], transformer=tr)
        kw = dict(num_inference_steps=3, guidance_scale=5.0)
    else:
        pipe = HeliosPyramidPipeline(tokenizer=None, text_encoder=te, vae=vae, scheduler=scheds[cls], transformer=tr,
                                     is_cfg_zero_star=cls == "mid", is_distilled=cls == "distilled")
        kw = dict(pyramid_num_inference_steps_list=[3, 2, 2], guidance_scale=5.0)
        if cls == "distilled":
            kw = dict(pyramid_num_inference_steps_list=[2, 2, 2], guidance_scale=1.0, is_amplify_first_chunk=True)
    # model_index.json as the released repos write it (their classes, this version's field order).
    idx = {"_class_name": type(pipe).__name__, "_diffusers_version": "0.37.0.dev0"}
    if cls != "base":
        idx.update(is_cfg_zero_star=cls == "mid", is_distilled=cls == "distilled")
    idx.update(scheduler=["diffusers", type(scheds[cls]).__name__], text_encoder=["transformers", "UMT5EncoderModel"],
               tokenizer=["transformers", "T5TokenizerFast"], transformer=["diffusers", "HeliosTransformer3DModel"],
               vae=["diffusers", "AutoencoderKLWan"])
    json.dump(idx, open(os.path.join(out, cls, "model_index.json"), "w"), indent=2)
    for mode in ("t2v", "i2v", "v2v"):
        if cls == "mid" and mode != "t2v":
            continue
        a = dict(kw)
        if mode == "i2v":
            a["image"] = picture(0, 100, 80)
            a["is_skip_first_chunk"] = cls == "distilled"
        if mode == "v2v":
            a["video"] = [picture(f, 128, 64) for f in range(37 if cls == "base" else 69)]
        steps = []

        def seen(pipe, i, t, c):
            steps.append(c["latents"].clone().flatten())
            return c

        for k in draws:
            draws[k] = []
        torch.manual_seed(7)
        torch.randn, torch.rand = recorded("normal", randn), recorded("uniform", rand)
        n = 100 if cls == "distilled" and mode == "i2v" else 40
        real = vae.decode
        lat = []

        def decode(z, **k):
            lat.append(z.clone())
            return real(z, **k)

        vae.decode = decode
        try:
            with torch.no_grad():
                vid = pipe(prompt_embeds=embeds(ids), negative_prompt_embeds=embeds(neg), height=64, width=128, num_frames=n,
                           max_sequence_length=L, output_type="pt", callback_on_step_end=seen, **a).frames
        finally:
            torch.randn, torch.rand = randn, rand
            vae.decode = real
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
        latents = (torch.cat(lat, 2) - mean) / std
        vid = vid.permute(0, 2, 1, 3, 4)
        keep = [1, 33, vid.shape[2] - 1]
        r = {"normal": torch.cat(draws["normal"]), "latents": latents, "frames": vid[:, :, keep],
             "info": torch.tensor([n, vid.shape[2], len(steps)]), "keep": torch.tensor(keep),
             "steps": torch.cat(steps)}
        if draws["uniform"]:
            r["uniform"] = torch.cat(draws["uniform"])
        save_file({k: v.contiguous() for k, v in r.items()}, os.path.join(out, f"{cls}_{mode}.safetensors"))
        print(cls, mode, "video", tuple(vid.shape), "latents", latents.abs().mean().item(), "steps", len(steps))
L4 = torch.linalg.cholesky((torch.eye(4) * (1 + third) - torch.ones(4, 4) * third + torch.eye(4) * 1e-8).float())
json.dump(L4.flatten().tolist(), open(os.path.join(out, "block_cholesky.json"), "w"))
print(L4)
