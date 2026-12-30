#!/usr/bin/env python3
"""SkyReels-V2 DF references on real weights (diffusers 0.42.1, CUDA, F32)
for diffusion/skyreels_real_test.go.

    python -I scripts/verify/ref_skyreels_real.py <pipe dir> <out dir> [frames steps long_frames long_steps]

<pipe dir> is a snapshot of Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers
(or another DF repo). Writes to <out dir>:

  ref.json         prompt, sizes, steps, the case settings;
  ref.safetensors  ids, neg_ids, embeds, neg_embeds (UMT5 at F32 on the CPU);
                   short_*: text-to-video, synchronous, 960 x 544: every
                   random draw (draw_<i>), each DiT call's input, timesteps
                   and output (in_<k>, t_<k>, out_<k>; k even: the prompt,
                   odd: the negative prompt), the latents and the video in
                   [0, 1]; bf16_out_<k> the DiT at BF16 (weights and inputs,
                   as the BF16 pipeline runs it) on in_<k> for k in
                   bf16_calls, the yardstick for F32 differences;
                   long_*: an extended clip (long_frames from base windows
                   of `frames`, overlap 17, addnoise_condition 20): draws,
                   latents and video.
"""
import json, os, sys, time

import torch
from safetensors.torch import save_file
from diffusers import SkyReelsV2DiffusionForcingPipeline, SkyReelsV2Transformer3DModel, UniPCMultistepScheduler
import diffusers.pipelines.skyreels_v2.pipeline_skyreels_v2_diffusion_forcing as dfm

pipe_dir, out = sys.argv[1], sys.argv[2]
frames, steps, long_frames, long_steps = (int(v) for v in (sys.argv[3:7] or [33, 20, 57, 12]))
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
prompt = ("A red fox trots through fresh snow in a quiet pine forest at sunrise, soft golden light falling "
          "between the trees, its breath visible in the cold air, cinematic, shallow depth of field.")
negative = "blurry, low quality, distorted, static, watermark, text"
W, H, G, SHIFT, FPS, L = 960, 544, 6.0, 8.0, 24, 512

pipe = SkyReelsV2DiffusionForcingPipeline.from_pretrained(pipe_dir, torch_dtype=torch.float32)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=SHIFT)
refs = {}


def ids_of(text):
    t = pipe.tokenizer([dfm.prompt_clean(text)], padding="max_length", max_length=L, truncation=True,
                       add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
    return t.input_ids[0][t.attention_mask[0].bool()]


refs["ids"], refs["neg_ids"] = ids_of(prompt), ids_of(negative)
t0 = time.time()
with torch.no_grad():
    pe, ne = pipe.encode_prompt(prompt=prompt, negative_prompt=negative, do_classifier_free_guidance=True,
                                max_sequence_length=L, device=torch.device("cpu"))
print(f"encode on the CPU {time.time() - t0:.1f} s", flush=True)
refs["embeds"], refs["neg_embeds"] = pe, ne
pipe.text_encoder = None
pipe.to("cuda")

draws, calls = [], []
orig_rt, orig_rl = dfm.randn_tensor, torch.randn_like


def rec_rt(*a, **kw):
    t = orig_rt(*a, **kw)
    draws.append(t.cpu())  # a copy: the pipeline updates its latents in place
    return t


def rec_rl(*a, **kw):
    t = orig_rl(*a, **kw)
    draws.append(t.cpu())
    return t


dfm.randn_tensor, torch.randn_like = rec_rt, rec_rl
fwd = pipe.transformer.forward
record = [True]


def rec_fwd(*a, **kw):
    o = fwd(*a, **kw)
    if record[0]:
        calls.append((kw["hidden_states"].cpu(), kw["timestep"].cpu(), o[0].cpu()))
    return o


pipe.transformer.forward = rec_fwd
step_t = []
meta = dict(prompt=prompt, negative_prompt=negative, width=W, height=H, guidance=G, shift=SHIFT, fps=FPS,
            max_sequence_length=L)


def run(name, **c):
    draws.clear(); calls.clear(); step_t.clear()
    t0 = [time.time()]

    def cb(p, i, t, kw):
        torch.cuda.synchronize(); now = time.time(); step_t.append(now - t0[0]); t0[0] = now
        return {}
    g = torch.Generator("cuda").manual_seed(42)
    with torch.no_grad():
        lat = pipe(prompt=None, prompt_embeds=pe.cuda(), negative_prompt_embeds=ne.cuda(), height=H, width=W,
                   guidance_scale=G, fps=FPS, max_sequence_length=L, generator=g, output_type="latent",
                   callback_on_step_end=cb, **c).frames
        torch.cuda.synchronize(); t1 = time.time()
        vae = pipe.vae
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(lat)
        std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(lat)
        vid = vae.decode(lat / std + mean, return_dict=False)[0]
        vid = (vid / 2 + 0.5).clamp(0, 1)
        torch.cuda.synchronize()
    print(f"{name}: {len(step_t)} steps, {sum(step_t[1:]) / max(1, len(step_t) - 1):.2f} s a step after the first, "
          f"decode {time.time() - t1:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    refs[f"{name}_latents"], refs[f"{name}_video"] = lat.cpu(), vid.cpu()
    for i, d in enumerate(draws):
        refs[f"{name}_draw_{i}"] = d
    meta[name] = dict(c, draws=len(draws), calls=len(calls), step_seconds=list(step_t))


run("short", num_frames=frames, base_num_frames=frames, num_inference_steps=steps)
for k, (x, t, o) in enumerate(calls):
    refs[f"short_in_{k}"], refs[f"short_t_{k}"], refs[f"short_out_{k}"] = x, t, o
record[0] = False
run("long", num_frames=long_frames, base_num_frames=frames, overlap_history=17, addnoise_condition=20,
    num_inference_steps=long_steps)

# The BF16 yardstick on the short run's inputs.
# (loaded as the BF16 pipeline loads it: the fp32-kept modules stay F32)
pipe.transformer = None
torch.cuda.empty_cache()
tb = SkyReelsV2Transformer3DModel.from_pretrained(pipe_dir, subfolder="transformer", torch_dtype=torch.bfloat16).cuda()
bf = [0, 1, steps - 1, steps, 2 * steps - 2, 2 * steps - 1]
meta["bf16_calls"] = bf
with torch.no_grad():
    for k in bf:
        emb = (pe if k % 2 == 0 else ne).cuda().to(torch.bfloat16)
        x = refs[f"short_in_{k}"].cuda().to(torch.bfloat16)
        o = tb(hidden_states=x, timestep=refs[f"short_t_{k}"].cuda(), encoder_hidden_states=emb,
                enable_diffusion_forcing=True, fps=[1], return_dict=False)[0]
        refs[f"bf16_out_{k}"] = o.float().cpu()
torch.randn_like = orig_rl
save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"), indent=1)
print("wrote", out)
