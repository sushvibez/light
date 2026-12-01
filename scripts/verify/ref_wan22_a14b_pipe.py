#!/usr/bin/env python3
"""Tiny two-expert Wan2.2 A14B references (diffusers 0.42.1, CPU, F32) for
diffusion/wan22_a14b_test.go.

    python -I scripts/verify/ref_wan22_a14b_pipe.py

Builds two pipeline folders under diffusion/testdata with their tiny DiT
experts (random, seeded; the test links in the tiny UMT5 of
models/testdata/umt5-tiny and the tiny Wan2.1 VAE of
models/testdata/wan-vae-tiny/wan21: z 4, 4 x 8 x 8):

  wan22-a14b-tiny-pipe      WanPipeline, boundary_ratio 0.875 (as
                            Wan-AI/Wan2.2-T2V-A14B-Diffusers), in_channels 4;
  wan22-a14b-i2v-tiny-pipe  WanImageToVideoPipeline without an image
                            encoder, boundary_ratio 0.9 (as
                            Wan-AI/Wan2.2-I2V-A14B-Diffusers), in_channels
                            12 = 4 latents + 4 mask + 4 image-latent channels;

flow UniPC at shift 3, so 4 steps run t = 999, 900 on `transformer` and
750, 500 on `transformer_2` (t = 900 >= 0.9 · 1000 stays on the first
expert for the I2V pipeline too). Each folder also holds fp8/transformer
and fp8/transformer_2: the experts cast by make_wan_fp8_real.py (blocks'
weights F8E4M3 with per-tensor scales).

diffusion/testdata/wan22-a14b-tiny.ref.safetensors, from fixed prompt ids
and saved noise at 96 x 64, 9 frames, 4 steps, guidance 5 / guidance_2 3:

  t2v_latents, t2v_video, t2v_step{i}   text-to-video, the latents after
                                        each step;
  i2v_latents, i2v_video, i2v_step{i}   image-to-video from
                                        diffusion/testdata/wan22-tiny-image.png;
  i2v_condition                         [mask, image latent] (1, 8, 3, 8, 12);
  t2v_fp8_latents, i2v_fp8_latents      the same runs with the FP8 experts'
                                        dequantized weights (F32 compute);
  experts_t2v, experts_i2v              the expert each step ran (1 or 2).
"""
import json, os, shutil, sys

import torch
from PIL import Image
from safetensors.torch import save_file
from diffusers import (AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanPipeline,
                       WanTransformer3DModel)
from transformers import UMT5EncoderModel

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from make_wan_fp8_real import convert  # noqa: E402

root = os.path.join(here, "..", "..")
td = os.path.join(root, "models", "testdata")
dd = os.path.join(root, "diffusion", "testdata")
te = UMT5EncoderModel.from_pretrained(os.path.join(td, "umt5-tiny")).eval()
vae = AutoencoderKLWan.from_pretrained(os.path.join(td, "wan-vae-tiny", "wan21")).eval()


def scheduler():
    return UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000,
                                   flow_shift=3.0)


def expert(seed, in_ch):
    torch.manual_seed(seed)
    m = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=in_ch,
                              out_channels=4, text_dim=64, freq_dim=256, ffn_dim=48, num_layers=2, cross_attn_norm=True,
                              qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024).eval()
    with torch.no_grad():
        for p in m.parameters():  # norms and tables off their defaults
            p.add_(torch.randn_like(p) * 0.05)
    return m


L = 16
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


FR, HH, WW, STEPS = 9, 64, 96, 4
torch.manual_seed(7)
lat = torch.randn(1, 4, (FR - 1) // 4 + 1, HH // 8, WW // 8)
kw = dict(prompt_embeds=embeds(ids), negative_prompt_embeds=embeds(neg), height=HH, width=WW, num_frames=FR,
          num_inference_steps=STEPS, guidance_scale=5.0, guidance_scale_2=3.0, max_sequence_length=L)
refs = {"ids": torch.tensor(ids), "neg_ids": torch.tensor(neg), "init": lat.clone()}
img = Image.open(os.path.join(dd, "wan22-tiny-image.png")).convert("RGB")  # 96 x 64 (ref_wan22_pipe.py)


def dequantized(folder, like):
    """An expert with the FP8 folder's weights widened (codes · scale)."""
    from safetensors.torch import load_file
    import glob
    sd = {}
    for f in glob.glob(os.path.join(folder, "*.safetensors")):
        sd.update(load_file(f))
    out = {}
    for k, v in sd.items():
        if k.endswith(".weight_scale"):
            continue
        if v.dtype == torch.float8_e4m3fn:
            v = v.float() * sd[k[: -len(".weight")] + ".weight_scale"].float()
        out[k] = v.float()
    m = WanTransformer3DModel.from_config(like.config).eval()
    m.load_state_dict(out)
    return m


def run(name, cls, in_ch, boundary, seeds, extra):
    d = os.path.join(dd, f"wan22-a14b{'-i2v' if extra else ''}-tiny-pipe")
    t1, t2 = expert(seeds[0], in_ch), expert(seeds[1], in_ch)
    args = dict(tokenizer=None, text_encoder=te, vae=vae, scheduler=scheduler(), transformer=t1, transformer_2=t2,
                boundary_ratio=boundary)
    if cls is WanImageToVideoPipeline:
        args.update(image_encoder=None, image_processor=None)
    pipe = cls(**args)
    if os.path.exists(d):
        shutil.rmtree(d)
    pipe.save_pretrained(d, safe_serialization=True)
    steps, experts = {}, []

    def on_step(p, i, t, cb):
        steps[i] = cb["latents"].clone()
        experts.append(1 if t >= boundary * 1000 else 2)
        return cb

    with torch.no_grad():
        refs[name + "_latents"] = pipe(latents=lat.clone(), output_type="latent", callback_on_step_end=on_step,
                                       **extra, **kw).frames
        refs[name + "_video"] = pipe(latents=lat.clone(), output_type="pt", **extra, **kw).frames.permute(0, 2, 1, 3, 4)
    for i, s in steps.items():
        refs[f"{name}_step{i}"] = s
    refs["experts_" + name] = torch.tensor(experts[:STEPS])
    print(name, "experts", experts[:STEPS], "timesteps", pipe.scheduler.timesteps.tolist())
    # FP8 experts (make_wan_fp8_real.py) and the run on their dequantized weights.
    for sub in ("transformer", "transformer_2"):
        convert(d, sub, os.path.join(d, "fp8", sub))
    pipe.transformer = dequantized(os.path.join(d, "fp8", "transformer"), t1)
    pipe.transformer_2 = dequantized(os.path.join(d, "fp8", "transformer_2"), t2)
    with torch.no_grad():
        refs[name + "_fp8_latents"] = pipe(latents=lat.clone(), output_type="latent", **extra, **kw).frames
    if extra:
        image = pipe.video_processor.preprocess(img, height=HH, width=WW).float()
        _, cond = pipe.prepare_latents(image, 1, 4, HH, WW, FR, torch.float32, "cpu", None, lat.clone())
        refs[name + "_condition"] = cond
    # The weights of the UMT5 and VAE are the models/testdata fixtures: the test links them in.
    for sub in ("text_encoder", "vae"):
        shutil.rmtree(os.path.join(d, sub))


run("t2v", WanPipeline, 4, 0.875, (21, 22), {})
run("i2v", WanImageToVideoPipeline, 12, 0.9, (23, 24), {"image": img})
for k, v in refs.items():
    refs[k] = v.contiguous()
    print(k, tuple(v.shape))
save_file(refs, os.path.join(dd, "wan22-a14b-tiny.ref.safetensors"))
