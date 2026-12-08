#!/usr/bin/env python3
"""Kandinsky 6.0 on its real weights: diffusers' Kandinsky6TI2VAPipeline
(BF16, model CPU offload, so an 80 GB GPU is enough), text to video with
sound, for diffusion/kandinsky6_real_test.go.

    python kandinsky6_check.py <pipeline folder> <out dir>

Saves to <out dir>/ref.safetensors: the prompt encodings (embeds: the
Qwen2.5-VL states past the template, pooled: CLIP), the starting noise in
Light's layouts (noise (1, T, h, w, C), anoise (1, L, C)), the video
latents after every step (stepN), the final video and audio latents, the
frames (1, 3, F, H, W) in [0, 1] and the waveform; ref.json holds the
settings and per-step times, and ref.mp4 the reference frames.
"""
import json, math, os, sys, time
import torch
from safetensors.torch import save_file
from diffusers import Kandinsky6TI2VAPipeline
from diffusers.utils import export_to_video

model, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
PROMPT = ("A red fox trots through fresh snow at golden hour, pauses, turns its head toward the camera and "
          "breathes out a small cloud of vapor. Low camera angle, soft rim light, nature documentary. "
          "<AUDCAP>Soft crunch of paws on snow, a light wind.<ENDAUDCAP>")
W, H, F, FPS, STEPS, G = 768, 512, 121, 24.0, 10, 1.0
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

pipe = Kandinsky6TI2VAPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
print("loaded", type(pipe.transformer).__name__, flush=True)

T = (F - 1) // pipe.vae_scale_factor_temporal + 1
h, w = H // pipe.vae_scale_factor_spatial, W // pipe.vae_scale_factor_spatial
C = pipe.vae.config.latent_channels
CA = pipe.transformer.config.in_audio_dim
L = math.ceil(((T - 1) * pipe.vae_scale_factor_temporal + 1) / FPS * pipe.audio_sample_rate / pipe.audio_latent_hop_length)
g = torch.Generator().manual_seed(42)
noise = torch.randn(1, T, h, w, C, generator=g)
anoise = torch.randn(1, L, CA, generator=g)

with torch.no_grad():
    pe, pp, pm, *_ = pipe.encode_prompt(PROMPT, do_classifier_free_guidance=False, device="cuda", dtype=torch.bfloat16)
n = int(pm.sum()) if pm is not None else pe.shape[1]
refs = {"noise": noise.contiguous(), "anoise": anoise.contiguous(),
        "embeds": pe[:, :n].float().cpu().contiguous(), "pooled": pp.float().cpu().contiguous()}
secs, t0 = [], [time.time()]

def step(p, i, t, kw):
    torch.cuda.synchronize()
    secs.append(time.time() - t0[0])
    refs[f"step{i}"] = kw["latents"][:, :T].float().cpu().contiguous()
    refs[f"astep{i}"] = kw["audio_latents"].permute(0, 2, 1).float().cpu().contiguous()
    print(f"step {i}: t {float(t):.1f}, {secs[-1]:.1f} s", flush=True)
    t0[0] = time.time()
    return {}

with torch.no_grad():
    lat, alat = pipe(prompt=PROMPT, height=H, width=W, num_frames=F, frame_rate=FPS, num_inference_steps=STEPS,
                     guidance_scale=G, latents=noise.permute(0, 4, 1, 2, 3), audio_latents=anoise.permute(0, 2, 1),
                     output_type="latent", return_dict=False, callback_on_step_end=step,
                     callback_on_step_end_tensor_inputs=["latents", "audio_latents"])
    refs["latents"] = lat.permute(0, 2, 3, 4, 1).float().cpu().contiguous()
    refs["alatents"] = alat.permute(0, 2, 1).float().cpu().contiguous()
    t1 = time.time()
    video = pipe.vae.decode(lat.to("cuda", pipe.vae.dtype) / pipe.vae.config.scaling_factor).sample
    video = (video.float() / 2 + 0.5).clamp(0, 1)
    mel = pipe.audio_vae.decode(alat.to("cuda", pipe.audio_vae.dtype) / pipe.audio_vae.config.scaling_factor).sample
    wav = pipe.vocoder(mel).sample[:, 0].float()
    decode_s = time.time() - t1
refs["video"] = video.cpu().contiguous()
refs["wav"] = wav.cpu().contiguous()
save_file(refs, os.path.join(out, "ref.safetensors"))
frames = list(video[0].permute(1, 2, 3, 0).cpu().numpy())
export_to_video(frames, os.path.join(out, "ref.mp4"), fps=int(FPS))
json.dump({"prompt": PROMPT, "width": W, "height": H, "frames": F, "fps": FPS, "steps": STEPS, "guidance": G,
           "prompt_tokens": n, "latent": [T, h, w, C], "audio_latent": [L, CA], "step_seconds": secs,
           "decode_seconds": decode_s}, open(os.path.join(out, "ref.json"), "w"), indent=1)
print("wrote", out, "video", tuple(video.shape), "wav", tuple(wav.shape), flush=True)
