#!/usr/bin/env python3
"""diffusers' Kandinsky6TI2VAPipeline (0.42) built from tiny random parts,
for diffusion/kandinsky6_test.go. The Qwen2.5-VL text encoder is the
Qwen-Image-Edit tiny one; the tokenizers are the cached real ones
(Qwen-Image-Edit-2509's processor, openai/clip-vit-large-patch14).
Cases: text-to-video with audio (guidance 1); image-to-video with audio,
guidance 2 and the default negative prompt. 3 PiFlow steps, 48x32, 9
frames, given noise. Saves the prompt encodings, final latents, frames and
waveform per case.
    python scripts/verify/ref_kandinsky6_pipe.py
"""
import glob, json, os, shutil
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
from diffusers import (AutoencoderKLHunyuanVideo, Kandinsky6TI2VAPipeline, Kandinsky6Transformer3DModel, MMAudioVAE,
                       MMAudioVocoder, PiflowScheduler)

import diffusers.pipelines.kandinsky6.pipeline_kandinsky6_ti2va as k6p
# The pipeline samples the image's latent (mean + std·noise); Light takes
# the mean (the reference does too, to compare the rest exactly).
k6p.retrieve_latents = lambda out, generator=None, sample_mode="sample": out.latent_dist.mode()

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..", "..")
out = os.path.join(root, "diffusion", "testdata", "kandinsky6-tiny-pipe")
hub = os.path.expanduser("~/.cache/huggingface/hub")
qproc = glob.glob(os.path.join(hub, "models--Qwen--Qwen-Image-Edit-2509", "snapshots", "*", "processor"))[0]
clipdir = glob.glob(os.path.join(hub, "models--openai--clip-vit-large-patch14", "snapshots", "*"))[0]
qenc = os.path.join(root, "diffusion", "testdata", "qwenimage-edit-tiny-pipe", "text_encoder")
shutil.rmtree(out, ignore_errors=True)
torch.manual_seed(0)

def rand(m, s=0.3):
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(torch.randn_like(p) * (0.1 if "alpha" in n or "beta" in n else s))
    return m.float().eval()

tr = rand(Kandinsky6Transformer3DModel(
    in_visual_dim=4, out_visual_dim=40, in_text_dim=16, in_text_dim2=8, time_dim=16, patch_size=(1, 2, 2), model_dim=16,
    ff_dim=32, num_text_blocks=1, num_visual_blocks=2, axes_dims=(2, 2, 4), visual_cond=True, in_audio_dim=4,
    out_audio_dim=40, model_dim_a=16, time_dim_a=12, ff_dim_a=24, axes_dims_a=(2, 2, 4), audio_freqs_scaling=0.144,
    scale_factor=(1.0, 2.0, 2.0), text_token_padding=True, ca_rope=True, cross_gates=True, fix_modulation=True,
    visual_token_type_num_embeddings=2), 0.2)
vae = rand(AutoencoderKLHunyuanVideo(latent_channels=4, block_out_channels=(8, 8, 16, 16), layers_per_block=1,
                                     norm_num_groups=4), 0.2)
avae = rand(MMAudioVAE(mel_bins=8, latent_channels=4, hidden_channels=8, channel_multipliers=(1, 2, 4),
                       layers_per_block=1, n_fft=1024, hop_length=512))
voc = rand(MMAudioVocoder(num_mels=8, upsample_initial_channel=16, upsample_rates=(4, 2), upsample_kernel_sizes=(8, 4),
                          resblock_kernel_sizes=(3, 5), resblock_dilation_sizes=((1, 3), (1, 2))))
with torch.no_grad():
    voc.conv_post.weight.mul_(0.01)
clip = rand(CLIPTextModel(CLIPTextConfig(vocab_size=49408, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                         num_attention_heads=2, max_position_embeddings=77, hidden_act="quick_gelu",
                                         projection_dim=8)), 0.3)
sched = PiflowScheduler(shift=5.0, n_grid=10, eps=1e-6, final_step_size_scale=0.5, num_policy_substeps=128)
qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(qenc, torch_dtype=torch.float32).eval()
pipe = Kandinsky6TI2VAPipeline(transformer=tr, vae=vae, text_encoder=qwen, tokenizer=Qwen2_5_VLProcessor.from_pretrained(qproc),
                               text_encoder_2=clip, tokenizer_2=CLIPTokenizer.from_pretrained(clipdir), scheduler=sched,
                               audio_vae=avae, vocoder=voc)
for name, m in [("transformer", tr), ("vae", vae), ("vocoder", voc)]:
    m.save_pretrained(os.path.join(out, name), safe_serialization=True)
os.makedirs(os.path.join(out, "audio_vae"))
save_file({k: v.contiguous() for k, v in avae.state_dict().items()}, os.path.join(out, "audio_vae", "diffusion_pytorch_model.safetensors"))
json.dump({"_class_name": "MMAudioVAE", "downsample_factor": 1024, "mode": "44k", "sample_rate": 44100,
           "scaling_factor": 0.417}, open(os.path.join(out, "audio_vae", "config.json"), "w"))
clip.save_pretrained(os.path.join(out, "text_encoder_2"), safe_serialization=True)
sched.save_pretrained(os.path.join(out, "scheduler"))
json.dump({"_class_name": "Kandinsky6TI2VAPipeline", "scheduler": ["diffusers", "PiflowScheduler"],
           "transformer": ["diffusers", "Kandinsky6Transformer3DModel"]}, open(os.path.join(out, "model_index.json"), "w"))

prompt = "a red fox walks through deep snow, the camera tracks it"
T, h, w, L = 3, 4, 6, 17
refs, meta = {}, {"prompt": prompt, "steps": 3, "width": 48, "height": 32, "frames": 9, "cases": []}
image = Image.open(os.path.join(root, "diffusion", "testdata", "edit-a.png")).convert("RGB")
for case, img, g in [("t2v", None, 1.0), ("i2v", image, 2.0)]:
    noise = torch.randn(1, 4, T, h, w)
    anoise = torch.randn(1, 4, L)
    with torch.no_grad():
        pe, pp, pm, *_ = pipe.encode_prompt(prompt, do_classifier_free_guidance=False, device="cpu", dtype=torch.float32)
        n = int(pm.sum()) if pm is not None else pe.shape[1]
        lat, alat = pipe(prompt=prompt, image=img, height=32, width=48, num_frames=9, frame_rate=24.0,
                         num_inference_steps=3, guidance_scale=g, latents=noise, audio_latents=anoise,
                         output_type="latent", return_dict=False)
        video = vae.decode(lat / vae.config.scaling_factor).sample
        mel = avae.decode(alat / avae.config.scaling_factor).sample
        wav = voc(mel).sample[:, 0]
    refs.update({f"{case}_noise": noise.permute(0, 2, 3, 4, 1).contiguous(), f"{case}_anoise": anoise.permute(0, 2, 1).contiguous(),
                 f"{case}_latents": lat.permute(0, 2, 3, 4, 1).contiguous(), f"{case}_alatents": alat.permute(0, 2, 1).contiguous(),
                 f"{case}_video": video.contiguous(), f"{case}_wav": wav.contiguous()})
    if case == "t2v":
        refs["embeds"], refs["pooled"] = pe[:, :n].contiguous(), pp.contiguous()
    meta["cases"].append({"name": case, "image": img is not None, "guidance": g})
    print(case, tuple(lat.shape), tuple(alat.shape), tuple(video.shape), tuple(wav.shape), "unclipped", int((wav.abs() < 0.999).sum()))
print("prompt tokens", n)
save_file(refs, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"), indent=1)
