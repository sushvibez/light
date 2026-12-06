#!/usr/bin/env python3
"""Qwen-Image-Edit with a few-step LoRA (Lightning's layout and schedule):
diffusers reference for diffusion/qwenimage_edit_test.go.

    python scripts/verify/ref_qwenimage_edit_lora.py <tiny pipe dir> <lora.safetensors> <out.json>

Loads the tiny pipeline ref_qwenimage_edit_pipe.py wrote, writes a seeded
random LoRA the way lightx2v/Qwen-Image-Edit-2511-Lightning stores one
(diffusers module names, lora_down / lora_up / alpha, rank 4, alpha 2: a
0.5 scale), every attention and MLP linear of both blocks plus img_mod.1 and
txt_mod.1, loads it with load_lora_weights, and edits edit-a.png and
edit-b.png for 2 steps at true CFG 1 on Lightning's scheduler (exponential
shift 3 at every size, no shift_terminal), from explicit packed latents.
"""
import json, math, os, sys

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import save_file
import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus as pp
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageTransformer2DModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

pipe_dir, lora_path, out_json = sys.argv[1:4]
td = os.path.dirname(out_json)
proc = AutoProcessor.from_pretrained("Qwen/Qwen-Image-Edit-2509", subfolder="processor")
pp.CONDITION_IMAGE_SIZE = 112 * 112
pp.VAE_IMAGE_SIZE = 128 * 128
sched = FlowMatchEulerDiscreteScheduler.from_config({
    "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False, "max_image_seq_len": 8192,
    "max_shift": math.log(3), "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
    "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
    "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False})
tr = QwenImageTransformer2DModel.from_pretrained(os.path.join(pipe_dir, "transformer")).eval()

torch.manual_seed(301)
R, ALPHA = 4, 2.0
lora = {}
mods = {}
for name, m in tr.named_modules():
    if not isinstance(m, torch.nn.Linear) or not name.startswith("transformer_blocks."):
        continue
    leaf = name.split(".", 2)[2]
    if leaf.startswith(("attn.", "img_mlp.", "txt_mlp.")) or leaf in ("img_mod.1", "txt_mod.1"):
        mods[name] = m
for name, m in sorted(mods.items()):
    lora[name + ".lora_down.weight"] = (0.3 * torch.randn(R, m.in_features)).to(torch.bfloat16)
    lora[name + ".lora_up.weight"] = (0.3 * torch.randn(m.out_features, R)).to(torch.bfloat16)
    lora[name + ".alpha"] = torch.tensor(ALPHA, dtype=torch.bfloat16)
save_file(lora, lora_path)

pipe = pp.QwenImageEditPlusPipeline(
    scheduler=sched, vae=AutoencoderKLQwenImage.from_pretrained(os.path.join(pipe_dir, "vae")).eval(),
    text_encoder=Qwen2_5_VLForConditionalGeneration.from_pretrained(os.path.join(pipe_dir, "text_encoder"),
                                                                    torch_dtype=torch.float32).eval(),
    tokenizer=proc.tokenizer, processor=proc, transformer=tr)
pipe.load_lora_weights(lora_path)
te_forward = pipe.text_encoder.forward
def with_mm_types(*a, **k):
    if k.get("pixel_values") is not None and k.get("mm_token_type_ids") is None:
        k["mm_token_type_ids"] = (k["input_ids"] == pipe.text_encoder.config.image_token_id).int()
    return te_forward(*a, **k)
pipe.text_encoder.forward = with_mm_types

imgs = [Image.open(os.path.join(td, n)).convert("RGB") for n in ("edit-a.png", "edit-b.png")]
H, W, Z = 96, 128, 4
prompt = "put the stripes of picture 2 on picture 1"
torch.manual_seed(304)
noise = torch.randn(1, Z, 1, H // 8, W // 8)
latents = pipe._pack_latents(noise[:, :, 0], 1, Z, H // 8, W // 8)
calls = []
orig = pipe.transformer.forward
def spy(*a, **k):
    o = orig(*a, **k)
    calls.append((o[0].detach().clone(), k["timestep"].item()))
    return o
pipe.transformer.forward = spy
with torch.no_grad():
    img = pipe(image=imgs, prompt=prompt, true_cfg_scale=1.0, height=H, width=W, num_inference_steps=2,
               latents=latents, output_type="pt").images
r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
print("calls", len(calls), "sigmas", [c[1] for c in calls], "image", tuple(img.shape), img.mean().item())
json.dump({"prompt": prompt, "width": W, "height": H, "steps": 2, "shift": 3.0,
           "condition_area": 112 * 112, "vae_area": 128 * 128, "lora_scale": ALPHA / R,
           "latents": r(latents), "latents_shape": list(latents.shape),
           "sigmas": [c[1] for c in calls], "v0": r(calls[0][0][0][:latents.shape[1]]),
           "image": r(img[0]), "image_shape": list(img[0].shape)}, open(out_json, "w"))
