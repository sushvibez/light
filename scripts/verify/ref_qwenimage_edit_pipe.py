#!/usr/bin/env python3
"""End-to-end QwenImageEditPlusPipeline reference (Qwen-Image-Edit-2509 /
2511; diffusers + transformers, CPU, F32) for diffusion/qwenimage_edit_test.go.

    python scripts/verify/ref_qwenimage_edit_pipe.py <out_dir> <out.json>

Builds a seeded tiny pipeline - Qwen-Image-Edit-2509's processor (tokenizer
and image processor files only), a tiny Qwen2.5-VL text encoder with a
2-block vision tower (one windowed block, one full), a tiny
QwenImageTransformer2DModel and a tiny AutoencoderKLQwenImage - saves it,
reloads it and edits two condition images (written as edit-a.png and
edit-b.png beside out.json) for 3 steps at 128 x 96 with true CFG 4 from
explicit packed latents. The pipeline's image areas are shrunk (condition
112², VAE 128²) so the test runs in seconds; Light takes them as options.

transformers 5 builds Qwen2.5-VL's 3-axis MRoPE positions only when the call
carries mm_token_type_ids, which the pipeline does not pass, so its text
encoder would rotate the image tokens with plain 1-D positions; the models
were trained under transformers 4.55, which built them from the image
tokens. The text encoder's forward is wrapped to pass them.
"""
import json, os, shutil, sys

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file, save_file
import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus as pp
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageTransformer2DModel
from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

out_dir, out_json = sys.argv[1], sys.argv[2]
td = os.path.dirname(out_json)
repo = "Qwen/Qwen-Image-Edit-2509"
proc = AutoProcessor.from_pretrained(repo, subfolder="processor")
sched = FlowMatchEulerDiscreteScheduler.from_pretrained(repo, subfolder="scheduler")
pp.CONDITION_IMAGE_SIZE = 112 * 112
pp.VAE_IMAGE_SIZE = 128 * 128
D, Z = 16, 4

torch.manual_seed(201)
te = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(
    text_config=dict(vocab_size=152064, hidden_size=D, intermediate_size=32, num_hidden_layers=2,
                     num_attention_heads=2, num_key_value_heads=1, rms_norm_eps=1e-6, max_position_embeddings=1024,
                     rope_theta=1000000.0, rope_scaling={"type": "default", "mrope_section": [2, 1, 1]}),
    vision_config=dict(depth=2, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=D, patch_size=14,
                       spatial_merge_size=2, temporal_patch_size=2, window_size=112, fullatt_block_indexes=[1]),
    image_token_id=151655, video_token_id=151656, vision_start_token_id=151652, vision_end_token_id=151653,
    tie_word_embeddings=True)).eval()
with torch.no_grad():
    for name, p in te.named_parameters():
        p.copy_(1 + 0.2 * torch.randn_like(p)) if "norm" in name or "ln_q" in name else p.normal_(0, 0.1)
tr = QwenImageTransformer2DModel(patch_size=2, in_channels=4 * Z, out_channels=Z, num_layers=2, attention_head_dim=16,
                                 num_attention_heads=2, joint_attention_dim=D, axes_dims_rope=(4, 6, 6)).eval()
with torch.no_grad():
    for name, p in tr.named_parameters():
        p.copy_(1 + 0.2 * torch.randn_like(p)) if "norm" in name and p.dim() == 1 else p.normal_(0, 0.08)
torch.manual_seed(202)
vae = AutoencoderKLQwenImage(base_dim=4, z_dim=Z, dim_mult=[1, 2, 2, 2], num_res_blocks=1, attn_scales=[],
                             temperal_downsample=[False, True, True], latents_mean=(0.1 * torch.randn(Z)).tolist(),
                             latents_std=(1 + 0.2 * torch.rand(Z)).tolist()).eval()
with torch.no_grad():
    for name, p in vae.named_parameters():
        p.copy_(1 + 0.2 * torch.randn_like(p)) if "gamma" in name else p.normal_(0, 0.15)

pipe = pp.QwenImageEditPlusPipeline(scheduler=sched, vae=vae, text_encoder=te, tokenizer=proc.tokenizer,
                                    processor=proc, transformer=tr)
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
pipe.save_pretrained(out_dir, safe_serialization=True)
for sub in ("processor", "tokenizer"):  # Light reads the Hub's; keep the fixture small
    shutil.rmtree(os.path.join(out_dir, sub), ignore_errors=True)
os.makedirs(os.path.join(out_dir, "processor"))
shutil.copy(hf_hub_download(repo, "processor/preprocessor_config.json"), os.path.join(out_dir, "processor"))
for f in os.listdir(os.path.join(out_dir, "text_encoder")):  # BF16 weights: a smaller fixture
    if f.endswith(".safetensors"):
        f = os.path.join(out_dir, "text_encoder", f)
        save_file({k: v.to(torch.bfloat16) for k, v in load_file(f).items()}, f, metadata={"format": "pt"})
pipe = pp.QwenImageEditPlusPipeline(
    scheduler=sched, vae=AutoencoderKLQwenImage.from_pretrained(os.path.join(out_dir, "vae")).eval(),
    text_encoder=Qwen2_5_VLForConditionalGeneration.from_pretrained(os.path.join(out_dir, "text_encoder"),
                                                                    torch_dtype=torch.float32).eval(),
    tokenizer=proc.tokenizer, processor=proc,
    transformer=QwenImageTransformer2DModel.from_pretrained(os.path.join(out_dir, "transformer")).eval())

te_forward = pipe.text_encoder.forward
def with_mm_types(*a, **k):
    if k.get("pixel_values") is not None and k.get("mm_token_type_ids") is None:
        k["mm_token_type_ids"] = (k["input_ids"] == pipe.text_encoder.config.image_token_id).int()
    return te_forward(*a, **k)
pipe.text_encoder.forward = with_mm_types

rng = np.random.default_rng(203)
def picture(w, h, a):
    yy, xx = np.mgrid[0:h, 0:w]
    g = np.stack([128 + 100 * np.sin(xx / (5.0 + a)), 90 + yy, 200 - 1.5 * xx], -1) + rng.integers(0, 40, (h, w, 3))
    return Image.fromarray(np.clip(g, 0, 255).astype(np.uint8), "RGB")
imgs = [picture(120, 90, 0), picture(80, 100, 3)]
imgs[0].save(os.path.join(td, "edit-a.png"))
imgs[1].save(os.path.join(td, "edit-b.png"))

H, W = 96, 128
prompt, negative = "put the stripes of picture 2 on picture 1", " "
torch.manual_seed(204)
noise = torch.randn(1, Z, 1, H // 8, W // 8)
latents = pipe._pack_latents(noise[:, :, 0], 1, Z, H // 8, W // 8)

encodes = []
orig_encode = pipe.encode_prompt
def spy_encode(*a, **k):
    e, m = orig_encode(*a, **k)
    encodes.append(e.detach().clone())
    return e, m
pipe.encode_prompt = spy_encode
calls = []
orig = pipe.transformer.forward
def spy(*a, **k):
    o = orig(*a, **k)
    calls.append((o[0].detach().clone(), k["img_shapes"], k["timestep"].item()))
    return o
pipe.transformer.forward = spy
with torch.no_grad():
    img = pipe(image=imgs, prompt=prompt, negative_prompt=negative, true_cfg_scale=4.0, height=H, width=W,
               num_inference_steps=3, latents=latents, output_type="pt").images
r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
inp = proc(text=["x"], images=[pipe.image_processor.resize(i, *reversed(pp.calculate_dimensions(112 * 112, i.size[0] / i.size[1])))
                                for i in imgs], return_tensors="pt")
print("embeds", [tuple(e.shape) for e in encodes], "shapes", calls[0][1], "grids", inp["image_grid_thw"].tolist(),
      "image", tuple(img.shape), img.mean().item())
json.dump({"prompt": prompt, "negative": negative, "width": W, "height": H, "steps": 3, "true_cfg": 4.0,
           "condition_area": 112 * 112, "vae_area": 128 * 128,
           "latents": r(latents), "latents_shape": list(latents.shape),
           "embeds": r(encodes[0][0]), "embeds_shape": list(encodes[0][0].shape),
           "neg_embeds": r(encodes[1][0]), "neg_embeds_shape": list(encodes[1][0].shape),
           "img_shapes": calls[0][1][0], "grids": inp["image_grid_thw"].tolist(),
           "sigmas": [c[2] for c in calls[::2]],
           "v_cond0": r(calls[0][0][0][:latents.shape[1]]), "v_neg0": r(calls[1][0][0][:latents.shape[1]]),
           "image": r(img[0]), "image_shape": list(img[0].shape)}, open(out_json, "w"))
