"""Real-weight reference for Muse Glimmer 1.5 image chat.

Loads meta-models/Muse-Glimmer-1.5-30B with transformers (BF16 on the GPU),
asks "Describe this image in one sentence." about COCO val2017
000000039769.jpg (two cats) and writes to <out_dir>:
  image.png          the photo as given to Light
  pixels.f32         the processor's patches (N, 1176)
  features.f32       the image path's features with the vision tower,
                     adapter and projection in F32 (N/4, hidden)
  features_bf16.f32  the same in BF16 (the model as released)
  ref.json           repo, question, grid, the expanded prompt ids, the
                     rendered text, 32 greedy tokens with the image path in
                     F32 (as Light runs it) and in BF16, and their text

Usage: python -I ref_muse_glimmer_15_image_real.py <out_dir>
"""

import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

REPO = "meta-models/Muse-Glimmer-1.5-30B"
QUESTION = "Describe this image in one sentence."
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
N = 32

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
img = Image.open(io.BytesIO(urllib.request.urlopen(IMAGE_URL).read())).convert("RGB")
img.save(out / "image.png")
img = Image.open(out / "image.png").convert("RGB")

proc = AutoProcessor.from_pretrained(REPO)
model = MuseGlimmerForConditionalGeneration.from_pretrained(REPO, dtype=torch.bfloat16, device_map="cuda").eval()
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
enc = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
grid = enc["image_grid_thw"]
pixels = enc["pixel_values"]
enc["pixel_values"].float().cpu().numpy().tofile(out / "pixels.f32")

inner = model.model
with torch.inference_mode():
    bf = torch.cat(inner.get_image_features(pixels.to(torch.bfloat16), grid).pooler_output)
    bf.float().cpu().numpy().tofile(out / "features_bf16.f32")
    out_ids = model.generate(**enc, do_sample=False, max_new_tokens=N)
greedy = out_ids[0, enc["input_ids"].shape[1]:].tolist()
reply = proc.tokenizer.decode(greedy, skip_special_tokens=True)
print("reply:", reply)

# The image path again with its weights in F32.
for mod in (inner.vision_tower, inner.vision_adapter, inner.vision_projection, inner.perception_emb_norm):
    mod.float()
vt = inner.vision_tower
names = {"embed": vt.patch_embedder, "ln_pre": vt.ln_pre, "ln_post": vt.ln_post}
for i in (0, 1, 3, 49):
    names[f"layer.{i}"] = vt.layers[i]
stages = {}
hooks = [mod.register_forward_hook(lambda m, a, o, n=n: stages.__setitem__(n, (o[0] if isinstance(o, tuple) else o).float().cpu()))
         for n, mod in names.items()]
with torch.inference_mode():
    f32 = torch.cat(inner.get_image_features(pixels.float(), grid).pooler_output)
for h in hooks:
    h.remove()
from safetensors.torch import save_file
save_file({k: v.contiguous() for k, v in stages.items()}, str(out / "stages.safetensors"))
print("stages", {k: tuple(v.shape) for k, v in stages.items()})
f32.float().cpu().numpy().tofile(out / "features.f32")
rel = float((bf.float() - f32).norm() / f32.norm())

# Generate again with the image path in F32 (its features are cast to the
# BF16 embeddings), the setting Light runs.
pixels32 = enc["pixel_values"].float()
with torch.inference_mode():
    out32 = model.generate(**{**enc, "pixel_values": pixels32}, do_sample=False, max_new_tokens=N)
greedy32 = out32[0, enc["input_ids"].shape[1]:].tolist()
reply32 = proc.tokenizer.decode(greedy32, skip_special_tokens=True)
print("reply (F32 image path):", reply32)
print("features", tuple(f32.shape), "bf16 vs f32 rel", rel)

json.dump({
    "repo": REPO, "question": QUESTION, "grid": grid[0].tolist(), "text": text,
    "ids": enc["input_ids"][0].tolist(), "features_shape": list(f32.shape),
    "greedy_bf16": greedy, "greedy_bf16_text": reply, "bf16_vs_f32": rel,
    "greedy": greedy32, "greedy_text": reply32,
}, open(out / "ref.json", "w"), indent=1)
