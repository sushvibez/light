"""Real-weight reference for Muse Glimmer 1.5 video chat.

Draws a 4 s clip at 8 fps (480x360: a red ball rolling left to right over
grass under a blue sky), loads meta-models/Muse-Glimmer-1.5-30B with
transformers (BF16 on the GPU, the vision path cast to F32 as Light runs it),
asks QUESTION about the clip and writes to <out_dir>:
  frames.npy     the clip (uint8, T H W 3) as given to both
  frames/        the clip as PNG files (for an ffmpeg-encoded copy)
  pixels.f32     the processor's patches (N, 1176)
  features.f32   the video features (vision path in F32)
  logits.f32     the last prompt position's logits
  ref.json       repo, question, fps, grid, the expanded prompt ids, the
                 rendered text, N greedy tokens and their text

Usage: python -I ref_muse_glimmer_15_video_real.py <out_dir>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

REPO = "meta-models/Muse-Glimmer-1.5-30B"
QUESTION = "Describe what happens in this video in one sentence."
FPS, T, H, W = 8.0, 32, 360, 480
N = 32

out = Path(sys.argv[1])
(out / "frames").mkdir(parents=True, exist_ok=True)
yy, xx = np.mgrid[0:H, 0:W]
frames = np.zeros((T, H, W, 3), np.uint8)
for t in range(T):
    sky = yy < 230
    f = frames[t]
    f[sky] = np.stack([110 + yy[sky] // 6, 160 + yy[sky] // 8, np.full(sky.sum(), 235)], -1)
    f[~sky] = np.stack([60 + (xx[~sky] * 7 + yy[~sky] * 3) % 23, 150 + (xx[~sky] * 5) % 31, 50 + yy[~sky] % 17], -1)
    cx, cy, r = 40 + t * 13, 200, 34
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ball = d2 < r * r
    shade = np.clip(255 - np.sqrt(d2[ball]) * 2.5, 120, 255).astype(np.uint8)
    f[ball] = np.stack([shade, (shade // 8), (shade // 8)], -1)
    Image.fromarray(f).save(out / "frames" / f"f{t:03d}.png")
np.save(out / "frames.npy", frames)

proc = AutoProcessor.from_pretrained(REPO)
model = MuseGlimmerForConditionalGeneration.from_pretrained(REPO, dtype=torch.bfloat16, device_map="cuda").eval()
inner = model.model
for mod in (inner.vision_tower, inner.vision_adapter, inner.vision_projection, inner.perception_emb_norm):
    mod.float()

msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": QUESTION}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
enc = proc(text=[text], videos=[frames], video_metadata=[{"total_num_frames": T, "fps": FPS}],
           return_tensors="pt").to("cuda")
enc.pop("video_metadata", None)
enc["pixel_values_videos"] = enc["pixel_values_videos"].float()
grid = enc["video_grid_thw"]
print("grid", grid.tolist(), "prompt", enc["input_ids"].shape)
enc["pixel_values_videos"].cpu().numpy().tofile(out / "pixels.f32")

with torch.inference_mode():
    feats = torch.cat(inner.get_video_features(enc["pixel_values_videos"], grid).pooler_output)
    feats.float().cpu().numpy().tofile(out / "features.f32")
    logits = model(**enc).logits[0, -1].float()
    logits.cpu().numpy().tofile(out / "logits.f32")
    ids = model.generate(**enc, do_sample=False, max_new_tokens=N)
greedy = ids[0, enc["input_ids"].shape[1]:].tolist()
reply = proc.tokenizer.decode(greedy, skip_special_tokens=True)
print("reply:", reply)
json.dump({
    "repo": REPO, "question": QUESTION, "fps": FPS, "grid": grid[0].tolist(), "text": text,
    "ids": enc["input_ids"][0].tolist(), "features_shape": list(feats.shape),
    "greedy": greedy, "greedy_text": reply,
}, open(out / "ref.json", "w"), indent=1)
