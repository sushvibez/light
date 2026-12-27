"""Tiny references for Light's Muse Glimmer 1.5 video path.

Runs transformers' own MuseGlimmerVideoProcessor, MuseGlimmerProcessor and a
small random MuseGlimmerModel and writes, under <models testdata>/muse-glimmer-video:
  sample.json        sample_frames indices for a table of clip lengths and rates
  frames.npy         a 23-frame 38x50 drawn clip (uint8, T H W 3), at 6 fps
  video.json         the processor's sampled indices, grids and replacement
                     strings for that clip (sampled) and its first 5 frames
                     (not sampled: the odd count is padded)
  pixels.npy         the sampled clip's patches (patch 2, merge 2, max 12 tokens)
  pixels_pad.npy     the 5-frame clip's patches
  model.safetensors  the vision weights (checkpoint names)
  features.npy       get_video_features on the sampled clip's patches followed
                     by a 4x4 image, as one call (grids video then image)
  case.json          the configs and grids
and, with a repo, <engine testdata>/muse-glimmer-15/prompt_video.json: the
real processor's ids for one question about the clip (its tokenizer and
processor config only; no weights).

Usage: python -I ref_muse_glimmer_video.py models/testdata engine/testdata [repo]
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerConfig,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel
from transformers.models.muse_glimmer.processing_muse_glimmer import MuseGlimmerProcessor
from transformers.models.muse_glimmer.video_processing_muse_glimmer import MuseGlimmerVideoProcessor
from transformers.video_utils import VideoMetadata

out = Path(sys.argv[1]) / "muse-glimmer-video"
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

# Frame sampling over a table of clips.
vp = MuseGlimmerVideoProcessor()
cases = []
for total, src_fps, fps, num in [(23, 6.0, 2.0, 600), (25, 8.0, 2.0, 600), (300, 29.97, 2.0, 600), (7, 24.0, 2.0, 96),
                                 (1, 24.0, 2.0, 96), (3, 1.0, 2.0, 96), (1000, 30.0, 2.0, 16), (2400, 23.976, 2.0, 600),
                                 (101, 25.0, 1.0, 600), (17, 30.0, 2.0, 600), (61, 30.0, 2.0, 600)]:
    md = VideoMetadata(total_num_frames=total, fps=src_fps)
    idx = vp.sample_frames(md, temporal_patch_size=2, num_frames=num, fps=fps)
    cases.append({"total": total, "src_fps": src_fps, "fps": fps, "num_frames": num, "indices": idx.tolist()})
(out / "sample.json").write_text(json.dumps(cases))

# A drawn clip: a disc moving over a gradient with stripes.
T, H, W = 23, 38, 50
yy, xx = np.mgrid[0:H, 0:W]
frames = np.zeros((T, H, W, 3), np.uint8)
for t in range(T):
    cx, cy = 5 + 1.8 * t, 19 + 8 * np.sin(t / 3)
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 < 49
    frames[t, ..., 0] = np.where(disc, 230, (xx * 5) % 256)
    frames[t, ..., 1] = np.where(disc, 40, (yy * 6 + t * 7) % 256)
    frames[t, ..., 2] = np.where(disc, 60, ((xx + yy) // 4 % 2) * 200 + 20)
np.save(out / "frames.npy", frames)

proc_kw = dict(patch_size=2, temporal_patch_size=2, merge_size=2, max_video_frame_tokens=12, fps=2.0, num_frames=600,
               image_mean=[0.5] * 3, image_std=[0.5] * 3)
vpt = MuseGlimmerVideoProcessor(**proc_kw)
fake = SimpleNamespace(video_processor=vpt, video_token="<|video|>", video_sep_token="<|vid_frame_separator|>",
                       video_start_token="<|vid_start|>", video_end_token="<|vid_end|>")
res = {}
enc = vpt(videos=[frames], video_metadata=[{"total_num_frames": T, "fps": 6.0}], return_metadata=True)
md = enc["video_metadata"][0]
res["sampled"] = {"indices": [int(i) for i in md.frames_indices], "grid": enc["video_grid_thw"][0].tolist(),
                  "replacement": MuseGlimmerProcessor.replace_video_token(fake, enc, 0)}
pixels = enc["pixel_values_videos"].float()
np.save(out / "pixels.npy", pixels.numpy())
enc5 = vpt(videos=[frames[:5]], video_metadata=[{"total_num_frames": 5, "fps": 6.0}], do_sample_frames=False,
           return_metadata=True)
md5 = enc5["video_metadata"][0]
if md5.frames_indices is None:
    md5.frames_indices = list(range(5))
res["unsampled"] = {"grid": enc5["video_grid_thw"][0].tolist(),
                    "replacement": MuseGlimmerProcessor.replace_video_token(fake, enc5, 0)}
np.save(out / "pixels_pad.npy", enc5["pixel_values_videos"].float().numpy())
(out / "video.json").write_text(json.dumps(res, indent=1))
print("video", res)

# The tiny model on the clip, then an image, in one call.
vision = dict(hidden_size=32, intermediate_size=48, num_attention_heads=2, num_hidden_layers=4,
              layer_types=["window_attention", "full_attention", "window_attention", "full_attention"],
              patch_size=2, patch_temporal=2, merge_size=2, pos_emb_height=4, pos_emb_width=4,
              hidden_act="gelu", layer_norm_eps=1e-5, max_position_embeddings=16)
text = dict(hidden_size=24, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=12, vocab_size=64, rms_norm_eps=1e-5)
top = dict(out_hidden_size=32 * 4, projector_hidden_size=40, projector_hidden_act="gelu", image_token_id=60,
           video_token_id=61)
config = MuseGlimmerConfig(vision_config=MuseGlimmerVisionConfig(**vision), text_config=MuseGlimmerTextConfig(**text),
                           **top)
config._attn_implementation = "eager"
model = MuseGlimmerModel(config).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.startswith("language_model"):
            continue
        if name.endswith(("norm1.weight", "norm2.weight", "ln_pre.weight", "ln_post.weight")):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) * 0.2)
img = torch.randn(16, 2 * 3 * 2 * 2)
grid = torch.cat([enc["video_grid_thw"], torch.tensor([[1, 4, 4]])])
with torch.inference_mode():
    feats = torch.cat(model.get_video_features(torch.cat([pixels, img]), grid, return_dict=True).pooler_output).float()
np.save(out / "image_pixels.npy", img.numpy())
np.save(out / "features.npy", feats.numpy())
state = {"model." + k: v.contiguous() for k, v in model.state_dict().items() if not k.startswith("language_model")}
save_file(state, str(out / "model.safetensors"))
cfg = {**top, "vision_config": {**vision, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"}},
       "text_config": {"hidden_size": text["hidden_size"], "rms_norm_eps": text["rms_norm_eps"]}}
(out / "case.json").write_text(json.dumps({"config": cfg, "grid": grid.tolist(), "processor": proc_kw}, indent=1))
print("features", tuple(feats.shape), "rms", float(feats.pow(2).mean().sqrt()))

# The real processor's prompt for a question about the clip.
if len(sys.argv) > 3:
    from transformers import AutoProcessor

    repo = sys.argv[3]
    proc = AutoProcessor.from_pretrained(repo)
    msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "What moves in this clip?"}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    penc = proc(text=[text], videos=[frames], video_metadata=[{"total_num_frames": T, "fps": 6.0}],
                return_tensors="pt")
    pout = Path(sys.argv[2]) / "muse-glimmer-15"
    pout.mkdir(parents=True, exist_ok=True)
    (pout / "prompt_video.json").write_text(json.dumps({
        "text": text, "ids": penc["input_ids"][0].tolist(), "grid": penc["video_grid_thw"][0].tolist(),
    }))
    print("prompt", penc["input_ids"].shape, penc["video_grid_thw"].tolist())
