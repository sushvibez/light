"""Tiny-weight reference for Light's Muse Glimmer 1.5 image path.

Builds a small random MuseGlimmerModel with transformers' own classes (a
4-layer vision tower with window and full attention, the adapter, the
projection) and runs get_image_features on two images of patch grids 6x10
and 4x4, so windows are padded and the full-attention segments differ.
Writes the vision weights under the checkpoint's names, the patches, the
grids and the features, all float32.

Usage: python -I ref_muse_glimmer_vision.py models/testdata/muse-glimmer-vision
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerConfig,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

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

grid = torch.tensor([[1, 6, 10], [1, 4, 4]])
n = int(grid.prod(-1).sum())
pixels = torch.randn(n, 2 * 3 * 2 * 2)
with torch.inference_mode():
    feats = model.get_image_features(pixels, grid, return_dict=True).pooler_output
feats = torch.cat(feats).float()

state = {"model." + k: v.contiguous() for k, v in model.state_dict().items() if not k.startswith("language_model")}
save_file(state, str(out / "model.safetensors"))
np.save(out / "pixels.npy", pixels.numpy())
np.save(out / "features.npy", feats.numpy())
cfg = {**top, "vision_config": {**vision, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"}},
       "text_config": {"hidden_size": text["hidden_size"], "rms_norm_eps": text["rms_norm_eps"]}}
(out / "case.json").write_text(json.dumps({"config": cfg, "grid": grid.tolist()}, indent=1))
print("features", tuple(feats.shape), "rms", float(feats.pow(2).mean().sqrt()))
