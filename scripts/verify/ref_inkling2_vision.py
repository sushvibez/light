#!/usr/bin/env python3
"""Tiny Inkling-2-Mini image-input reference for models/inkling2_vision_test.go.

    python -I scripts/verify/ref_inkling2_vision.py <out_dir> <out.json>

Runs transformers' own Inkling2LoopForConditionalGeneration (transformers
5.27.1; the vision tower is models/inkling2's Inkling2VisionModel) on a tiny
random configuration in float32, with two images in the prompt.

The checkpoint is written by save_pretrained, which gives the release's
naming (model.llm.*, model.visual.backbone.*, model.visual.proj_in / proj_out),
in BF16 except the release's F32 tensors, and loaded back with from_pretrained
(transformers' conversion mapping) for the reference.

Recorded: the two RGB images (uint8, 13x21 and 8x8 pixels; the image
processor's tile is patch * merge = 8 pixels, so 2x3 and 1x1 image tokens)
and their pixel_values from Inkling2ImageProcessor (padding with -1 on the
0-255 scale, then [-1, 1]); the vision tower's output (one feature per image
token); the logits of every position of a prompt with both images; and
three greedy steps decoded with the cache after that prompt.
"""
import json, math, os, sys

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Inkling2LoopForConditionalGeneration
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

out_dir, out_json = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(int(os.environ.get("INKLING2_SEED", "0")))

L = 6
LAYER_TYPES = ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid"]
IMG = 57
text = {
    "model_type": "inkling2_loop_text", "model_max_length": 4096, "torch_dtype": "bfloat16",
    "hidden_size": 32, "num_hidden_layers": L, "vocab_size": 64, "unpadded_vocab_size": 60,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
    "swa_num_attention_heads": 2, "swa_num_key_value_heads": 1, "swa_head_dim": 8,
    "d_rel": 4, "rel_extent": 6, "q_bias": False, "o_bias": False,
    "log_scaling_n_floor": 3, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-5,
    "use_value_norm_no_gamma": True, "qk_l2_clip_threshold": 2.8, "rel_l2_clip_threshold": 2.0,
    "layer_types": LAYER_TYPES,
    "local_layer_ids": [i for i, t in enumerate(LAYER_TYPES) if t == "hybrid_sliding"],
    "sconv_kernel_size": 4, "final_logit_softcapping": 2.0, "sliding_window_size": 4,
    "n_layers_per_attn_res_block": 2, "attn_res_normalize_values": True,
    "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 0, "intermediate_size": 16,
    "mlp_gate_softcap": 1.0, "mlp_up_softcap": 2.0, "route_scale": 2.0, "use_gate_bias": True,
    "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 8, "is_varloop": False},
    "eos_token_id": 59,
}
# The release's vision_config keys (native_patch_size, adapter_merge_size).
vision = {
    "model_type": "inkling2_vision", "text_hidden_size": 32, "temporal_patch_size": 2,
    "native_patch_size": 4, "adapter_merge_size": 2, "projection_hidden_dim": 48,
    "projector_bias": False, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
    "mlp_ratio": 2.0, "posemb_grid_size": 3, "layer_norm_eps": 1e-5,
}
cfg = Inkling2LoopConfig(text_config=text, vision_config=vision, image_token_id=IMG)
vc = cfg.vision_config
assert (vc.patch_size, vc.spatial_merge_size, vc.intermediate_size) == (4, 2, 64), vc

model = Inkling2LoopForConditionalGeneration(cfg).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        n = name.split(".")[-1]
        if n == "weight" and p.dim() == 1 or n in ("scale", "lambda_1", "lambda_2"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif n == "bias" or n in ("query", "class_embedding", "cls_position_embedding") or "embed" in name:
            p.copy_(torch.randn_like(p) * (0.2 if n == "bias" else 1))
        elif n in ("proj", "static_weight") or name.endswith("conv1d.weight"):
            p.copy_(0.3 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
    for name, b in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            b.copy_(0.1 * torch.randn_like(b))

model.save_pretrained(out_dir)
src = os.path.join(out_dir, "model.safetensors")
with safe_open(src, "pt") as f:
    sd = {k: f.get_tensor(k) for k in f.keys()}
os.remove(src)
assert any(k.startswith("model.visual.backbone.layers.0.ls_1") for k in sd), sorted(sd)[:5]
F32_KEYS = ("attn_res.", "middle_cycle_cross_pass", "mlp.gate.bias")
out = {k: (t.float() if any(s in k for s in F32_KEYS) else t.to(torch.bfloat16)).contiguous() for k, t in sd.items()}
save_file(out, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
json.dump({"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
           "eos_token_id": 59, "image_token_id": IMG, "text_config": text, "vision_config": vision},
          open(os.path.join(out_dir, "config.json"), "w"), indent=1)
for f in os.listdir(out_dir):
    if f not in ("model.safetensors", "config.json"):
        os.remove(os.path.join(out_dir, f))

ref, info = Inkling2LoopForConditionalGeneration.from_pretrained(out_dir, dtype=torch.float32, output_loading_info=True)
ref.eval()
bad = {k: v for k, v in info.items() if v}
assert not bad, bad

g = np.random.default_rng(3)
imgs = [g.integers(0, 256, (13, 21, 3), dtype=np.uint8), g.integers(0, 256, (8, 8, 3), dtype=np.uint8)]
proc = Inkling2ImageProcessor(size={"height": 8, "width": 8})
pi = proc([Image.fromarray(a) for a in imgs], return_tensors="pt")
pv, grid = pi["pixel_values"], pi["image_grid_thw"]
assert grid.tolist() == [[1, 2, 3], [1, 1, 1]], grid
ids = torch.tensor([[3, 11, IMG, IMG, IMG, IMG, IMG, IMG, 20, 7, IMG, 41, 5, 33]])
with torch.no_grad():
    feats = ref.model.get_image_features(pv, grid).pooler_output
    feats = torch.cat(feats)
    logits = ref(input_ids=ids, pixel_values=pv, image_grid_thw=grid, use_cache=False).logits[0]
    # Cached greedy decode after the image prefill.
    o = ref(input_ids=ids, pixel_values=pv, image_grid_thw=grid, use_cache=True)
    cache, greedy, steps = o.cache, [], []
    for _ in range(3):
        nxt = o.logits[:, -1].argmax(-1, keepdim=True)
        greedy.append(nxt.item())
        o = ref(input_ids=nxt, cache=cache, use_cache=True)
        cache = o.cache
        steps.append(o.logits[0, -1])
print("features", tuple(feats.shape), "logits", tuple(logits.shape), "greedy", greedy)
r = lambda t: [round(v, 7) for v in t.flatten().tolist()]
json.dump({"Images": [{"H": a.shape[0], "W": a.shape[1], "RGB": a.flatten().tolist()} for a in imgs],
           "Pixels": r(pv), "Grid": grid[:, 1:].tolist(), "Features": r(feats),
           "IDs": ids[0].tolist(), "Logits": r(logits), "Greedy": greedy, "Steps": [r(x) for x in steps]}, open(out_json, "w"))
