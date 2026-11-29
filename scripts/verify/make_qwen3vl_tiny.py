#!/usr/bin/env python3
"""Tiny random Qwen3-VL checkpoint (deepstack vision tower + interleaved
MRoPE text model) and its transformers reference, for
models/qwen3_vl_test.go.

    .venv/bin/python -I scripts/verify/make_qwen3vl_tiny.py models/testdata/qwen3vl-tiny
    .venv/bin/python -I scripts/verify/make_qwen3vl_tiny.py models/testdata/qwen3vl-moe-tiny moe

With "moe" the model is a Qwen3VLMoeForConditionalGeneration (8 experts,
top-2, decoder layers 1 and 3 sparse), rewritten in the hub layout
(experts.gate_up_proj (E, H, 2I), down_proj (E, I, H); transformers 5
saves them transposed) and reloaded through from_pretrained, so the
reference runs on what transformers makes of the hub layout.

Builds a seeded Qwen3VLForConditionalGeneration (vision: 4 blocks, deepstack
after blocks 0 and 2; text: 4 Qwen3 layers, mrope_section [6, 5, 5]),
saves it with save_pretrained, writes a synthetic 256 x 256 image (no resize:
the area equals min_pixels) and the SHA-256 of the processor's patches, and runs
the model on CPU in F32 (eager) on a hand-built prompt with one image:
<dir>/ref.json holds the ids, grid, MRoPE positions and delta, the last
prefill logits, 8 greedy tokens with each step's logits; merged.f32 /
deepstack.f32 the tower's outputs.
"""
import hashlib, json, os, sys
import numpy as np
import torch
from PIL import Image
from transformers import (Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLMoeConfig,
                          Qwen3VLMoeForConditionalGeneration)
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

d = sys.argv[1]
moe = len(sys.argv) > 2 and sys.argv[2] == "moe"
os.makedirs(d, exist_ok=True)
IMG, VS, VE = 500, 498, 499
text = dict(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=1024,
            rms_norm_eps=1e-6, tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                             "mrope_section": [6, 5, 5], "mrope_interleaved": True})
if moe:
    text.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=48, decoder_sparse_step=2,
                mlp_only_layers=[])
Config, Model = (Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration) if moe else (Qwen3VLConfig, Qwen3VLForConditionalGeneration)
cfg = Config(
    text_config=text,
    vision_config=dict(depth=4, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=128,
                       patch_size=16, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=64,
                       deepstack_visual_indexes=[0, 2], hidden_act="gelu_pytorch_tanh"),
    image_token_id=IMG, video_token_id=501, vision_start_token_id=VS, vision_end_token_id=VE,
    tie_word_embeddings=False,
)
cfg._attn_implementation = "eager"
torch.manual_seed(0)
m = Model(cfg).eval()
with torch.no_grad():
    for name, p in m.named_parameters():
        if "norm" in name:
            p.add_(0.2 * torch.randn_like(p))
        elif p.dim() >= 2:
            p.normal_(0, 0.06)
        else:
            p.normal_(0, 0.02)
m.save_pretrained(d, safe_serialization=True)
if moe:
    from safetensors.torch import load_file, save_file
    st = os.path.join(d, "model.safetensors")
    sd = load_file(st)
    for k in list(sd):
        if k.endswith("mlp.experts.gate_up_proj") or k.endswith("mlp.experts.down_proj"):
            sd[k] = sd[k].transpose(1, 2).contiguous()
    save_file(sd, st, metadata={"format": "pt"})
    ref_m = m
    m = Model.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()
    with torch.no_grad():
        md = max((a - b).abs().max().item() for a, b in zip(ref_m.state_dict().values(), m.state_dict().values()))
    print("hub-layout reload: max weight change", md)

# Synthetic 256 x 256 image (the processor minimum: no resize): gradients and a few stripes.
H, W = 256, 256
yy, xx = np.mgrid[0:H, 0:W]
rgb = np.stack([(xx * 255 // (W - 1)), (yy * 255 // (H - 1)), ((xx // 24 + yy // 24) % 2) * 200 + 30], -1).astype(np.uint8)
img = Image.fromarray(rgb, "RGB")
img.save(os.path.join(d, "image.png"))
proc = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2,
                             size={"shortest_edge": 65536, "longest_edge": 16777216},
                             image_mean=[0.5] * 3, image_std=[0.5] * 3)
inp = proc(images=[img], return_tensors="pt")
pv, grid = inp["pixel_values"].float(), inp["image_grid_thw"]
n_img = int(grid.prod() // 4)
ids = [3, 17, 42, VS] + [IMG] * n_img + [VE, 77, 120, 9, 250]
input_ids = torch.tensor([ids])
mm = (input_ids == IMG).int()

with torch.no_grad():
    vo = m.model.visual(pv, grid_thw=grid, return_dict=True)
    merged = vo.pooler_output
    deep = torch.stack(vo.deepstack_features)  # (n_deep, N, D)
    pos, delta = m.model.get_rope_index(input_ids, mm, image_grid_thw=grid)
    out = m(input_ids=input_ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm, use_cache=True)
    last = out.logits[0, -1]
    past = out.past_key_values
    greedy, steps = [], []
    nxt = int(last.argmax())
    L = len(ids)
    for i in range(8):
        greedy.append(nxt)
        p = torch.full((3, 1, 1), L + i + int(delta[0, 0]), dtype=torch.long)
        o = m(input_ids=torch.tensor([[nxt]]), past_key_values=past, position_ids=p, use_cache=True)
        past = o.past_key_values
        lg = o.logits[0, -1]
        steps.append(lg.tolist())
        nxt = int(lg.argmax())

pv_sha = hashlib.sha256(pv.numpy().astype("<f4").tobytes()).hexdigest()
merged.numpy().astype("<f4").tofile(os.path.join(d, "merged.f32"))
deep.numpy().astype("<f4").tofile(os.path.join(d, "deepstack.f32"))
json.dump({"ids": ids, "grid_thw": grid.tolist(), "pixel_values_shape": list(pv.shape), "pixel_values_sha256": pv_sha,
           "merged_shape": list(merged.shape), "deepstack_shape": list(deep.shape),
           "position_ids": pos[:, 0].tolist(), "delta": int(delta[0, 0]),
           "last_logits": last.tolist(), "greedy": greedy, "step_logits": steps},
          open(os.path.join(d, "ref.json"), "w"))
print("grid", grid.tolist(), "tokens", len(ids), "delta", int(delta[0, 0]))
print("merged", tuple(merged.shape), "deepstack", tuple(deep.shape), "top5", last.topk(5).indices.tolist())
print("greedy", greedy)
