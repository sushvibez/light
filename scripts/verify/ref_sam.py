#!/usr/bin/env python3
"""Tiny random SAM references (transformers SamModel, CPU, F32) for
models/sam_test.go: a seeded tiny model (windowed + global attention with
relative positions, the window padded) saved with save_pretrained plus a
64-pixel processor, run through SamProcessor on a PNG with a point
prompt (two points, one negative), a box and a box + point, multimask
and single-mask, and post_process_masks.

    python scripts/verify/ref_sam.py models/testdata/sam-tiny
"""
import json, os, sys

import torch
from PIL import Image
from transformers import SamConfig, SamImageProcessor, SamModel, SamProcessor

out = sys.argv[1]
r = lambda t: [round(v, 6) for v in t.detach().float().flatten().tolist()]
torch.manual_seed(31)
cfg = SamConfig(
    vision_config=dict(hidden_size=32, output_channels=32, num_hidden_layers=3, num_attention_heads=4, image_size=64,
                       patch_size=8, window_size=3, global_attn_indexes=[1], mlp_dim=48, num_pos_feats=16),
    prompt_encoder_config=dict(hidden_size=32, image_size=64, patch_size=8, mask_input_channels=8),
    mask_decoder_config=dict(hidden_size=32, mlp_dim=48, num_hidden_layers=2, num_attention_heads=2,
                             iou_head_hidden_dim=24, iou_head_depth=3),
)
m = SamModel(cfg).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if "norm" in n and n.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif "positional_embedding" in n:
            p.copy_(torch.randn_like(p))
        else:
            p.normal_(0, 0.2)
os.makedirs(out, exist_ok=True)
m.save_pretrained(out, safe_serialization=True)
proc = SamProcessor(image_processor=SamImageProcessor(size={"longest_edge": 64}, pad_size={"height": 64, "width": 64}))
proc.image_processor.save_pretrained(out)
m = SamModel.from_pretrained(out).eval()
img = Image.open(os.path.join(os.path.dirname(out.rstrip("/\\")), "vision-pre", "a.png")).convert("RGB")
ref = {"image": "a.png"}
cases = {
    "points": dict(input_points=[[[20.0, 15.0], [40.0, 30.0]]], input_labels=[[1, 0]]),
    "box": dict(input_boxes=[[[5.0, 6.0, 50.0, 40.0]]]),
    "box_point": dict(input_boxes=[[[5.0, 6.0, 50.0, 40.0]]], input_points=[[[30.0, 20.0]]], input_labels=[[1]]),
}
with torch.no_grad():
    emb = None
    for name, kw in cases.items():
        kw = {k: [v] for k, v in kw.items()}  # batch of one image
        inp = proc(images=img, return_tensors="pt", **kw)
        if emb is None:
            emb = m.get_image_embeddings(inp["pixel_values"])
            ref["pixels_shape"] = list(inp["pixel_values"].shape)
            ref["image_embeddings"] = r(emb)
            ref["reshaped"] = [int(v) for v in inp["reshaped_input_sizes"][0]]
        for multi in (True, False):
            args = {k: inp[k] for k in ("input_points", "input_labels", "input_boxes") if k in inp}
            o = m(image_embeddings=emb, multimask_output=multi, **args)
            post = proc.image_processor.post_process_masks(o.pred_masks, inp["original_sizes"],
                                                           inp["reshaped_input_sizes"], binarize=False)[0]
            tag = name + ("_multi" if multi else "_single")
            ref[tag] = {"kwargs": {k: v[0] for k, v in kw.items()},
                        "model_inputs": {k: inp[k].tolist() for k in args},
                        "iou": r(o.iou_scores), "low_res": r(o.pred_masks), "low_res_shape": list(o.pred_masks.shape),
                        "masks": r(post), "masks_shape": list(post.shape)}
            print(tag, o.iou_scores.flatten().tolist(), tuple(post.shape))
json.dump(ref, open(os.path.join(out, "ref.json"), "w"))
