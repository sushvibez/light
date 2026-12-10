#!/usr/bin/env python3
"""Tiny random LLaVA checkpoints and their transformers references, for
models/llava_test.go.

    python -I scripts/verify/make_llava_tiny.py models/testdata/llava-tiny llava
    python -I scripts/verify/make_llava_tiny.py models/testdata/llava-next-tiny llava_next
    python -I scripts/verify/make_llava_tiny.py models/testdata/pixtral-tiny pixtral

llava: LLaVA 1.5 (CLIP tower, feature layer -2 without the class token,
GELU MLP projector, Llama decoder). llava_next: LLaVA 1.6 (the same tower
and projector on anyres tiles: the base view plus the tiles of the best
grid pinpoint, unpadded, with image_newline after each row; Mistral
decoder). pixtral: Pixtral 12B's layout (model_type llava with a pixtral
vision tower: 2D RoPE, variable resolution, [IMG] / [IMG_BREAK] /
[IMG_END]; Mistral decoder).

Each is seeded, saved with save_pretrained next to its image processor
(transformers 5's default, torchvision backend), and run on CPU in F32
(eager) on a synthetic non-square image and a hand-built prompt with the
image tokens expanded as the processor does. Written: pixel_values.f32
(the processor's output), features.f32 (the projected image rows in
prompt order), merged.f32 (inputs_embeds after the scatter), ref.json
(ids, shapes, last prefill logits, 8 greedy tokens and each step's
logits). Every file is checked by the Go test.
"""
import json, os, sys
import numpy as np
import torch
from PIL import Image
from transformers import (CLIPImageProcessor, LlavaConfig, LlavaForConditionalGeneration, LlavaNextConfig,
                          LlavaNextForConditionalGeneration, LlavaNextImageProcessor, PixtralImageProcessor)

d, kind = sys.argv[1], sys.argv[2]
os.makedirs(d, exist_ok=True)
V, IMG = 256, 250
BRK, END = 251, 252

clip = dict(model_type="clip_vision_model", hidden_size=32, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=2, image_size=32, patch_size=8, projection_dim=16, hidden_act="quick_gelu")
llama = dict(model_type="llama", vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, rms_norm_eps=1e-5,
             tie_word_embeddings=False)
mistral = dict(llama, model_type="mistral", sliding_window=None, rope_theta=1e6)

if kind == "llava":
    cfg = LlavaConfig(vision_config=clip, text_config=llama, image_token_index=IMG, vision_feature_layer=-2,
                      vision_feature_select_strategy="default", projector_hidden_act="gelu")
    Model = LlavaForConditionalGeneration
    proc = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    W, H = 41, 29
elif kind == "llava_next":
    pins = [[32, 64], [64, 32], [64, 64], [96, 32], [32, 96]]
    cfg = LlavaNextConfig(vision_config=clip, text_config=mistral, image_token_index=IMG, vision_feature_layer=-2,
                          vision_feature_select_strategy="default", projector_hidden_act="gelu",
                          image_grid_pinpoints=pins, use_image_newline_parameter=True)
    Model = LlavaNextForConditionalGeneration
    proc = LlavaNextImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32},
                                   image_grid_pinpoints=pins)
    W, H = 37, 52  # best pinpoint 64 x 64: 2 x 2 tiles, padded columns dropped again by unpad_image
elif kind == "pixtral":
    pix = dict(model_type="pixtral", hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
               head_dim=16, patch_size=8, image_size=64, hidden_act="silu", rope_theta=10000.0)
    cfg = LlavaConfig(vision_config=pix, text_config=dict(mistral, head_dim=16), image_token_index=IMG,
                      vision_feature_layer=-1, vision_feature_select_strategy="full", projector_hidden_act="gelu")
    Model = LlavaForConditionalGeneration
    proc = PixtralImageProcessor(size={"longest_edge": 64}, patch_size={"height": 8, "width": 8})
    W, H = 45, 30  # rounded up to 48 x 32
else:
    raise SystemExit("kind: llava, llava_next or pixtral")
cfg.text_config._attn_implementation = "eager"
cfg.vision_config._attn_implementation = "eager"
cfg._attn_implementation = "eager"

torch.manual_seed(0)
m = Model(cfg).eval()
with torch.no_grad():
    for name, p in m.named_parameters():
        if "norm" in name and p.dim() == 1 and "weight" in name:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif p.dim() >= 2:
            p.normal_(0, 0.08)
        else:
            p.normal_(0, 0.05)
m.save_pretrained(d, safe_serialization=True)
proc.save_pretrained(d)

yy, xx = np.mgrid[0:H, 0:W]
rgb = np.stack([(xx * 255 // (W - 1)), (yy * 255 // (H - 1)), ((xx // 5 + yy // 7) % 2) * 180 + 40], -1).astype(np.uint8)
img = Image.fromarray(rgb, "RGB")
img.save(os.path.join(d, "image.png"))
inp = proc(images=[img], return_tensors="pt")
pv = inp["pixel_values"].float()
image_sizes = inp.get("image_sizes")

kw = {}
with torch.no_grad():
    if kind == "llava":
        feats = m.model.get_image_features(pixel_values=pv, vision_feature_layer=-2,
                                           vision_feature_select_strategy="default").pooler_output
        feats = torch.cat(list(feats), 0)
    elif kind == "llava_next":
        kw = dict(image_sizes=image_sizes)
        feats = m.model.get_image_features(pixel_values=pv, image_sizes=image_sizes, vision_feature_layer=-2,
                                           vision_feature_select_strategy="default").pooler_output
        feats = torch.cat(list(feats), 0)
    else:
        kw = dict(image_sizes=image_sizes)
        feats = m.model.get_image_features(pixel_values=pv, image_sizes=image_sizes, vision_feature_layer=-1,
                                           vision_feature_select_strategy="full").pooler_output
        feats = torch.cat(list(feats), 0)
n = feats.shape[0]
if kind == "pixtral":
    h, w = [int(v) for v in image_sizes[0]]
    rows, cols = h // 8, w // 8
    lay = []
    for r in range(rows):
        lay += [IMG] * cols + [END if r == rows - 1 else BRK]
    img_ids = lay
else:
    img_ids = [IMG] * n
ids = [1, 17, 42, 9] + img_ids + [77, 120, 9, 200, 31]
input_ids = torch.tensor([ids])

with torch.no_grad():
    emb = m.model.get_input_embeddings()(input_ids)
    mask = (input_ids == IMG).unsqueeze(-1).expand_as(emb)
    merged = emb.masked_scatter(mask, feats)
    out = m(input_ids=input_ids, pixel_values=pv, use_cache=True, **kw)
    last = out.logits[0, -1]
    past = out.past_key_values
    greedy, steps = [], []
    nxt = int(last.argmax())
    for i in range(8):
        greedy.append(nxt)
        o = m(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past = o.past_key_values
        lg = o.logits[0, -1]
        steps.append(lg.tolist())
        nxt = int(lg.argmax())

pv.numpy().astype("<f4").tofile(os.path.join(d, "pixel_values.f32"))
feats.numpy().astype("<f4").tofile(os.path.join(d, "features.f32"))
merged[0].numpy().astype("<f4").tofile(os.path.join(d, "merged.f32"))
json.dump({"kind": kind, "ids": ids, "image_token": IMG, "break_token": BRK, "end_token": END,
           "image_size": [H, W], "pixel_values_shape": list(pv.shape),
           "image_sizes": image_sizes.tolist() if image_sizes is not None else None,
           "features_shape": list(feats.shape), "last_logits": last.tolist(), "greedy": greedy, "step_logits": steps},
          open(os.path.join(d, "ref.json"), "w"))
for f in os.listdir(d):
    print(f, os.path.getsize(os.path.join(d, f)))
print(kind, "pixel_values", tuple(pv.shape), "features", tuple(feats.shape), "tokens", len(ids))
print("top5", last.topk(5).indices.tolist(), "greedy", greedy)
