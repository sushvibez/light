#!/usr/bin/env python3
"""Tiny random PaliGemma checkpoints and their transformers references, for
models/paligemma_test.go.

    python -I scripts/verify/make_paligemma_tiny.py models/testdata/paligemma-tiny 1
    python -I scripts/verify/make_paligemma_tiny.py models/testdata/paligemma2-tiny 2

1: PaliGemma 1 (SigLIP tower without its head, linear projector, Gemma 1
decoder: two norms per block, full attention). 2: PaliGemma 2 (Gemma 2
decoder: four norms per block, query_pre_attn_scalar, logit softcaps,
sliding layers with an 8-token window, shorter than the 24-token prompt, so
the prefix-LM block reaches past the window in the prefill and the window
applies in the decode steps).

Each is seeded, saved with save_pretrained next to its SiglipImageProcessor
(transformers 5's torchvision backend), and run on CPU in F32 (eager) on a
synthetic non-square image (resized to 32 x 32) and the processor's layout
built by hand: 16 image tokens, <bos>, the prompt ids, "\\n"; token_type_ids
all 0 (prefix only, as the processor gives a prompt without a suffix), so
the whole prompt attends both ways. Written: pixel_values.f32,
features.f32 (the projected image rows), merged.f32 (inputs_embeds, scaled
by sqrt(D), with the image rows scattered in), ref.json (ids, last prefill
logits, 8 greedy tokens and each step's logits; the decode steps run
without token_type_ids, causally, as generate does).
"""
import json, os, sys
import numpy as np
import torch
from PIL import Image
from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration, SiglipImageProcessor

d, ver = sys.argv[1], sys.argv[2]
os.makedirs(d, exist_ok=True)
V, IMG, BOS, NL = 256, 250, 2, 108

vision = dict(model_type="siglip_vision_model", hidden_size=32, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=2, image_size=32, patch_size=8, vision_use_head=False)
text = dict(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=1, head_dim=16, max_position_embeddings=512, rms_norm_eps=1e-6)
if ver == "1":
    text.update(model_type="gemma")
else:
    text.update(model_type="gemma2", num_hidden_layers=3, query_pre_attn_scalar=24, sliding_window=8,
                final_logit_softcapping=30.0, attn_logit_softcapping=50.0)
cfg = PaliGemmaConfig(vision_config=vision, text_config=text, image_token_index=IMG, projection_dim=64,
                      hidden_size=64, vocab_size=V)
cfg._attn_implementation = "eager"
cfg.text_config._attn_implementation = "eager"
cfg.vision_config._attn_implementation = "eager"

torch.manual_seed(1)
m = PaliGemmaForConditionalGeneration(cfg).eval()
with torch.no_grad():
    for name, p in m.named_parameters():
        if "norm" in name and p.dim() == 1 and "weight" in name:
            # Gemma's RMSNorm gain is 1 + w; SigLIP's LayerNorm gain is w.
            p.copy_((0 if "language_model" in name else 1) + 0.2 * torch.randn_like(p))
        elif p.dim() >= 2:
            p.normal_(0, 0.08)
        else:
            p.normal_(0, 0.05)
m.save_pretrained(d, safe_serialization=True)
proc = SiglipImageProcessor(size={"height": 32, "width": 32})
proc.save_pretrained(d)

W, H = 47, 35
yy, xx = np.mgrid[0:H, 0:W]
rgb = np.stack([(xx * 255 // (W - 1)), ((xx // 6 + yy // 4) % 2) * 170 + 50, (yy * 255 // (H - 1))], -1).astype(np.uint8)
img = Image.fromarray(rgb, "RGB")
img.save(os.path.join(d, "image.png"))
pv = proc(images=[img], return_tensors="pt")["pixel_values"].float()

n_img = (32 // 8) ** 2
ids = [IMG] * n_img + [BOS, 17, 42, 9, 77, 120, 31, NL]
input_ids = torch.tensor([ids])
tt = torch.zeros_like(input_ids)

with torch.no_grad():
    feats = m.model.get_image_features(pixel_values=pv).pooler_output[0]
    emb = m.model.get_input_embeddings()(input_ids)
    mask = (input_ids == IMG).unsqueeze(-1).expand_as(emb)
    merged = emb.masked_scatter(mask, feats)
    out = m(input_ids=input_ids, pixel_values=pv, token_type_ids=tt, use_cache=True)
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
    # The same prompt causally (no token_type_ids): it must differ, or the
    # check could not tell the prefix-LM mask from a causal one.
    causal = m(input_ids=input_ids, pixel_values=pv).logits[0, -1]

pv.numpy().astype("<f4").tofile(os.path.join(d, "pixel_values.f32"))
feats.numpy().astype("<f4").tofile(os.path.join(d, "features.f32"))
merged[0].numpy().astype("<f4").tofile(os.path.join(d, "merged.f32"))
json.dump({"kind": "paligemma" + ver, "ids": ids, "image_token": IMG, "bos": BOS, "image_size": [H, W],
           "pixel_values_shape": list(pv.shape), "features_shape": list(feats.shape), "last_logits": last.tolist(),
           "greedy": greedy, "step_logits": steps},
          open(os.path.join(d, "ref.json"), "w"))
for f in sorted(os.listdir(d)):
    print(f, os.path.getsize(os.path.join(d, f)))
print("pixel_values", tuple(pv.shape), "features", tuple(feats.shape), "tokens", len(ids))
print("top5", last.topk(5).indices.tolist(), "greedy", greedy,
      "prefix-LM vs causal max |diff|", float((last - causal).abs().max()))
