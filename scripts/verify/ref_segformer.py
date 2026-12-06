#!/usr/bin/env python3
"""Tiny SegFormer reference (transformers 5.21, CPU, F32) for
models/segformer_test.go.

    python -I scripts/verify/ref_segformer.py

A random SegformerForSemanticSegmentation with 2 stages (sr ratios 4 and 1,
so both the reduced and the plain attention run), 18 labels as
mattmdjaga/segformer_b2_clothes has, BatchNorm statistics randomised.
Saved to models/testdata/segformer-tiny in the original checkpoint layout
(segformer.encoder.block.I.J.attention.self.query, ... as the Hub
checkpoints name them; transformers 5 renames them on load), with a
preprocessor_config.json resizing to 64 x 64. Records in
models/testdata/segformer-tiny/ref.safetensors, for a seeded 80 x 56 image
(image.png): the processed pixels, the logits, and the labels after
bilinear upsampling to the image size and argmax (as the model card does).
"""
import os
import re

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
out = os.path.join(root, "models", "testdata", "segformer-tiny")
os.makedirs(out, exist_ok=True)

torch.manual_seed(3)
labels = ["Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt", "Pants", "Dress", "Belt",
          "Left-shoe", "Right-shoe", "Face", "Left-leg", "Right-leg", "Left-arm", "Right-arm", "Bag", "Scarf"]
cfg = SegformerConfig(num_encoder_blocks=2, depths=[1, 2], sr_ratios=[4, 1], hidden_sizes=[8, 16],
                      patch_sizes=[7, 3], strides=[4, 2], num_attention_heads=[1, 2], mlp_ratios=[4, 4],
                      decoder_hidden_size=24, num_labels=18, id2label=dict(enumerate(labels)),
                      label2id={l: i for i, l in enumerate(labels)})
m = SegformerForSemanticSegmentation(cfg).eval()
with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.randn_like(p) * 0.3)
    bn = m.decode_head.batch_norm
    bn.running_mean.copy_(torch.randn_like(bn.running_mean) * 0.2)
    bn.running_var.copy_(torch.rand_like(bn.running_var) + 0.5)

rng = np.random.default_rng(4)
yy, xx = np.mgrid[0:56, 0:80]
img = np.stack([xx / 80, yy / 56, 0.5 + 0.5 * np.sin((xx - yy) / 7.0)], -1) * 200 + rng.integers(0, 55, (56, 80, 3))
img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
img.save(os.path.join(out, "image.png"))
proc = SegformerImageProcessor(size={"height": 64, "width": 64})
proc.save_pretrained(out)
px = proc(images=img, return_tensors="pt")["pixel_values"]
with torch.no_grad():
    logits = m(pixel_values=px).logits
    up = torch.nn.functional.interpolate(logits, size=(56, 80), mode="bilinear", align_corners=False)
    lab = up.argmax(dim=1)


def classic(k):
    k = re.sub(r"^segformer\.stages\.(\d+)\.patch_embeddings\.", r"segformer.encoder.patch_embeddings.\1.", k)
    k = re.sub(r"^segformer\.stages\.(\d+)\.layer_norm\.", r"segformer.encoder.layer_norm.\1.", k)
    k = re.sub(r"^segformer\.stages\.(\d+)\.blocks\.(\d+)\.", r"segformer.encoder.block.\1.\2.", k)
    for a, b in [(".layernorm_before.", ".layer_norm_1."), (".layernorm_after.", ".layer_norm_2."),
                 (".attention.q_proj.", ".attention.self.query."), (".attention.k_proj.", ".attention.self.key."),
                 (".attention.v_proj.", ".attention.self.value."), (".attention.o_proj.", ".attention.output.dense."),
                 (".attention.sequence_reduction.sequence_reduction.", ".attention.self.sr."),
                 (".attention.sequence_reduction.layer_norm.", ".attention.self.layer_norm."),
                 (".mlp.fc1.", ".mlp.dense1."), (".mlp.fc2.", ".mlp.dense2."),
                 ("decode_head.linear_projections.", "decode_head.linear_c.")]:
        k = k.replace(a, b)
    return k


sd = {classic(k): v.contiguous() for k, v in m.state_dict().items()}
assert any(k.startswith("segformer.encoder.block.1.1.attention.self.query") for k in sd), sorted(sd)[:5]
save_file(sd, os.path.join(out, "model.safetensors"))
cfg.save_pretrained(out)
save_file({"pixels": px.contiguous(), "logits": logits.contiguous(), "labels": lab.to(torch.int64).contiguous()},
          os.path.join(out, "ref.safetensors"))
print("pixels", tuple(px.shape), "logits", tuple(logits.shape), "labels", torch.bincount(lab.flatten()).tolist())
print(sorted(k for k in sd if "decode_head" in k))
