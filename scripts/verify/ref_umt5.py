#!/usr/bin/env python3
"""Tiny UMT5 encoder reference (transformers UMT5EncoderModel, CPU, F32) for
models/t5_test.go: a seeded 3-layer gated-GELU model (as google/umt5-xxl, the
Wan2.1 / Wan2.2 text encoder: a relative position bias in every layer),
saved with save_pretrained, run on 40 random ids (long enough to reach the
logarithmic buckets).

    python scripts/verify/ref_umt5.py <out_dir> <out.json>
"""
import json, sys

import torch
from transformers import UMT5Config, UMT5EncoderModel

out_dir, out_json = sys.argv[1], sys.argv[2]
torch.manual_seed(11)
cfg = UMT5Config(vocab_size=1000, d_model=64, d_kv=16, d_ff=96, num_layers=3, num_heads=4,
                 relative_attention_num_buckets=32, relative_attention_max_distance=128,
                 feed_forward_proj="gated-gelu", layer_norm_epsilon=1e-6, dropout_rate=0.0)
m = UMT5EncoderModel(cfg).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if "layer_norm" in n:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif "relative_attention_bias" in n:
            p.normal_(0, 0.5)
        else:
            p.normal_(0, 0.15)
m.save_pretrained(out_dir, safe_serialization=True)
m = UMT5EncoderModel.from_pretrained(out_dir, torch_dtype=torch.float32).eval()
ids = torch.randint(0, cfg.vocab_size, (1, 40))
with torch.no_grad():
    h = m(input_ids=ids).last_hidden_state[0]
print("hidden[0,:4]:", h[0, :4].tolist(), "mean abs:", h.abs().mean().item())
json.dump({"ids": ids[0].tolist(), "d_model": h.shape[1],
           "hidden": [round(v, 7) for v in h.flatten().tolist()]}, open(out_json, "w"))
