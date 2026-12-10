#!/usr/bin/env python3
"""Tiny T5Gemma encoder reference for the attention softcap quirk
(models/t5gemma_test.go, TestT5GemmaEncoderNoSoftcapMatchesReference).

Vidu S3 loads T5Gemma with attn_implementation="sdpa" under transformers
4.x, whose sdpa_attention_forward ignores the softcap argument: its caption
states are made without Gemma 2's attention logit softcap (50). This builds
a tiny T5GemmaEncoderModel (random weights, eager attention) whose query and
key projections are scaled up so the attention logits reach well past the
cap, and saves its last hidden state twice: with the softcap (eager, what
the config says) and without it (the arithmetic of 4.x's sdpa path:
softmax(q k^T * scaling + mask) v).

    python -I scripts/verify/ref_t5gemma_sdpa.py diffusion/testdata

Writes <testdata>/vidu-s3-tiny/t5gemma_sharp/ (config, weights) and
<testdata>/vidu-s3-tiny/t5gemma_sharp_ref.safetensors (ids, capped,
uncapped).
"""
import math
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import T5GemmaConfig, T5GemmaEncoderModel
from transformers.models.t5gemma.configuration_t5gemma import T5GemmaModuleConfig

out = os.path.join(sys.argv[1], "vidu-s3-tiny")
os.makedirs(out, exist_ok=True)
torch.manual_seed(7)
mod = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
           num_key_value_heads=1, head_dim=16, query_pre_attn_scalar=16, sliding_window=4,
           attn_logit_softcapping=50.0, final_logit_softcapping=30.0, max_position_embeddings=64,
           layer_types=["sliding_attention", "full_attention"])
cfg = T5GemmaConfig(encoder=T5GemmaModuleConfig(**mod), decoder=T5GemmaModuleConfig(**mod), is_encoder_decoder=False)
cfg._attn_implementation = "eager"
enc = T5GemmaEncoderModel(cfg).float().eval()
with torch.no_grad():
    for name, p in enc.named_parameters():
        if "norm" in name:
            p.copy_(0.2 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
            if name.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(6)  # logits of order 50-100: the cap bites

    ids = torch.randint(0, 64, (1, 10))
    mask = torch.ones_like(ids)
    capped = enc(input_ids=ids, attention_mask=mask).last_hidden_state
    attn = [m for m in enc.modules() if hasattr(m, "attn_logit_softcapping")]
    assert attn, "no attention modules with attn_logit_softcapping"
    for m in attn:
        m.attn_logit_softcapping = None
    uncapped = enc(input_ids=ids, attention_mask=mask).last_hidden_state
    for m in attn:
        m.attn_logit_softcapping = mod["attn_logit_softcapping"]

rel = ((capped - uncapped).pow(2).mean() / uncapped.pow(2).mean()).sqrt().item()
print(f"capped vs uncapped: relative RMS {rel:.3g}")
assert rel > 0.05, "the softcap barely matters here: raise the q/k scale"
enc.save_pretrained(os.path.join(out, "t5gemma_sharp"), safe_serialization=True)
save_file({"ids": ids.to(torch.int64), "capped": capped.contiguous(), "uncapped": uncapped.contiguous()},
          os.path.join(out, "t5gemma_sharp_ref.safetensors"))
print("wrote", out)
