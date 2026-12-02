#!/usr/bin/env python3
"""A tiny random Qwen3 decoder for models/encoder_gguf_test.go: hidden 64,
4 heads of 16 (2 KV heads), 3 layers, vocab 512, so every linear's rows are
whole 32-value blocks and quantize to Q8_0 / Q4_0. Seeded; F32 safetensors.

    python -I scripts/verify/make_qwen3_enc_tiny.py models/testdata/qwen3-enc-tiny
"""
import sys

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

torch.manual_seed(77)
cfg = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=256, rope_theta=1e6, rms_norm_eps=1e-6,
                  tie_word_embeddings=True)
m = Qwen3ForCausalLM(cfg).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if "norm" in n:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        else:
            p.normal_(0, 0.08)
m.save_pretrained(sys.argv[1], safe_serialization=True)
print("saved", sys.argv[1], sum(p.numel() for p in m.parameters()), "parameters")
