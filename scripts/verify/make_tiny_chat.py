#!/usr/bin/env python3
"""A tiny random ChatML chat model for engine/rewrite_test.go: a byte-level
BPE tokenizer (256 bytes + a few merges + Qwen's ChatML specials) and a
Qwen3ForCausalLM of hidden 32, 2 layers over that vocabulary. Seeded, F32;
its replies are gibberish but deterministic under greedy decoding.

    python -I scripts/verify/make_tiny_chat.py engine/testdata/tiny-chat
"""
import json, os, sys

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import Qwen3Config, Qwen3ForCausalLM

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
tok.decoder = decoders.ByteLevel()
corpus = ["a red fox runs through snow at dawn", "system user assistant", "rewrite the prompt with detail",
          "light lighting colour texture composition"] * 20
trainer = trainers.BpeTrainer(vocab_size=320, special_tokens=specials,
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
tok.train_from_iterator(corpus, trainer)
tok.save(os.path.join(out, "tokenizer.json"))
V = tok.get_vocab_size()
json.dump({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": None,
           "model_max_length": 2048}, open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)
torch.manual_seed(5)
cfg = Qwen3Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, max_position_embeddings=2048, tie_word_embeddings=True,
                  eos_token_id=tok.token_to_id("<|im_end|>"), bos_token_id=None)
m = Qwen3ForCausalLM(cfg).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if "norm" not in n:
            p.normal_(0, 0.3)
m.save_pretrained(out, safe_serialization=True)
print("vocab", V, "params", sum(p.numel() for p in m.parameters()))
