"""Tiny-weight reference for GPT-2 as a chat-engine model (model_type gpt2).

Usage: python -I scripts/verify/ref_gpt2_tiny.py models/testdata/gpt2-tiny

Writes two seeded random GPT2LMHeadModel checkpoints with transformers
(save_pretrained, so the keys carry the "transformer." prefix):

  <out>/        GPT-2's own settings (gelu_new, scale_attn_weights, tied head)
                plus a small byte-level BPE tokenizer trained here (GPT-2's
                pre-tokenizer and decoder, 300 tokens, <|endoftext|> = EOS);
  <out>/flags/  the options the larger and later GPT-2 configs may set:
                n_inner, activation "gelu" (erf), scale_attn_weights false,
                scale_attn_by_inverse_layer_idx and reorder_and_upcast_attn
                true, an untied LM head.

and for each, in ref.json / ref.safetensors: the prompt's ids, the logits of
every prompt position (F32, eager attention) and generate()'s greedy tokens
with the KV cache (models/gpt2_lm_test.go, engine/gpt2_test.go).
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

PROMPT = "The capital of France is"
NEW = 12

TEXT = [
    "The capital of France is Paris. The capital of Germany is Berlin.",
    "A tiny tokenizer for a tiny model: bytes first, then a few merges.",
    "Light runs GPT-2 with a key-value cache on the CPU and on WebGPU.",
    "the quick brown fox jumps over the lazy dog, again and again.",
]


def tokenizer(out):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=["<|endoftext|>"], show_progress=False)
    tok.train_from_iterator(TEXT * 4, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<|endoftext|>", eos_token="<|endoftext|>",
                                   unk_token="<|endoftext|>")
    fast.save_pretrained(out)
    return fast


def build(out, cfg, ids, seed):
    torch.manual_seed(seed)
    m = GPT2LMHeadModel(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "ln" in name:  # LayerNorms start at 1 / 0: make them matter
                p.add_(0.2 * torch.randn_like(p))
            elif "wte" in name or "wpe" in name:
                p.mul_(15)  # std 0.3
            else:
                p.mul_(5)  # std 0.1: logits far from flat
    m.save_pretrained(out, safe_serialization=True)
    x = torch.tensor([ids])
    with torch.no_grad():
        logits = m(input_ids=x).logits[0].float().contiguous()
        gen = m.generate(x, max_new_tokens=NEW, do_sample=False, use_cache=True, eos_token_id=None,
                         pad_token_id=0, min_new_tokens=NEW)[0, len(ids):].tolist()
    save_file({"logits": logits}, os.path.join(out, "ref.safetensors"))
    return gen


def main():
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "flags"), exist_ok=True)
    tok = tokenizer(out)
    ids = tok(PROMPT).input_ids
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    common = dict(vocab_size=len(tok), n_positions=64, n_embd=32, n_layer=2, n_head=4,
                  bos_token_id=eos, eos_token_id=eos, attn_implementation="eager")
    cases = {
        out: GPT2Config(**common),
        os.path.join(out, "flags"): GPT2Config(**common, n_inner=48, activation_function="gelu",
                                               scale_attn_weights=False, scale_attn_by_inverse_layer_idx=True,
                                               reorder_and_upcast_attn=True, tie_word_embeddings=False),
    }
    for i, (d, cfg) in enumerate(cases.items()):
        gen = build(d, cfg, ids, seed=i + 11)
        if eos in gen:
            sys.exit(f"{d}: greedy reply holds EOS {gen}; pick another seed")
        ref = {"prompt": PROMPT, "ids": ids, "greedy": gen, "greedy_text": tok.decode(gen)}
        with open(os.path.join(d, "ref.json"), "w", encoding="utf-8") as f:
            json.dump(ref, f, indent=1)
        print(d, ids, gen, ascii(ref["greedy_text"]))


if __name__ == "__main__":
    main()
