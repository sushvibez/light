#!/usr/bin/env python3
"""Tiny Apertus references for models/apertus_test.go.

    python -I scripts/verify/ref_apertus.py [testdata_dir]

Writes two seeded tiny-random checkpoints in F32 under testdata_dir
(default models/testdata), each with ref.json (prompt ids, last-position
logits from transformers' eager CPU forward, 8 greedy tokens decoded with
the KV cache):

  apertus-tiny    ApertusForCausalLM as saved by transformers (model_type
                  "apertus", Apertus-8B-2509 / v1.1 layout): xIELU MLP,
                  per-head Q/K norm, Llama-3 RoPE scaling.
  apertus15-tiny  the same decoder in the Apertus 1.5 layout: config
                  model_type "apertus1p5" with the decoder under text_config,
                  weights under model.language_model., an input embedding
                  of 656 rows and an LM head pruned to the first 520 (as
                  Apertus-v1.5-8B: 266752 inputs, 131072 outputs), and one
                  stray vision-tokenizer tensor the text loader must skip.
                  transformers 5.21 has no Apertus1p5 classes; its text model
                  (transformers main, models/apertus1p5) is ApertusModel plus
                  the pruned head, so the reference runs ApertusForCausalLM
                  with lm_head swapped for a 520-row Linear. The tokenizer,
                  its config and the chat template come from
                  swiss-ai/tiny-processor-apertus1p5 (the Apertus 1.5
                  tokenizer pipeline with a 656-token vocabulary, the 1.5
                  chat template); generation_config's eos ids are that
                  vocabulary's </s> and <|assistant_end|>.

Norm weights and the xIELU alpha / beta / eps of every layer are perturbed so
each one matters. Prompt ids stay below 520 (the text vocabulary).
"""
import json
import os
import shutil
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import ApertusConfig, ApertusForCausalLM

IDS = [1, 12, 300, 42, 8, 499, 13, 77, 256, 3, 64, 250, 19, 6, 400, 41, 2, 90]
TOK_REPO = "swiss-ai/tiny-processor-apertus1p5"
TOK_REVISION = "d47e9654542de60bee98915d7be2bece43c76c1e"


def make(vocab):
    cfg = ApertusConfig(
        vocab_size=vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, hidden_act="xielu",
        max_position_embeddings=1024, rms_norm_eps=1e-5, tie_word_embeddings=False,
        rope_parameters={"rope_type": "llama3", "rope_theta": 4000000.0, "factor": 32.0,
                         "original_max_position_embeddings": 64, "low_freq_factor": 1.0, "high_freq_factor": 4.0},
        bos_token_id=1, eos_token_id=2, pad_token_id=3,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    m = ApertusForCausalLM(cfg).eval().float()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.add_(0.5 * torch.randn_like(p))
        for layer in m.model.layers:
            a = layer.mlp.act_fn
            a.alpha_p.add_(0.3 * torch.randn_like(a.alpha_p))
            a.alpha_n.add_(0.3 * torch.randn_like(a.alpha_n))
            a.beta.add_(0.1 * torch.randn_like(a.beta))
            a.eps.mul_(5.0)
    return cfg, m


def reference(m, out):
    x = torch.tensor([IDS])
    with torch.no_grad():
        last = m(input_ids=x).logits[0, -1].float()
        # A KV-cache loop, not generate(): generate() would build an
        # attention mask from pad_token_id and hide the prompt's id 3.
        o = m(input_ids=x, use_cache=True)
        greedy = []
        for _ in range(8):
            greedy.append(int(o.logits[0, -1].argmax()))
            o = m(input_ids=torch.tensor([[greedy[-1]]]), past_key_values=o.past_key_values, use_cache=True)
    with open(os.path.join(out, "ref.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"ids": IDS, "last_logits": [round(v, 7) for v in last.tolist()], "greedy": greedy}, f)
        f.write("\n")
    print(out, "logits", tuple(last.shape), "top5", last.topk(5).indices.tolist(), "greedy", greedy)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "models", "testdata")

    # Apertus (v1 layout), saved by transformers itself.
    out = os.path.join(root, "apertus-tiny")
    cfg, m = make(512)
    print("state keys:", [k for k in m.state_dict() if k.startswith("model.layers.0.")])
    m.save_pretrained(out, safe_serialization=True)
    reference(m, out)

    # Apertus 1.5 layout: 656 input rows, 520-row head.
    out = os.path.join(root, "apertus15-tiny")
    os.makedirs(out, exist_ok=True)
    cfg, m = make(656)
    torch.manual_seed(1)
    head = torch.nn.Linear(64, 520, bias=False)
    with torch.no_grad():
        head.weight.normal_(0, 0.02)
    m.lm_head = head
    sd = {}
    for k, v in m.state_dict().items():
        if k.startswith("model."):
            sd["model.language_model." + k[len("model."):]] = v.contiguous()
        else:
            sd[k] = v.contiguous()
    sd["model.vision_tokenizer.quantize.embedding.weight"] = torch.zeros(8, 4)
    save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    text = {
        "model_type": "apertus1p5_text", "vocab_size": 656, "output_vocab_size": 520,
        "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "hidden_act": "xielu",
        "max_position_embeddings": 1024, "rms_norm_eps": 1e-5, "tie_word_embeddings": False,
        "rope_parameters": cfg.rope_parameters, "attention_bias": False, "mlp_bias": False,
        "qk_norm": True, "post_norm": False, "bos_token_id": 1, "eos_token_id": [2, 15], "pad_token_id": 3,
        "dtype": "float32",
    }
    write_json(os.path.join(out, "config.json"), {
        "architectures": ["Apertus1p5ForConditionalGeneration"], "model_type": "apertus1p5",
        "text_config": text, "image_token_id": 524, "audio_token_id": 527, "image_token_offset": 528,
        "audio_token_offset": 592, "tie_word_embeddings": False, "dtype": "float32",
    })
    write_json(os.path.join(out, "generation_config.json"), {"bos_token_id": 1, "eos_token_id": [2, 15], "pad_token_id": 3})
    snap = snapshot_download(TOK_REPO, revision=TOK_REVISION,
                             allow_patterns=["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"])
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copyfile(os.path.join(snap, f), os.path.join(out, f))
    reference(m, out)


if __name__ == "__main__":
    main()
