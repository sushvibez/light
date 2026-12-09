#!/usr/bin/env python3
"""Tiny Jais 3 (K2-Horizon) reference for models/jais3_test.go.

    python -I scripts/verify/ref_jais3.py <code_dir> [out_dir]

Jais 3 ships its model as remote code (modeling_k2_horizon.py,
configuration_k2_horizon.py). code_dir must be a new, empty scratch folder
(or one this script filled before): the two files are downloaded there from
inception42/Jais-3-0.9B at a pinned revision and imported from it as a
package. Treat them as untrusted; run with python -I.

Writes out_dir (default models/testdata/jais3-tiny): a seeded tiny-random
K2HorizonForCausalLM in F32 shaped like Jais-3-0.9B (YaRN RoPE with a top
level rope_theta, GQA, SwiGLU, untied head) but with layernorm_num_groups 4
(the 7B / 32B value) and head_dim * heads != hidden_size; norm weights are
perturbed so the per-group statistics matter. ref.json holds the prompt
ids, the last-position logits (eager attention, CPU) and 8 greedy tokens
decoded with the KV cache.
"""
import importlib
import importlib.machinery
import importlib.util
import json
import os
import sys

import torch
from huggingface_hub import hf_hub_download

REPO = "inception42/Jais-3-0.9B"
REVISION = "f60226d182719d74a6262d096f22d0ca277be7dd"
FILES = ["configuration_k2_horizon.py", "modeling_k2_horizon.py"]
IDS = [5, 17, 300, 42, 8, 499, 13, 77, 256, 3, 64, 250, 19, 6, 400, 41, 2, 90]


def load_code(code_dir):
    os.makedirs(code_dir, exist_ok=True)
    for f in FILES:
        if not os.path.exists(os.path.join(code_dir, f)):
            hf_hub_download(REPO, f, revision=REVISION, local_dir=code_dir)
    name = "k2_horizon_remote"  # a namespace package over code_dir, for the relative import
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = [os.path.abspath(code_dir)]
    sys.modules[name] = importlib.util.module_from_spec(spec)
    cfg_mod = importlib.import_module(name + ".configuration_k2_horizon")
    mdl_mod = importlib.import_module(name + ".modeling_k2_horizon")
    return cfg_mod.K2HorizonConfig, mdl_mod.K2HorizonForCausalLM


def main():
    code_dir = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "..", "models", "testdata", "jais3-tiny")
    Config, Model = load_code(code_dir)
    cfg = Config(
        vocab_size=512, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=24, hidden_act="silu",
        max_position_embeddings=1024, rms_norm_eps=1e-6, tie_word_embeddings=False,
        rope_theta=1000000.0,
        rope_parameters={"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 64,
                         "attention_factor": 1.2772588722239782, "beta_fast": 128.0, "beta_slow": 4.0,
                         "truncate": True},
        attention_bias=False, use_sliding_window=False, sliding_window=None,
        num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0, mlp_only_layers=[0, 1, 2],
        query_key_norm=False, layernorm_num_groups=4, rope_head_dim=24, attention_gate_func=None,
        bos_token_id=0, eos_token_id=1, pad_token_id=None,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    m = Model(cfg).eval().float()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.add_(0.5 * torch.randn_like(p))
    print("rope:", m.model.rotary_emb.rope_type, "attention_scaling", m.model.rotary_emb.attention_scaling)
    m.save_pretrained(out, safe_serialization=True)
    # The saved config references the remote code (auto_map) but carries no
    # .py files: drop the map; Light reads model_type.
    p = os.path.join(out, "config.json")
    with open(p, encoding="utf-8") as f:
        c = json.load(f)
    c.pop("auto_map", None)
    # Jais-3-0.9B's config.json keeps rope_theta at the top level, beside a
    # yarn rope_parameters block without it: write it that way.
    c["rope_theta"] = c["rope_parameters"].pop("rope_theta")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(c, f, indent=2)
        f.write("\n")

    x = torch.tensor([IDS])
    with torch.no_grad():
        last = m(input_ids=x).logits[0, -1].float()
        # A KV-cache loop, not generate() (which masks pad_token_id ids).
        o = m(input_ids=x, use_cache=True)
        greedy = []
        for _ in range(8):
            greedy.append(int(o.logits[0, -1].argmax()))
            o = m(input_ids=torch.tensor([[greedy[-1]]]), past_key_values=o.past_key_values, use_cache=True)
    ref = {"ids": IDS, "last_logits": [round(v, 7) for v in last.tolist()], "greedy": greedy}
    with open(os.path.join(out, "ref.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(ref, f)
        f.write("\n")
    print("top5", last.topk(5))
    print("greedy", greedy)
    print("wrote", out)


if __name__ == "__main__":
    main()
