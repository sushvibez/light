"""Tiny-weight reference for Mixtral (model_type mixtral).

Usage: python -I scripts/verify/ref_mixtral_tiny.py models/testdata/mixtral-tiny

A seeded random MixtralForCausalLM (4 experts, top-2, grouped K/V heads) is
written in the Hub's layout, as mistralai/Mixtral-8x7B-v0.1 ships it:

    model.layers.{i}.block_sparse_moe.gate.weight          (E, H) router
    model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight (I, H) gate
    model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight (I, H) up
    model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight (H, I) down

and as a llama.cpp GGUF (model.gguf, F32: architecture "llama" with
stacked ffn_{gate,up,down}_exps and the converter's Q / K row permutation,
as convert_hf_to_gguf.py writes Mixtral), then loaded back with from_pretrained (transformers' own conversion of that
layout into its fused experts) for the reference: prompt logits (F32, eager)
and generate()'s greedy tokens with the KV cache, in ref.json /
ref.safetensors (models/mixtral_test.go). Mixtral's routing in transformers
5.21 (MixtralTopKRouter): softmax over all experts in F32, top-k, the k
weights renormalised to sum 1; jitter noise only in training. The script
takes the first seed where every token's k-th and (k+1)-th router
probabilities are at least GAP apart (so the experts chosen cannot depend on
float rounding) and the greedy reply has at least 6 distinct tokens.
"""
import json
import os
import sys

import gguf
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import MixtralConfig, MixtralForCausalLM

GAP = 1e-3
IDS = [1, 17, 200, 42, 8, 199, 13, 77, 156, 3, 64, 250, 19, 6, 100, 41]
NEW = 10


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for seed in range(100):
        if build(out, seed):
            return
    sys.exit("no seed without a routing near-tie")


def build(out, seed):
    cfg = MixtralConfig(vocab_size=256, hidden_size=32, intermediate_size=32, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_local_experts=4,
                        num_experts_per_tok=2, max_position_embeddings=128, rope_theta=1e6, rms_norm_eps=1e-5,
                        sliding_window=None, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2,
                        router_jitter_noise=0.1)  # training only: must not change inference
    torch.manual_seed(seed)
    m = MixtralForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.add_(0.2 * torch.randn_like(p))
            elif name.endswith("mlp.gate.weight"):
                p.normal_(0, 0.5)  # decisive routing
            else:
                p.mul_(5)
    hub = {}
    for k, v in m.state_dict().items():
        if ".mlp.experts.gate_up_proj" in k:  # (E, 2I, H): gate rows, then up rows
            p = k.replace(".mlp.experts.gate_up_proj", ".block_sparse_moe.experts.")
            I = v.shape[1] // 2
            for e in range(v.shape[0]):
                hub[f"{p}{e}.w1.weight"] = v[e, :I].clone()
                hub[f"{p}{e}.w3.weight"] = v[e, I:].clone()
        elif ".mlp.experts.down_proj" in k:  # (E, H, I)
            p = k.replace(".mlp.experts.down_proj", ".block_sparse_moe.experts.")
            for e in range(v.shape[0]):
                hub[f"{p}{e}.w2.weight"] = v[e].clone()
        elif ".mlp.gate.weight" in k:
            hub[k.replace(".mlp.gate.", ".block_sparse_moe.gate.")] = v.clone()
        else:
            hub[k] = v.clone().contiguous()
    save_file(hub, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    cfg.save_pretrained(out)

    ref = MixtralForCausalLM.from_pretrained(out, dtype=torch.float32, attn_implementation="eager").eval()
    for (k, a), b in zip(m.state_dict().items(), ref.state_dict().values()):
        assert torch.equal(a, b), f"{k}: the Hub layout did not load back"
    gaps = []

    def hook(mod, args, outp):
        probs = torch.softmax(outp[0].float(), -1).sort(-1, descending=True).values
        k = cfg.num_experts_per_tok
        gaps.append((probs[:, k - 1] - probs[:, k]).min().item())

    for layer in ref.model.layers:
        layer.mlp.gate.register_forward_hook(hook)
    x = torch.tensor([IDS])
    with torch.no_grad():
        logits = ref(input_ids=x).logits[0].contiguous()
        gen = ref.generate(x, max_new_tokens=NEW, do_sample=False, use_cache=True, eos_token_id=None,
                           pad_token_id=0, min_new_tokens=NEW)[0, len(IDS):].tolist()
    print("seed", seed, "min top-k gap", min(gaps))
    if min(gaps) < GAP or len(set(gen)) < 6:  # also a reply that is not one token repeated
        return False
    save_file({"logits": logits}, os.path.join(out, "ref.safetensors"))
    with open(os.path.join(out, "ref.json"), "w") as f:
        json.dump({"ids": IDS, "greedy": gen}, f)
    print("greedy", gen)
    write_gguf(os.path.join(out, "model.gguf"), cfg, m.state_dict())
    return True


def permute(w, heads):
    """convert_hf_to_gguf.py's LlamaModel.permute (rows of each head interleaved)."""
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def write_gguf(path, cfg, sd):
    w = gguf.GGUFWriter(path, "llama")
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_rope_dimension_count(cfg.head_dim)
    w.add_rope_freq_base(cfg.rope_parameters["rope_theta"])
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_expert_count(cfg.num_local_experts)
    w.add_expert_used_count(cfg.num_experts_per_tok)
    f = lambda k: sd[k].float().numpy()
    w.add_tensor("token_embd.weight", f("model.embed_tokens.weight"))
    w.add_tensor("output_norm.weight", f("model.norm.weight"))
    w.add_tensor("output.weight", f("lm_head.weight"))
    I = cfg.intermediate_size
    for i in range(cfg.num_hidden_layers):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        w.add_tensor(b + "attn_norm.weight", f(p + "input_layernorm.weight"))
        w.add_tensor(b + "attn_q.weight", permute(f(p + "self_attn.q_proj.weight"), cfg.num_attention_heads))
        w.add_tensor(b + "attn_k.weight", permute(f(p + "self_attn.k_proj.weight"), cfg.num_key_value_heads))
        w.add_tensor(b + "attn_v.weight", f(p + "self_attn.v_proj.weight"))
        w.add_tensor(b + "attn_output.weight", f(p + "self_attn.o_proj.weight"))
        w.add_tensor(b + "ffn_norm.weight", f(p + "post_attention_layernorm.weight"))
        w.add_tensor(b + "ffn_gate_inp.weight", f(p + "mlp.gate.weight"))
        gu = f(p + "mlp.experts.gate_up_proj")  # (E, 2I, H)
        w.add_tensor(b + "ffn_gate_exps.weight", np.ascontiguousarray(gu[:, :I]))
        w.add_tensor(b + "ffn_up_exps.weight", np.ascontiguousarray(gu[:, I:]))
        w.add_tensor(b + "ffn_down_exps.weight", f(p + "mlp.experts.down_proj"))  # (E, H, I)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main()
