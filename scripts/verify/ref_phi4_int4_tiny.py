"""Tiny 4-bit Phi-4 checkpoints and their references (models/phi4_int4_test.go).

Usage: python -I scripts/verify/ref_phi4_int4_tiny.py models/testdata/phi4-int4-tiny

The 4-bit forms Phi-4 (14B, model_type phi3) is published in, on a seeded
random Phi3ForCausalLM of Phi-4's shape (grouped K/V heads, full rotary,
untied head, no RoPE scaling):

  gptq/       GPTQ ("gptq" format, as kaitchup/Phi-4-AutoRound-GPTQ-4bit):
              symmetric, group 32, ordered groups; qweight I32 (K/8, N)
              packed along K, qzeros (K/G, N/8) packed along N holding
              zero - 1, scales F16 (K/G, N), g_idx;
  awq/        AWQ GEMM (as stelterlab/phi-4-AWQ): asymmetric with zero
              points, qweight / qzeros packed along N in the order
              0 2 4 6 1 3 5 7, scales F16;
  gguf/       llama.cpp GGUF, architecture phi3 (as microsoft/phi-4-gguf):
              Q4_0 linears, embedding and head, F32 norms, the fused
              attn_qkv and ffn_up (gate rows, then up rows);
  gguf-mini/  the same for Phi-4-mini's shape: partial rotary 0.75,
              LongRoPE (rope_factors_short / _long tensors and
              rope.scaling.original_context_length), tied embedding.

The real checkpoints quantize the fused qkv_proj and gate_up_proj as single
modules, as here. bitsandbytes, auto-gptq / gptqmodel and autoawq are not
installed, so the weights are quantized here by plain round-to-nearest
following each format's documented layout (GPTQ's and AWQ's error
correction change the values, not the layout), and Q4_0 with gguf-py's
quantizer (ggml's reference rounding).

Each reference dequantizes the files written, independently of the
quantizer (GPTQ / AWQ unpacking as scripts/verify/ref_int4.py does it,
gguf-py's dequantize for Q4_0), into an F32 transformers Phi3ForCausalLM
(eager), and records the prompt's logits and generate()'s greedy tokens
with the KV cache. Light reads the same packed files with its own code, so
the two agree to F32 rounding.
"""
import json
import os
import sys

import gguf
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Phi3Config, Phi3ForCausalLM

G = 32
IDS = [1, 17, 200, 42, 8, 199, 13, 77, 156, 3, 64, 250, 19, 6, 100, 41]
NEW = 10


def base_config(mini):
    c = dict(vocab_size=256, hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=128, rope_theta=250000.0, rms_norm_eps=1e-5,
             sliding_window=None, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if not mini:
        return Phi3Config(**c, original_max_position_embeddings=128, tie_word_embeddings=False)
    rot = int(16 * 0.75) // 2
    g = torch.Generator().manual_seed(1)
    short = (1 + torch.rand(rot, generator=g)).tolist()
    long = (1 + 4 * torch.rand(rot, generator=g)).tolist()
    return Phi3Config(**c, original_max_position_embeddings=32, partial_rotary_factor=0.75, tie_word_embeddings=True,
                      rope_scaling={"rope_type": "longrope", "short_factor": short, "long_factor": long})


def random_model(cfg, seed):
    torch.manual_seed(seed)
    m = Phi3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.add_(0.2 * torch.randn_like(p))
            else:
                p.mul_(5)
    return m


def to_i32(x):
    x = x.to(torch.int64) & 0xFFFFFFFF
    return torch.where(x >= 1 << 31, x - (1 << 32), x).to(torch.int32)


def pack_gptq(w):  # (N, K) -> qweight, qzeros, scales, g_idx
    N, K = w.shape
    wg = w.float().reshape(N, K // G, G)
    scale = (wg.abs().amax(dim=2) / 7).clamp(min=1e-8).half().float()
    q = (torch.round(wg / scale[:, :, None]) + 8).clamp(0, 15).to(torch.int64).reshape(N, K)
    qt = q.T.contiguous()
    qweight = torch.zeros(K // 8, N, dtype=torch.int64)
    for j in range(8):
        qweight |= qt[j::8] << (4 * j)
    zeros = torch.full((K // G, N), 7, dtype=torch.int64)  # zero 8, stored as zero - 1
    qzeros = torch.zeros(K // G, N // 8, dtype=torch.int64)
    for j in range(8):
        qzeros |= zeros[:, j::8] << (4 * j)
    return {"qweight": to_i32(qweight), "qzeros": to_i32(qzeros), "scales": scale.T.contiguous().half(),
            "g_idx": (torch.arange(K) // G).to(torch.int32)}


AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def pack_cols(x):  # (R, N) codes -> (R, N/8), nibble i holds column 8c + AWQ_ORDER[i]
    R, N = x.shape
    out = torch.zeros(R, N // 8, dtype=torch.int64)
    for i, o in enumerate(AWQ_ORDER):
        out |= x[:, o::8].to(torch.int64) << (4 * i)
    return to_i32(out)


def pack_awq(w):  # (N, K) -> qweight, qzeros, scales
    N, K = w.shape
    wg = w.float().reshape(N, K // G, G)
    lo, hi = wg.amin(dim=2), wg.amax(dim=2)
    scale = ((hi - lo) / 15).clamp(min=1e-8).half().float()
    zero = torch.round(-lo / scale).clamp(0, 15)
    q = (torch.round(wg / scale[:, :, None]) + zero[:, :, None]).clamp(0, 15).to(torch.int64).reshape(N, K)
    return {"qweight": pack_cols(q.T.contiguous()), "qzeros": pack_cols(zero.T.contiguous().to(torch.int64)),
            "scales": scale.T.contiguous().half()}


def unpack_rows(x):
    return torch.stack([(x >> (4 * j)) & 0xF for j in range(8)], 1).reshape(x.shape[0] * 8, x.shape[1])


def unpack_cols(x, order):
    nib = torch.stack([(x >> (4 * i)) & 0xF for i in range(8)], 2)
    out = torch.empty_like(nib)
    for i, o in enumerate(order):
        out[:, :, o] = nib[:, :, i]
    return out.reshape(x.shape[0], x.shape[1] * 8)


def dequant_safetensors(path, fmt):
    """scripts/verify/ref_int4.py's unpacking, on the written file."""
    f = safe_open(path, "pt")
    sd = {}
    for n in f.keys():
        if n.endswith(".qweight"):
            p = n[: -len("qweight")]
            s = f.get_tensor(p + "scales").float()
            if fmt == "gptq":
                q = unpack_rows(f.get_tensor(n))
                z = unpack_cols(f.get_tensor(p + "qzeros"), range(8)) + 1
                gi = f.get_tensor(p + "g_idx").long()
                W = (s[gi] * (q - z[gi]).float()).T
            else:
                q = unpack_cols(f.get_tensor(n), AWQ_ORDER)
                z = unpack_cols(f.get_tensor(p + "qzeros"), AWQ_ORDER)
                gk = torch.arange(q.shape[0]) // G
                W = (s[gk] * (q - z[gk]).float()).T
            sd[p + "weight"] = W.contiguous()
        elif not n.endswith((".qzeros", ".scales", ".g_idx")):
            sd[n] = f.get_tensor(n).float()
    return sd


GGUF_NAMES = {"attn_norm": "input_layernorm", "attn_qkv": "self_attn.qkv_proj", "attn_output": "self_attn.o_proj",
              "ffn_norm": "post_attention_layernorm", "ffn_up": "mlp.gate_up_proj", "ffn_down": "mlp.down_proj"}


def write_gguf(path, cfg, sd):
    hd = cfg.hidden_size // cfg.num_attention_heads
    rot = int(hd * cfg.rope_parameters.get("partial_rotary_factor", 1.0))
    w = gguf.GGUFWriter(path, "phi3")
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_rope_dimension_count(rot)
    w.add_rope_freq_base(cfg.rope_parameters["rope_theta"])
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    rp = cfg.rope_parameters
    if rp.get("rope_type") == "longrope":
        w.add_rope_scaling_orig_ctx_len(cfg.original_max_position_embeddings)
        w.add_tensor("rope_factors_long.weight", np.array(rp["long_factor"], dtype=np.float32))
        w.add_tensor("rope_factors_short.weight", np.array(rp["short_factor"], dtype=np.float32))
    q4 = lambda k: gguf.quants.quantize(sd[k].float().numpy(), gguf.GGMLQuantizationType.Q4_0)
    f32 = lambda k: sd[k].float().numpy()
    w.add_tensor("token_embd.weight", q4("model.embed_tokens.weight"), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    w.add_tensor("output_norm.weight", f32("model.norm.weight"))
    if not cfg.tie_word_embeddings:
        w.add_tensor("output.weight", q4("lm_head.weight"), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    for i in range(cfg.num_hidden_layers):
        for g, h in GGUF_NAMES.items():
            k = f"model.layers.{i}.{h}.weight"
            if "norm" in g:
                w.add_tensor(f"blk.{i}.{g}.weight", f32(k))
            else:
                w.add_tensor(f"blk.{i}.{g}.weight", q4(k), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def dequant_gguf(path, cfg):
    r = gguf.GGUFReader(path)
    sd = {}
    for t in r.tensors:
        x = torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32))
        n = t.name[: -len(".weight")]
        if n == "token_embd":
            sd["model.embed_tokens.weight"] = x
        elif n == "output_norm":
            sd["model.norm.weight"] = x
        elif n == "output":
            sd["lm_head.weight"] = x
        elif n.startswith("blk."):
            _, i, g = n.split(".")
            sd[f"model.layers.{i}.{GGUF_NAMES[g]}.weight"] = x
    if cfg.tie_word_embeddings:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    return sd


def reference(cfg, sd, out):
    m = Phi3ForCausalLM(cfg).eval()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not (cfg.tie_word_embeddings and k == "lm_head.weight")]
    assert not missing and not unexpected, (missing, unexpected)
    m.config._attn_implementation = "eager"
    x = torch.tensor([IDS])
    with torch.no_grad():
        logits = m(input_ids=x).logits[0].contiguous()
        gen = m.generate(x, max_new_tokens=NEW, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0,
                         min_new_tokens=NEW)[0, len(IDS):].tolist()
    save_file({"logits": logits}, os.path.join(out, "ref.safetensors"))
    with open(os.path.join(out, "ref.json"), "w") as f:
        json.dump({"ids": IDS, "greedy": gen}, f)
    return gen


def quantized(sd, pack):
    out = {}
    for k, v in sd.items():
        if k.startswith("model.layers.") and k.endswith("_proj.weight"):
            p = k[: -len("weight")]
            out.update({p + n: t for n, t in pack(v).items()})
        else:
            out[k] = v.contiguous()
    return out


def main():
    root = sys.argv[1]
    for name, mini, seed in (("gptq", False, 0), ("awq", False, 0), ("gguf", False, 0), ("gguf-mini", True, 5)):
        out = os.path.join(root, name)
        os.makedirs(out, exist_ok=True)
        cfg = base_config(mini)
        sd = {k: v.detach().clone() for k, v in random_model(cfg, seed).state_dict().items()}
        if name in ("gptq", "awq"):
            qc = {"quant_method": name, "bits": 4, "group_size": G}
            if name == "gptq":
                qc.update(desc_act=False, sym=True, checkpoint_format="gptq")
                q = quantized(sd, pack_gptq)
            else:
                qc.update(version="gemm", zero_point=True)
                q = quantized(sd, pack_awq)
            path = os.path.join(out, "model.safetensors")
            save_file(q, path, metadata={"format": "pt"})
            c = cfg.to_dict()
            c["architectures"] = ["Phi3ForCausalLM"]
            c["quantization_config"] = qc
            with open(os.path.join(out, "config.json"), "w") as f:
                json.dump(c, f, indent=2)
            deq = dequant_safetensors(path, name)
        else:
            path = os.path.join(out, "model.gguf")
            write_gguf(path, cfg, sd)
            deq = dequant_gguf(path, cfg)
        err = max((deq[k] - sd[k]).abs().max().item() / sd[k].abs().max().item() for k in deq if "proj" in k)
        gen = reference(cfg, deq, out)
        print(name, "max relative weight error", round(err, 3), "greedy", gen)


if __name__ == "__main__":
    main()
