#!/usr/bin/env python3
"""Tiny Inkling-2-Mini (inkling2_loop) text-model reference for models/inkling2_test.go.

    python -I scripts/verify/ref_inkling2.py <out_dir> <out.json>

Runs transformers' own Inkling2LoopForCausalLM (transformers 5.27.1,
models/inkling2_loop) on a tiny random configuration in float32 and records
its logits. The checkpoint is written the way the release stores it
(thinkingmachines/Inkling-2-Mini, model-00001-of-00001.safetensors):

- transformers' save_pretrained gives the released naming (model.llm.*,
  attn_res.attn_queries / mlp_queries / output_query, controllers.*,
  middle_cycle_cross_pass_[kv_]queries, the unembedding padded to vocab_size);
- dtypes as in the release: F32 attention-residual queries, message queries
  and router bias, BF16 for the rest;
- routed experts as the release stores them: NVFP4 (U8 codes, two E2M1 per
  byte with the even element in the low nibble; F8E4M3 scale per 16 values;
  a per-expert F32 amax and a scalar outer_scale_denominator) for most
  layers, MXFP8 (F8E4M3 values, one E8M0 byte per 32 values) for the last
  two (the release's last four), and one layer left in BF16; gate and up
  rows interleaved (w13), as transformers' Interleave undoes on load.

The reference model is then loaded back from that folder with
from_pretrained, i.e. through transformers' own conversion mapping
(renames, vocab unpadding, message-query merge, expert dequantization), so
the naming and quantized layouts are checked, not assumed.

Recorded: the logits of a full forward over the whole sequence (no cache),
and of a cached greedy decode (prefill of the prompt, then one token at a
time with transformers' DynamicCache: the loop passes' extra cache layers,
the sliding-window layers' trimmed keys and the short-convolution states).
The prompt is longer than the sliding window (4) and the global layers'
relative-position extent (5); log-scaling starts at position 2 (n_floor 3).
"""
import json, math, os, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Inkling2LoopForCausalLM
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

out_dir, out_json = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(int(os.environ.get("INKLING2_SEED", "0")))

L = 8
LAYER_TYPES = ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid",
               "hybrid_sliding", "hybrid_sliding", "hybrid_sliding", "hybrid"]
DENSE, MXFP8 = {0}, {6, 7}  # expert storage per layer; the others are NVFP4
text = {
    "model_type": "inkling2_loop_text", "model_max_length": 4096, "torch_dtype": "bfloat16",
    "hidden_size": 32, "num_hidden_layers": L, "vocab_size": 64, "unpadded_vocab_size": 60,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
    "swa_num_attention_heads": 2, "swa_num_key_value_heads": 1, "swa_head_dim": 8,
    "d_rel": 4, "rel_extent": 5, "q_bias": False, "o_bias": False,
    "log_scaling_n_floor": 3, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-5,
    "use_value_norm_no_gamma": True, "qk_l2_clip_threshold": 2.8, "rel_l2_clip_threshold": 2.0,
    "layer_types": LAYER_TYPES,
    "local_layer_ids": [i for i, t in enumerate(LAYER_TYPES) if t == "hybrid_sliding"],
    "sconv_kernel_size": 4, "final_logit_softcapping": 2.0, "sliding_window_size": 4,
    "n_layers_per_attn_res_block": 2, "attn_res_normalize_values": True,
    "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 0, "intermediate_size": 32,
    "mlp_gate_softcap": 1.0, "mlp_up_softcap": 2.0, "route_scale": 2.0, "use_gate_bias": True,
    "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
    "eos_token_id": 59,
}
cfg = Inkling2LoopTextConfig(**text)
assert (cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes) == (2, 6, 3)
assert cfg.moe_intermediate_size == 32 and cfg.conv_kernel_size == 4 and cfg.layer_types == LAYER_TYPES

# Random weights: transformers' init zeroes the residual queries and the
# dynamic convolutions' static taps and sets the clip scales to one, which
# would leave those paths untested.
model = Inkling2LoopForCausalLM(cfg).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        n = name.split(".")[-1]
        if name.endswith("layernorm.weight") or "embed_norm" in name or name == "model.norm.weight" or n == "scale":
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif n == "query":
            p.copy_(torch.randn_like(p))
        elif n in ("proj",):
            p.copy_(0.5 * torch.randn_like(p))
        elif n in ("static_weight",) or (name.endswith("conv1d.weight")):
            p.copy_(0.3 * torch.randn_like(p))
        elif name.endswith("embed_tokens.weight"):
            p.copy_(torch.randn_like(p))
        elif n in ("gate_up_proj", "down_proj") and p.dim() == 3:
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
        else:  # linears (out, in)
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
    for name, b in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            b.copy_(0.1 * torch.randn_like(b))

model.save_pretrained(out_dir)
src = os.path.join(out_dir, "model.safetensors")
with safe_open(src, "pt") as f:
    sd = {k: f.get_tensor(k) for k in f.keys()}
os.remove(src)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def nvfp4(w):
    """(E, R, C) -> codes U8 (E, R, C/2), scales F8E4M3 (E, R, C/16), amax F32 (E,), denominator F32 (1,)."""
    E, R, C = w.shape
    amax = w.abs().amax(dim=(1, 2)).float()
    den = torch.tensor([6.0 * 448.0])
    factor = amax / den
    blocks = w.reshape(E, R, C // 16, 16)
    s = (blocks.abs().amax(-1) / 6.0 / factor[:, None, None]).to(torch.float8_e4m3fn)
    step = s.float() * factor[:, None, None]
    q = blocks / step.clamp(min=1e-30)[..., None]
    mag = (q.abs()[..., None] - E2M1).abs().argmin(-1)
    code = (mag | ((q < 0) & (mag > 0)).long() << 3).to(torch.uint8).reshape(E, R, C)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.contiguous(), s.contiguous(), amax, den


def mxfp8(w):
    """(E, R, C) -> values F8E4M3 (E, R, C), scales U8 E8M0 (E, R, C/32)."""
    E, R, C = w.shape
    blocks = w.reshape(E, R, C // 32, 32)
    e = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp(min=1e-30) / 448.0)).clamp(-127, 127)
    vals = (blocks / torch.exp2(e)[..., None]).to(torch.float8_e4m3fn).reshape(E, R, C)
    return vals.contiguous(), (e + 127).to(torch.uint8).contiguous()


F32_KEYS = ("attn_res.", "middle_cycle_cross_pass", "mlp.gate.bias")
out = {}
for k, t in sd.items():
    if ".mlp.experts.w" in k:
        layer = int(k.split(".")[3])
        if layer in DENSE:
            out[k] = t.to(torch.bfloat16)
        elif layer in MXFP8:
            out[k], out[k + "_scale"] = mxfp8(t.float())
        else:
            out[k], out[k + "_scale"], out[k + "_amax"], out[k + "_outer_scale_denominator"] = nvfp4(t.float())
    elif any(s in k for s in F32_KEYS):
        out[k] = t.float().contiguous()
    else:
        out[k] = t.to(torch.bfloat16).contiguous()
save_file(out, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
json.dump({"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
           "eos_token_id": 59, "text_config": text,
           "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}},
          open(os.path.join(out_dir, "config.json"), "w"), indent=1)
for f in os.listdir(out_dir):
    if f not in ("model.safetensors", "config.json"):
        os.remove(os.path.join(out_dir, f))

# The reference: loaded back through transformers' conversion mapping.
ref, info = Inkling2LoopForCausalLM.from_pretrained(out_dir, config=cfg, dtype=torch.float32, output_loading_info=True)
ref.eval()
bad = {k: v for k, v in info.items() if v and k != "mismatched_keys"} | ({"mismatched": info["mismatched_keys"]} if info.get("mismatched_keys") else {})
assert not bad, bad
with torch.no_grad():  # the loaded experts are the stored values, dequantized
    for i in range(L):
        a, b = model.model.layers[i].mlp.experts, ref.model.layers[i].mlp.experts
        for n in ("gate_up_proj", "down_proj"):
            d = (getattr(a, n) - getattr(b, n)).abs().max().item()
            assert d < 0.3 * getattr(a, n).abs().max().item(), (i, n, d)
            assert (d == 0) == (i in DENSE) or i in DENSE, (i, n, d)

g = torch.Generator().manual_seed(1)
prompt = torch.randint(0, 60, (1, 7), generator=g)
STEPS = 5
with torch.no_grad():
    o = ref(prompt, use_cache=True)
    dec_logits, ids = [o.logits[0]], prompt
    cache = o.cache
    for _ in range(STEPS):
        nxt = o.logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        o = ref(nxt, cache=cache, use_cache=True)
        cache = o.cache
        dec_logits.append(o.logits[0])
    dec = torch.cat(dec_logits, 0)  # (S, V) for every input position
    full = ref(ids, use_cache=False).logits[0]
    assert len(cache.layers) == L + 2 * 4, len(cache.layers)
print("cached vs full max diff", (dec - full).abs().max().item(), "ids", ids.tolist())
json.dump({"IDs": ids[0].tolist(), "Prompt": prompt.shape[1],
           "Full": [round(v, 7) for v in full.flatten().tolist()],
           "Decode": [round(v, 7) for v in dec.flatten().tolist()]}, open(out_json, "w"))
