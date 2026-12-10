#!/usr/bin/env python3
"""Tiny references for the decoder families ported from Candle's list
(models/candle_families_test.go).

    C:/Workspace/Self/light-venv/Scripts/python.exe -I scripts/verify/ref_candle_families.py [family ...]

For each family it builds a seeded small random transformers model (F32
weights; norm weights and biases perturbed so the gain, the bias and the
mean-centring all matter; projections scaled up so attention is far from
uniform), saves it to models/testdata/<family>-tiny/ (config.json,
model.safetensors) and writes ref.json there: the prompt ids, the logits of
every position from one float64 forward (eager attention), and 8 greedy
tokens from model.generate (float64, KV cache).

Families: phi (phi-1 / phi-2: partial rotary, parallel attention + MLP,
LayerNorm, gelu_new MLP, biases incl. lm_head), gemma (v1: GeGLU, sqrt(D)
embedding scale, (1 + w) RMSNorm, MQA), starcoder2 (LayerNorm with bias,
GELU-tanh MLP, biases, sliding window 4), stablelm (partial rotary,
LayerNorm, qkv bias, per-head qk LayerNorm, parallel residual, GQA), olmo2
(post-norms only, RMSNorm over the full q / k projections), smollm3 (a NoPE
layer), mpt (ALiBi with 6 heads, bias-free LayerNorm, fused Wqkv, clip_qkv).
"""
import json, os, sys
import torch
from safetensors.torch import save_file
import transformers as tf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models", "testdata")
IDS = [5, 17, 200, 42, 8, 199, 13, 77, 156, 3, 64, 150, 19, 6]


def families():
    return {
        "phi": lambda: tf.PhiForCausalLM(tf.PhiConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, partial_rotary_factor=0.5,
            hidden_act="gelu_new", layer_norm_eps=1e-5, max_position_embeddings=128,
            rope_theta=10000.0, tie_word_embeddings=False, qk_layernorm=False,
            bos_token_id=1, eos_token_id=2)),
        "gemma": lambda: tf.GemmaForCausalLM(tf.GemmaConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=1, head_dim=24,
            hidden_activation="gelu_pytorch_tanh", rms_norm_eps=1e-6, max_position_embeddings=128,
            rope_theta=10000.0, bos_token_id=1, eos_token_id=2, pad_token_id=0)),
        "starcoder2": lambda: tf.Starcoder2ForCausalLM(tf.Starcoder2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, hidden_act="gelu_pytorch_tanh",
            norm_epsilon=1e-5, max_position_embeddings=128, rope_theta=10000.0, use_bias=True,
            sliding_window=4, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2)),
        "stablelm": lambda: tf.StableLmForCausalLM(tf.StableLmConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, partial_rotary_factor=0.25,
            hidden_act="silu", layer_norm_eps=1e-5, max_position_embeddings=128, rope_theta=10000.0,
            use_qkv_bias=True, qk_layernorm=True, use_parallel_residual=True,
            tie_word_embeddings=False, bos_token_id=1, eos_token_id=2)),
        "olmo2": lambda: tf.Olmo2ForCausalLM(tf.Olmo2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
            max_position_embeddings=128, rope_theta=10000.0, tie_word_embeddings=False,
            pad_token_id=0, bos_token_id=1, eos_token_id=2)),
        "smollm3": lambda: tf.SmolLM3ForCausalLM(tf.SmolLM3Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6,
            max_position_embeddings=128, rope_theta=10000.0, no_rope_layer_interval=2,
            tie_word_embeddings=True, pad_token_id=0, bos_token_id=1, eos_token_id=2)),
        "mpt": lambda: tf.MptForCausalLM(tf.MptConfig(
            vocab_size=256, d_model=48, n_heads=6, n_layers=2, expansion_ratio=4, max_seq_len=128,
            layer_norm_epsilon=1e-5,
            attn_config={"alibi": True, "alibi_bias_max": 8, "clip_qkv": 1.5},
            bos_token_id=1, eos_token_id=2, pad_token_id=0)),
        "mamba": lambda: tf.MambaForCausalLM(tf.MambaConfig(
            vocab_size=256, hidden_size=48, state_size=8, num_hidden_layers=2, expand=2,
            conv_kernel=4, time_step_rank=6, layer_norm_epsilon=1e-5, use_bias=False,
            use_conv_bias=True, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0)),
    }


def perturb(m):
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            n = name.lower()
            if name.endswith(("A_log", "mixer.D")):  # Mamba: keep A = -exp(A_log) a decay
                p.add_(0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("conv1d.weight"):
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)
            elif "norm" in n:
                p.add_(0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            elif p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5 * (1.5 if "emb" in n or "wte" in n else 1.0))


def run(name, build):
    torch.manual_seed(0)
    m = build().eval()
    perturb(m)
    out = os.path.join(ROOT, f"{name}-tiny")
    os.makedirs(out, exist_ok=True)
    m.save_pretrained(out, safe_serialization=True)
    for f in ("generation_config.json",):
        p = os.path.join(out, f)
        if os.path.exists(p):
            os.remove(p)
    m64 = m.double()
    m64.config._attn_implementation = "eager"
    x = torch.tensor([IDS])
    with torch.no_grad():
        logits = m64(input_ids=x).logits[0]
        gen = m64.generate(x, max_new_tokens=8, do_sample=False, min_new_tokens=8,
                           pad_token_id=0, eos_token_id=None)[0, len(IDS):].tolist()
    V = logits.shape[-1]
    ref = {"family": name, "model_type": m.config.model_type, "transformers": tf.__version__,
           "ids": IDS, "vocab": V, "logits": [round(v, 7) for v in logits.flatten().tolist()], "greedy": gen}
    with open(os.path.join(out, "ref.json"), "w") as f:
        json.dump(ref, f)
    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
    top = logits[-1].topk(3)
    print(f"{name}: {size / 1024:.0f} KiB, last top3 {top.indices.tolist()} {[round(v, 3) for v in top.values.tolist()]}, greedy {gen}")


if __name__ == "__main__":
    fams = families()
    for name in sys.argv[1:] or fams:
        run(name, fams[name])
