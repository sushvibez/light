#!/usr/bin/env python3
"""Nemotron-H reference for models/nemotron_h_test.go.

    .venv/bin/python scripts/verify/ref_nemotron_h.py <dir> <out.json>

Writes a seeded random tiny checkpoint to <dir> (config.json with a
hybrid_override_pattern and model.safetensors with the backbone.* names, as
NVIDIA's repos have) and to <out.json>, from transformers' NemotronH:

  logits       float64, one forward over ids (longer than chunk_size and not a
               multiple of it)
  drift_chunks, drift_steps   largest difference from them of the same model
               fed in uneven pieces / a prefill and then token by token
  drift_bf16   the same for the model in BF16: the test's BF16 tolerance
  greedy       ids of a greedy continuation

time_step_min is 0 here: transformers bounds dt from below by it in a prefill
but not in its one-token step, NVIDIA's own modeling file and mamba_ssm in
neither, so only without it is one reference one model.
"""
import json, os, sys
import torch
from safetensors.torch import save_file
from transformers import NemotronHConfig, NemotronHForCausalLM

PATTERN = "M-M*-MM*-"
CFG = dict(
    vocab_size=80, hidden_size=40, intermediate_size=64, num_attention_heads=6, num_key_value_heads=2, head_dim=8,
    mamba_num_heads=6, mamba_head_dim=12, n_groups=3, ssm_state_size=10, conv_kernel=4, expand=2, chunk_size=8,
    time_step_min=0.0, time_step_max=0.1, time_step_floor=1e-4, layer_norm_epsilon=1e-5, max_position_embeddings=256,
    attention_bias=False, mlp_bias=False, use_bias=False, use_conv_bias=True, mamba_proj_bias=False,
    mlp_hidden_act="relu2", mamba_hidden_act="silu", tie_word_embeddings=False, attention_dropout=0.0, hidden_dropout=0.0,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
)
NAMES = {"M": "linear_attention", "-": "mlp", "*": "full_attention"}


def feed(m, ids, pieces):
    cache, out, off = None, [], 0
    for n in pieces:
        r = m(ids[:, off:off + n], past_key_values=cache, use_cache=True)
        cache = r.past_key_values
        out.append(r.logits)
        off += n
    assert off == ids.shape[1]
    return torch.cat(out, 1).double()


@torch.no_grad()
def main(d, out):
    torch.manual_seed(7)
    cfg = NemotronHConfig(layer_types=[NAMES[c] for c in PATTERN], **CFG | {"time_step_min": 0.001})  # its init takes the log
    cfg._attn_implementation = "eager"
    m = NemotronHForCausalLM(cfg).eval()
    cfg.time_step_min = 0.0
    for x in m.modules():
        if hasattr(x, "time_step_min"):
            x.time_step_min = 0.0
    for n, p in m.named_parameters():
        if p.ndim == 2:
            p.normal_(0, 1.0 / p.shape[1] ** 0.5)
        elif n.endswith(("norm.weight", "norm_f.weight")):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif n.endswith("conv1d.weight"):
            p.copy_(0.5 * torch.randn_like(p))
        elif n.endswith("conv1d.bias"):
            p.copy_(0.1 * torch.randn_like(p))
        elif n.endswith("dt_bias"):
            p.copy_(torch.linspace(-4, 0.5, p.numel()))
        elif n.endswith(".D"):
            p.copy_(1 + 0.3 * torch.randn_like(p))
    m.to(torch.bfloat16).to(torch.float32)  # BF16 values, as the real weights, so a BF16 load is exact

    ids = torch.randint(3, CFG["vocab_size"], (1, 45))
    uneven = [3, 1, 13, 8, 2, 18]
    steps = [17] + [1] * 28
    bf = feed(m.to(torch.bfloat16), ids, [45])
    bf_steps = feed(m, ids, steps)
    m.to(torch.float64)
    full = feed(m, ids, [45])
    drift = lambda x: float((x - full).abs().max())

    greedy, cur = [], ids
    for _ in range(16):
        cur = torch.cat([cur, m(cur, use_cache=False).logits[:, -1:].argmax(-1)], 1)
        greedy.append(int(cur[0, -1]))

    os.makedirs(d, exist_ok=True)
    state = {}
    for k, v in m.state_dict().items():
        k = k.replace("model.embed_tokens.", "backbone.embeddings.").replace("model.", "backbone.")
        state[k] = v.to(torch.float32).contiguous().clone()
    save_file(state, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(d, "config.json"), "w", newline="\n") as f:
        json.dump(dict(architectures=["NemotronHForCausalLM"], model_type="nemotron_h", torch_dtype="bfloat16",
                       num_hidden_layers=len(PATTERN), hybrid_override_pattern=PATTERN, **CFG), f, indent=1)
    res = dict(vocab=CFG["vocab_size"], ids=ids[0].tolist(), uneven=uneven, prefill=steps[0], greedy=greedy,
               drift_chunks=drift(feed(m, ids, uneven)), drift_steps=drift(feed(m, ids, steps)),
               drift_bf16=max(drift(bf), drift(bf_steps)), logits=[round(v, 7) for v in full.flatten().tolist()])
    with open(out, "w", newline="\n") as f:
        json.dump(res, f)
    print("\n".join(sorted(state)))
    print({k: v for k, v in res.items() if k != "logits"}, "max logit", float(full.abs().max()))


main(sys.argv[1], sys.argv[2])
