"""Per-layer reference for a real Mixtral checkpoint (first used on
Isotonic/TinyMixtral-4x248M-MoE, whose first greedy token differs from
transformers while the tiny test and a 1-layer cut of the real weights
match).

Usage: python -I scripts/verify/ref_mixtral_real_layers.py <repo> <out_dir> [prompt]

Runs MixtralForCausalLM in F32 (eager attention) on the prompt's ids (the
tokenizer's defaults, so with BOS) and saves <out_dir>/ref.safetensors:
  ids            (T,) I64
  hidden         (n+1, T, H) output_hidden_states (k = 0 the embedding,
                 the last entry after the final norm, as transformers gives)
  router_logits  (n, T, E) every layer's router logits
  logits         (T, V)
and prints, per layer, the smallest gap between the k-th and (k+1)-th
router probability over the tokens: a gap near F32 rounding means the
experts chosen there can depend on summation order. The Go side is
TestMixtralRealLayers (LIGHT_MIXTRAL_REF=<out_dir>, LIGHT_MIXTRAL_REPO).
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    repo, out = sys.argv[1], sys.argv[2]
    prompt = sys.argv[3] if len(sys.argv) > 3 else "The history of the printing press begins"
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(repo)
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32, attn_implementation="eager").eval()
    ids = tok(prompt, return_tensors="pt").input_ids
    routers = []
    for layer in m.model.layers:
        moe = getattr(layer, "block_sparse_moe", None) or layer.mlp
        moe.gate.register_forward_hook(lambda mod, a, o: routers.append((o[0] if isinstance(o, tuple) else o).detach().float()))
    with torch.no_grad():
        o = m(input_ids=ids, output_hidden_states=True)
    hidden = torch.stack([h[0] for h in o.hidden_states]).contiguous()
    rl = torch.stack([r.reshape(ids.shape[1], -1) for r in routers]).contiguous()
    k = m.config.num_experts_per_tok
    for i in range(rl.shape[0]):
        p = torch.softmax(rl[i], -1).sort(-1, descending=True).values
        gap = (p[:, k - 1] - p[:, k]).min().item()
        print(f"layer {i}: min top-{k} gap {gap:.3g}, max |logit| {rl[i].abs().max().item():.4g}")
    save_file({"ids": ids[0].contiguous(), "hidden": hidden, "router_logits": rl,
               "logits": o.logits[0].contiguous()}, os.path.join(out, "ref.safetensors"))
    with open(os.path.join(out, "ref.json"), "w") as f:
        json.dump({"repo": repo, "prompt": prompt, "ids": ids[0].tolist(),
                   "argmax_last": int(o.logits[0, -1].argmax())}, f)
    print("greedy first token", int(o.logits[0, -1].argmax()), repr(tok.decode([int(o.logits[0, -1].argmax())])))


if __name__ == "__main__":
    main()
