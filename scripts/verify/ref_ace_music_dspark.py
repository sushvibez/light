"""Tiny-weight reference for Light's ACE Music DSpark drafter.

Builds a small random drafter in the release's layout (config.json and
model.safetensors: fc, hidden_norm, two draft layers, norm, the Markov head
and copies of the target's table) for the tiny looped LM of
ref_ace_music_lm.py, then decodes greedily with the ACE Music V1 Flash
code's own DSparkDrafter (backend/pytorch/nanovllm/dspark.py, Apache-2.0)
in the rounds of speculative.greedy_round: draft after the anchor, verify
[anchor, drafts], keep the agreeing prefix plus the target's token, append
the kept positions' features. The target is the release's looped model
(load_looped_model, depth 2, float32); its features are the outputs of
the drafter's logical layers, read with forward hooks, and each
verification is a whole forward over the sequence (a cache gives the same
rows). The Markov head is set to follow the bigrams of plain greedy
decoding, so rounds accept some drafts and reject others.

Records the prompt, plain greedy decoding, every round (anchor, drafts,
accepted, committed) and the first round's slot scores.

Usage: python -I ref_ace_music_dspark.py <ace-music-code-dir> <tiny-lm-dir> <out-dir>
"""

import json
import os
import sys
from pathlib import Path

os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"

# A CPU reference: keep Transformers off flash-linear-attention's GPU kernels.
sys.modules["fla"] = None

import numpy as np
import torch
from safetensors.torch import save_file

code, lmdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(code))
from acemusic.backend.pytorch.lm_transformers import load_looped_model  # noqa: E402
from acemusic.backend.pytorch.nanovllm.dspark import DSparkDrafter  # noqa: E402
from acemusic.backend.pytorch.nanovllm import layers as nano_layers  # noqa: E402

nano_layers.triton = None  # on the CPU: silu_mul's plain silu(gate) * up, not its Triton kernel

torch.manual_seed(3)
model, _ = load_looped_model(lmdir, device=torch.device("cpu"), dtype=torch.float32)
D, V = model.config.hidden_size, model.config.vocab_size
TAPS, COUNT, N = [1, 6, 23, 26, 29], 7, 40
H, KV, HD, I, LAYERS = 2, 1, 16, 48, 2
PROMPT = [5, 17, 3, 88, 42, 9, 61, 30, 2]

visits = {}
for index, layer in enumerate(model.model.layers):
    layer.register_forward_hook(lambda m, a, o, i=index: visits.__setitem__(i, o[0] if isinstance(o, tuple) else o))


def target(seq):
    """Logits of every position and the drafter's features of every position."""
    visits.clear()
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([seq]), use_cache=False).logits[0].float()
    assert len(visits) == len(model.model.layers), len(visits)
    return logits, torch.cat([visits[v][0] for v in TAPS], dim=-1)


plain, seq = [], list(PROMPT)
for _ in range(N):
    logits, _ = target(seq)
    plain.append(int(logits[-1].argmax()))
    seq.append(plain[-1])
print("plain greedy:", plain)

# A random drafter whose Markov head knows the bigrams of plain decoding.
state = {
    "fc.weight": torch.randn(D, len(TAPS) * D) / (len(TAPS) * D) ** 0.5,
    "hidden_norm.weight": 0.1 * torch.randn(D),
    "norm.weight": 0.1 * torch.randn(D),
    "embed_tokens.weight": model.model.embed_tokens.weight.detach().clone(),
    "lm_head.weight": model.model.embed_tokens.weight.detach().clone(),
}
for i in range(LAYERS):
    p = f"layers.{i}."
    for name, shape in (("self_attn.q_proj", (H * HD, D)), ("self_attn.k_proj", (KV * HD, D)),
                        ("self_attn.v_proj", (KV * HD, D)), ("self_attn.o_proj", (D, H * HD)),
                        ("mlp.gate_proj", (I, D)), ("mlp.up_proj", (I, D)), ("mlp.down_proj", (D, I))):
        state[p + name + ".weight"] = torch.randn(*shape) / shape[1] ** 0.5
    for name, size in (("input_layernorm", D), ("post_attention_layernorm", D), ("self_attn.q_norm", HD),
                       ("self_attn.k_norm", HD)):
        state[p + name + ".weight"] = 0.1 * torch.randn(size)
w1 = torch.eye(V) + 0.05 * torch.randn(V, V)
w2 = 0.1 * torch.randn(V, V)
chain = [PROMPT[-1]] + plain
for a, b in zip(chain, chain[1:]):
    w2[:, a] = 0.1 * torch.randn(V)
    w2[b, a] = 8.0
state["markov_head.markov_w1.weight"] = w1
state["markov_head.markov_w2.weight"] = w2
drafter_dir = out / "drafter"
drafter_dir.mkdir(parents=True, exist_ok=True)
save_file({k: v.contiguous() for k, v in state.items()}, str(drafter_dir / "model.safetensors"))
config = {
    "architectures": ["Qwen3DSparkModel"], "block_size": 8, "head_dim": HD, "hidden_act": "silu", "hidden_size": D,
    "intermediate_size": I, "layer_types": ["full_attention"] * LAYERS, "markov_head_type": "vanilla",
    "markov_rank": V, "mask_token_id": V - 1, "model_type": "qwen3", "num_attention_heads": H,
    "num_hidden_layers": LAYERS, "num_key_value_heads": KV, "num_target_layers": 32, "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"}, "target_layer_ids": TAPS,
    "target_layer_ids_by_depth": {"1": [1, 6, 15, 18, 21], "2": TAPS, "3": [1, 6, 31, 34, 37]},
    "tie_word_embeddings": False, "vocab_size": V,
}
(drafter_dir / "config.json").write_text(json.dumps(config, indent=1))

drafter = DSparkDrafter(drafter_dir, embed=model.model.embed_tokens, head=model.lm_head.weight, rows=None,
                        device=torch.device("cpu"), dtype=torch.float32, context=4096, count=COUNT)

# speculative.greedy_round, round after round.
seq = list(PROMPT)
logits, feats = target(seq)
drafter.reset()
drafter.append(feats)
pending = int(logits[-1].argmax())
tokens_out, rounds, first_scores = [pending], [], None
while len(tokens_out) < N:
    scores = []

    def choose(row):
        scores.append(row.float().clone())
        return row.argmax(dim=-1), None

    with torch.inference_mode():
        drafts, rows, _ = drafter.draft(pending, choose, COUNT)
    logits, feats = target(seq + [pending] + drafts)
    best = logits[len(seq):].argmax(dim=-1).tolist()
    accepted = 0
    for index, row in enumerate(rows):
        if row != best[index]:
            break
        accepted += 1
    committed = drafts[:accepted] + [best[accepted]]
    with torch.inference_mode():
        drafter.append(feats[len(seq) : len(seq) + accepted + 1])
    seq += [pending] + drafts[:accepted]
    rounds.append({"anchor": pending, "drafts": drafts, "accepted": accepted, "committed": committed})
    if first_scores is None:
        first_scores = torch.stack(scores)
    tokens_out += committed
    pending = committed[-1]
assert tokens_out[:N] == plain, (tokens_out[:N], plain)
print("rounds:", [r["accepted"] for r in rounds])
np.save(out / "first_scores.npy", first_scores.numpy().astype(np.float32))
(out / "case.json").write_text(json.dumps({"prompt": PROMPT, "count": COUNT, "n": N, "plain": plain,
                                           "rounds": rounds}))
