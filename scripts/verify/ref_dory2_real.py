#!/usr/bin/env python3
"""Real-weight Nemotron Dory2.0 reference for models/dory2_real_test.go.

    python -I scripts/verify/ref_dory2_real.py <dory2.py> <snapshot dir> <out dir> [steps]

<dory2.py> is the release's vLLM model file (see ref_dory2.py: the fork's
vllm/model_executor/models/dory2.py); <snapshot dir> holds
nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 (config.json, the safetensors
shards, tokenizer.json, chat_template.jinja). The model runs on the CPU in
float64 through ref_dory2.py's stubs of vLLM's runtime pieces (linear
layers, RMSNorm, paged attention, the gated delta product kernel's
arithmetic), executed from that file so both scripts share them; the BF16
weights are widened to float64 one tensor at a time (about 33 GB in all).

The prompt is transformers' chat template render of one user message with
the generation prompt (thinking on, the template's default), tokenized with
PreTrainedTokenizerFast (transformers has no dory2 config class, so
AutoTokenizer does not load it) without added special tokens.

Written to <out dir>:
- ref.json: question, rendered prompt, prompt ids, vocab, steps, the greedy
  tokens at 4 loops, their margins over the runner-up and their text;
- prefill_1.f32 / prefill_4.f32: logits (float32) at every prompt position
  of one forward at 1 and 4 loops;
- steps_4.f32: the logits of each greedy step after the first at 4 loops
  (per-loop KV caches), steps - 1 rows.
"""
import contextlib
import importlib.util
import json
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

model_file, snap, out_dir = sys.argv[1:4]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 32
os.makedirs(out_dir, exist_ok=True)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(os.cpu_count())

# ref_dory2.py's stubs (from its "stubs" marker up to the tiny config).
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_dory2.py")).read()
a = src.index("# ---------------------------------------------------------------- stubs")
b = src.index("# The release's config defaults, shrunk.")
exec(compile(src[a:b], "ref_dory2.py (stubs)", "exec"))

QUESTION = "Explain in one sentence why the sky is usually blue."

from transformers import PreTrainedTokenizerFast  # noqa: E402

tok = PreTrainedTokenizerFast.from_pretrained(snap)
prompt = tok.apply_chat_template([{"role": "user", "content": QUESTION}], add_generation_prompt=True, tokenize=False)
ids = tok(prompt, add_special_tokens=False).input_ids
print(f"prompt {len(ids)} tokens: {prompt!a}")

cfg_json = json.load(open(os.path.join(snap, "config.json")))


def build():
    cfg = Cfg(**{"recurrent_kv_cache_mode": "per_loop", "per_tensor_quantization": None, **cfg_json})
    vc = Cfg(model_config=Cfg(hf_config=cfg, dtype=torch.float64), scheduler_config=Cfg(max_num_batched_tokens=256),
             parallel_config=Cfg(pipeline_parallel_size=1, tensor_parallel_size=1),
             cache_config=Cfg(mamba_cache_mode="none"), speculative_config=None, use_v2_model_runner=True)
    spec = importlib.util.spec_from_file_location("vllm.model_executor.models.dory2", model_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    module("vllm.transformers_utils.configs.dory2", Dory2Config=Cfg)
    spec.loader.exec_module(mod)
    return mod.Dory2ForCausalLM(vllm_config=vc, prefix="")


def weights():
    idx = os.path.join(snap, "model.safetensors.index.json")
    shards = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
    for s in shards:
        with safe_open(os.path.join(snap, s), "pt") as f:
            for k in f.keys():
                yield k, f.get_tensor(k).double()


t0 = time.time()
with torch.no_grad():
    model = build()
    loaded = model.load_weights(weights())
want = {k for k, _ in model.named_parameters()}
assert loaded == want, (sorted(want - loaded)[:10], sorted(loaded - want)[:10])
model.eval()
print(f"loaded in {time.time() - t0:.0f}s")


def reset():
    for s in STATEFUL:
        s.reset()


def run(toks, pos, K):
    CTX["pos"] = pos
    T = len(toks)
    x = torch.tensor(toks, dtype=torch.long)
    h = model(x, torch.arange(pos, pos + T), loop_counts=torch.full((T,), K, dtype=torch.int32), num_loops=K)
    return model.compute_logits(h)


def save(name, t):
    t.float().numpy().astype("<f4").tofile(os.path.join(out_dir, name))


N = len(ids)
res = {"question": QUESTION, "prompt": prompt, "ids": ids, "vocab": cfg_json["vocab_size"], "steps": steps}
with torch.no_grad():
    reset()
    t0 = time.time()
    p1 = run(ids, 0, 1)
    print(f"prefill at 1 loop: {time.time() - t0:.0f}s, top-1 of the last position {p1[-1].argmax().item()}")
    save("prefill_1.f32", p1)
    reset()
    t0 = time.time()
    p4 = run(ids, 0, 4)
    print(f"prefill at 4 loops: {time.time() - t0:.0f}s; 1 vs 4 loops: top-1 equal at "
          f"{(p1.argmax(-1) == p4.argmax(-1)).sum().item()} of {N} positions")
    save("prefill_4.f32", p4)
    last, gen, margins, rows = p4[-1], [], [], []
    t0 = time.time()
    for j in range(steps):
        top = last.topk(2)
        nxt = int(top.indices[0])
        gen.append(nxt)
        margins.append(float(top.values[0] - top.values[1]))
        if j == steps - 1:
            break
        last = run([nxt], N + j, 4)[0]
        rows.append(last)
    print(f"greedy {steps} tokens at 4 loops in {time.time() - t0:.0f}s: {gen}")
    save("steps_4.f32", torch.stack(rows))
res.update(greedy=gen, margins=margins, greedy_text=tok.decode(gen))
print(ascii(res["greedy_text"]), "smallest margin", min(margins))
json.dump(res, open(os.path.join(out_dir, "ref.json"), "w"), indent=1)
