#!/usr/bin/env python3
"""Greedy continuation reference for any causal LM (transformers, F32,
eager attention, CPU unless a GPU is there, TF32 off), for
engine/llm_real_test.go.

    python scripts/colab/llm_greedy_check.py <repo> <out_dir> [prompt]

Writes <out_dir>/ref.json: the repo, the prompt, its token ids (the
tokenizer's defaults, so BOS where the model adds one), the top-5 ids of the
last prompt position, and 32 greedy tokens with their decoded text. Then:

    LIGHT_LLM_REF=<out_dir> go test ./engine -run TestLLMRealGreedy -v

(LIGHT_LLM_DEVICE=cuda runs Light on the GPU; LIGHT_LLM_DTYPE=w16 keeps the
weights in 16 bits under F32 compute.)
"""
import json, os, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo, out = sys.argv[1], sys.argv[2]
prompt = sys.argv[3] if len(sys.argv) > 3 else "The history of the printing press begins"
N = 32
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
with torch.no_grad():
    last = model(ids).logits[0, -1].float()
    gen = model.generate(ids, max_new_tokens=N, do_sample=False, num_beams=1,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
new = gen[0, ids.shape[1]:].tolist()
text = tok.decode(new, skip_special_tokens=True)
ref = {"repo": repo, "prompt": prompt, "ids": ids[0].tolist(), "top5_ids": torch.topk(last, 5).indices.tolist(),
       "greedy": new, "greedy_text": text, "device": dev,
       "transformers": __import__("transformers").__version__}
json.dump(ref, open(os.path.join(out, "ref.json"), "w"), indent=1)
print(repo, len(ref["ids"]), "prompt ids; top5", ref["top5_ids"], "greedy:", repr(text), flush=True)
