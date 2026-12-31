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

Environment: TRUST_REMOTE_CODE=1 for repos that ship their model as remote
code (Jais 3's K2HorizonForCausalLM; treat it as untrusted, run with -I);
DEVICE=cpu keeps the reference off the GPU (a 7B model in F32 needs 28 GB);
NO_CACHE=1 decodes greedily by running the whole sequence each step instead
of generate() (remote code whose KV cache no longer works with current
transformers: Jais 3's under transformers 5.24 repeats one token);
DTYPE=bfloat16 for a model whose float32 weights do not fit (compare with
Light's LIGHT_LLM_DTYPE=bf16 or w16).

Chat: CHAT=1 makes the prompt one user turn (MESSAGES='<json list of
{"role", "content"}>' gives the whole conversation instead), rendered with
tokenizer.apply_chat_template(add_generation_prompt=True) and tokenized
without special tokens, as apply_chat_template(tokenize=True) does; ref.json
then also holds the messages and the rendered text, and the Go test builds
the prompt through the engine's chat template (Model.PromptIDs / Generate).
"""
import json, os, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo, out = sys.argv[1], sys.argv[2]
prompt = sys.argv[3] if len(sys.argv) > 3 else "The history of the printing press begins"
N = 32
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
remote = os.environ.get("TRUST_REMOTE_CODE") == "1"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=remote)
kw = dict(dtype=getattr(torch, os.environ.get("DTYPE", "float32")), attn_implementation="eager", trust_remote_code=remote)
try:
    model = AutoModelForCausalLM.from_pretrained(repo, **kw)
except ValueError as e:  # a multimodal checkpoint (Apertus 1.5): its text path through the image-text class
    if "Unrecognized configuration class" not in str(e):
        raise
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(repo, **kw)
model = model.to(dev).eval()
messages, chat_text = None, None
if os.environ.get("MESSAGES"):
    messages = json.loads(os.environ["MESSAGES"])
elif os.environ.get("CHAT") == "1":
    messages = [{"role": "user", "content": prompt}]
if messages is not None:
    chat_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tok(chat_text, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
else:
    ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
with torch.no_grad():
    last = model(ids).logits[0, -1].float()
    if os.environ.get("NO_CACHE") == "1":
        gen = ids
        for _ in range(N):
            nxt = model(gen, use_cache=False).logits[0, -1].argmax().view(1, 1)
            gen = torch.cat([gen, nxt], 1)
            if tok.eos_token_id is not None and int(nxt) == tok.eos_token_id:
                break
    else:
        # Plain greedy: the checkpoint's generation_config may add a
        # repetition penalty (Qwen2.5-Instruct: 1.05) that generate() applies
        # even without sampling.
        gen = model.generate(ids, max_new_tokens=N, do_sample=False, num_beams=1, repetition_penalty=1.0,
                             no_repeat_ngram_size=0, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
new = gen[0, ids.shape[1]:].tolist()
text = tok.decode(new, skip_special_tokens=True)
ref = {"repo": repo, "prompt": prompt, "ids": ids[0].tolist(), "top5_ids": torch.topk(last, 5).indices.tolist(),
       "greedy": new, "greedy_text": text, "device": dev,
       "transformers": __import__("transformers").__version__}
if messages is not None:
    ref["messages"], ref["chat_text"] = messages, chat_text
json.dump(ref, open(os.path.join(out, "ref.json"), "w"), indent=1)
print(repo, len(ref["ids"]), "prompt ids; top5", ref["top5_ids"], "greedy:", repr(text), flush=True)
