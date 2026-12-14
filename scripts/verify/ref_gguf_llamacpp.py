#!/usr/bin/env python3
"""Greedy continuation reference for a GGUF file from llama.cpp's own
llama-server, for engine/llm_real_test.go (TestLLMRealGreedy).

    python -I scripts/verify/ref_gguf_llamacpp.py <llama-server> <model.gguf> <out_dir> [prompt]

Writes <out_dir>/ref.json: the prompt's token ids (llama.cpp's tokenizer,
with the BOS the file asks for), the top-5 ids and log-probabilities of the
first generated position, 32 greedy tokens, their text, and the smallest
margin between the best two tokens over those steps (a near tie there can
part two correct runs). Then:

    LIGHT_LLM_REF=<out_dir> LIGHT_LLM_GGUF=<model.gguf> LIGHT_LLM_DEVICE=cuda \\
      go test ./engine -run TestLLMRealGreedy -v

A CPU build of llama.cpp is enough (its release archives hold one). The
context is 2048 tokens, so a LongRoPE model (Phi-4-mini) uses its short
factors, as Light does for a short prompt.
"""
import json, os, subprocess, sys, time, urllib.request

server, gguf, out = sys.argv[1:4]
prompt = sys.argv[4] if len(sys.argv) > 4 else "The history of the printing press begins"
PORT, N = int(os.environ.get("PORT", "18431")), 32
os.makedirs(out, exist_ok=True)


def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


log = open(os.path.join(out, "llama-server.log"), "w")
p = subprocess.Popen([server, "-m", gguf, "-c", "2048", "-np", "1", "--host", "127.0.0.1", "--port", str(PORT)],
                     stdout=log, stderr=subprocess.STDOUT)
try:
    for _ in range(300):
        if p.poll() is not None:
            sys.exit(f"llama-server ended with {p.returncode}: see {log.name}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except OSError:
            time.sleep(1)
    else:
        sys.exit("llama-server did not answer in 5 minutes")
    ids = post("/tokenize", {"content": prompt, "add_special": True})["tokens"]
    r = post("/completion", {"prompt": ids, "n_predict": N, "temperature": 0, "n_probs": 5, "cache_prompt": False,
                             "return_tokens": True})
    steps = r["completion_probabilities"]
    top = [[(c["id"], round(c["logprob"], 4)) for c in s["top_logprobs"]] for s in steps]
    margin = min((t[0][1] - t[1][1], i) for i, t in enumerate(top) if len(t) > 1)
    ref = {"repo": os.path.basename(gguf), "prompt": prompt, "ids": ids, "top5_ids": [c[0] for c in top[0]],
           "top5_logprobs": [c[1] for c in top[0]], "greedy": r["tokens"], "greedy_text": r["content"],
           "smallest_margin": round(margin[0], 4), "smallest_margin_step": margin[1], "device": "llama.cpp",
           "tokens_per_second": round(r["timings"]["predicted_per_second"], 1)}
    json.dump(ref, open(os.path.join(out, "ref.json"), "w"), indent=1)
    print(ref["repo"], len(ids), "prompt ids; top5", ref["top5_ids"], ref["top5_logprobs"], "smallest margin", ref["smallest_margin"],
          "at step", margin[1], "greedy:", repr(r["content"]), flush=True)
finally:
    p.terminate()
    p.wait()
