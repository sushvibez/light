"""Transformers as the reference (run.py starts it in a process of its own, so
its GPU memory is free again afterwards).

    hf_ref.py trust job.json result.json
    hf_ref.py speed job.json result.jsonl

trust: for every prompt, transformers' own greedy answer at the run's dtype
(SDPA attention), and then an F32 forward over each answer, Light's and its
own, for the *regret* of every token: how far below the best logit it was.
BF16 rounding flips near-ties, so greedy texts may part; what must not happen
is that Light picks tokens the F32 model clearly ranks lower.

speed: prefill, first token and decode speed on the prompts Light runs.
"""
import gc, json, os, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import common

DTYPES = {"bf16": torch.bfloat16, "f32": torch.float32}

_sdpa = torch.nn.functional.scaled_dot_product_attention


def sdpa_f32(q, k, v, *args, enable_gqa=False, **kw):
    """SDPA for the F32 check. PyTorch's memory-efficient kernel takes no
    grouped queries and flash takes no F32, so F32 with enable_gqa falls back
    to the kernel that holds every score (34 GB for Llama at 17K tokens). With
    the key / value heads repeated the memory-efficient one applies."""
    if enable_gqa and q.dtype == torch.float32 and k.shape[-3] != q.shape[-3]:
        n = q.shape[-3] // k.shape[-3]
        k, v, enable_gqa = k.repeat_interleave(n, -3), v.repeat_interleave(n, -3), False
    return _sdpa(q, k, v, *args, enable_gqa=enable_gqa, **kw)


torch.nn.functional.scaled_dot_product_attention = sdpa_f32  # BF16 goes through unchanged


def load(job, dtype):
    m = AutoModelForCausalLM.from_pretrained(job["dir"], dtype=dtype, attn_implementation="sdpa")
    return m.to(job["device"]).eval()


def eos_ids(job, model):
    out = set()
    for c in (model.config, getattr(model.config, "text_config", None), model.generation_config):
        e = getattr(c, "eos_token_id", None)
        out |= set(e if isinstance(e, (list, tuple)) else [] if e is None else [e])
    e = AutoTokenizer.from_pretrained(job["dir"]).eos_token_id
    return sorted(out | ({e} if e is not None else set()))


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def release(dev):
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()


@torch.inference_mode()
def greedy(model, ids, n, dev, eos=()):
    """(tokens without the end token, finish, prefill ms, first-token ms, total ms)."""
    sync(dev)
    t0 = time.perf_counter()
    out = model(input_ids=torch.tensor([ids], device=dev), use_cache=True, logits_to_keep=1)
    sync(dev)
    t1 = time.perf_counter()
    toks, finish, first = [], "length", None
    while True:
        tok = int(out.logits[0, -1].argmax())
        first = first or time.perf_counter()
        if tok in eos:
            finish = "stop"
            break
        toks.append(tok)
        if len(toks) == n:
            break
        out = model(input_ids=torch.tensor([[tok]], device=dev), past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    end = time.perf_counter()
    return toks, finish, (t1 - t0) * 1e3, (first - t0) * 1e3, (end - t0) * 1e3


@torch.inference_mode()
def regrets(model, prompt, answer, finish, eos, dev):
    """Gap to the best logit of every answer token, and of stopping where it stopped."""
    x = torch.tensor([prompt + answer], device=dev)
    lg = model(input_ids=x, use_cache=False, logits_to_keep=len(answer) + 1).logits[0].float()
    best = lg.max(-1).values
    out = [float(best[i] - lg[i, t]) for i, t in enumerate(answer)]
    if finish == "stop":
        out.append(float(best[-1] - lg[-1, eos].max()))
    return out


def trust(job, path):
    dev = job["device"]
    res = {"prompts": [{"n_prompt": len(p["ids"])} for p in job["prompts"]]}
    model = load(job, DTYPES[job["dtype"]])
    eos = eos_ids(job, model)

    def guarded(r, key, fn):
        try:
            r[key] = fn()
        except torch.OutOfMemoryError as e:
            r["error"] = "transformers: " + str(e).split(". ")[0]
            release(dev)
    for p, r in zip(job["prompts"], res["prompts"]):
        def own():
            toks, finish, *_ = greedy(model, p["ids"], p["max_tokens"], dev, set(eos))
            return {"ids": toks, "finish": finish}
        guarded(r, "hf", own)
        print(f"transformers greedy: {len(p['ids'])} tokens done", flush=True)
    del model
    release(dev)
    model = load(job, torch.float32)
    for p, r in zip(job["prompts"], res["prompts"]):
        r["regret"] = {}
        answers = dict(p["answers"], **({"hf": r["hf"]} if "hf" in r else {}))
        for who, a in answers.items():
            guarded(r["regret"], who, lambda: regrets(model, p["ids"], a["ids"], a["finish"], eos, dev))
        if "error" in r["regret"]:
            r["error"] = r["regret"].pop("error")
        print(f"transformers F32 check: {len(p['ids'])} tokens done", flush=True)
    common.write_json(path, res)


def speed(job, path):
    """One line per length; the job lists those still to do, shortest first."""
    dev = job["device"]
    mem = common.MemSampler(dev == "cuda")
    mem.pid = os.getpid()
    model = load(job, DTYPES[job["dtype"]])
    release(dev)
    for cell in job["cells"]:
        mem.reset()
        rec = {"id": cell["id"], "mode": "transformers", "length": cell["length"], "setup": job["setup"], "n_prompt": len(cell["ids"]), "load_mb": mem.now, "reps": []}
        try:
            for rep in range(cell["reps"] + 1):  # the first run warms up
                toks, _, pre, first, total = greedy(model, cell["ids"], cell["tokens"], dev)
                if rep:
                    rec["reps"].append({"prefill_ms": pre, "first_token_ms": first, "total_ms": total, "n": len(toks)})
                gc.collect()
            time.sleep(0.3)
            rec["peak_mb"] = mem.peak
        except torch.OutOfMemoryError as e:
            rec["error"], rec["kind"] = str(e).split(". ")[0], "memory"
        common.append_jsonl(path, rec)
        print(f"transformers speed: {cell['id']} {'done' if 'error' not in rec else 'does not fit'}", flush=True)
        release(dev)
        if "error" in rec:
            break
    mem.stop()


if __name__ == "__main__":
    job = common.read_json(sys.argv[2])
    {"trust": trust, "speed": speed}[sys.argv[1]](job, sys.argv[3])
