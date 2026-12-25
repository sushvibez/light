#!/usr/bin/env python3
"""transformers' own BF16 error for a causal LM, the yardstick for
models/llama_bf16_scores_real_test.go.

    python -I scripts/verify/ref_bf16_scores.py <model dir> <out.json> <text file> [text file ...]

Tokenizes the concatenated text files (the tokenizer's default special
tokens), keeps the first 200 and 900 ids (both under Light's flash prefill
threshold, so Light's unfused attention runs), and runs one prefill of each
in F32 and in BF16 with attn_implementation "sdpa" and "eager" on CUDA.
Writes, per length: the ids, the relative RMS of the BF16 logits (every
position) against the F32 ones, the share of positions whose argmax equals
F32's, and the F32 logits of the last position (Light's F32 forward is
checked against them).
"""
import gc, json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LENGTHS = (200, 900)


def rel_rms(got, want):
    return (torch.linalg.vector_norm(got - want) / torch.linalg.vector_norm(want)).item()


def logits(model, ids):
    with torch.no_grad():
        x = torch.tensor([ids], device="cuda")
        return model(input_ids=x).logits[0].float().cpu()


def load(path, dt, attn):
    return AutoModelForCausalLM.from_pretrained(path, dtype=dt, attn_implementation=attn, device_map="cuda").eval()


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    path, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    text = "\n\n".join(open(f, encoding="utf-8").read() for f in files)
    tok = AutoTokenizer.from_pretrained(path)
    ids = tok(text)["input_ids"]
    if len(ids) < max(LENGTHS):
        sys.exit(f"text has {len(ids)} tokens, need {max(LENGTHS)}")
    prompts = {n: ids[:n] for n in LENGTHS}

    m = load(path, torch.float32, "sdpa")
    ref = {n: logits(m, p) for n, p in prompts.items()}
    del m
    free()
    res = {str(n): {"ids": prompts[n], "f32_last": ref[n][-1].tolist()} for n in LENGTHS}
    for attn in ("sdpa", "eager"):
        m = load(path, torch.bfloat16, attn)
        for n, p in prompts.items():
            got = logits(m, p)
            r = res[str(n)]
            r["bf16_" + attn] = rel_rms(got, ref[n])
            r["top1_" + attn] = (got.argmax(-1) == ref[n].argmax(-1)).float().mean().item()
            print(f"{path} T={n} {attn}: BF16 vs F32 relative RMS {r['bf16_' + attn]:.4g}, top-1 {r['top1_' + attn]:.4f}", flush=True)
        del m
        free()
    with open(out, "w") as f:
        json.dump({"transformers": __import__("transformers").__version__, "torch": torch.__version__, "lengths": res}, f)


if __name__ == "__main__":
    main()
