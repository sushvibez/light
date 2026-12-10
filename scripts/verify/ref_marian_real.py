"""Real-weight check of Marian (opus-mt): transformers MarianMTModel (F32,
CPU) greedy and default beam translations vs `light translate -json`.

usage: python -I scripts/verify/ref_marian_real.py <repo> <light binary> <out dir> <device ...>
"""
import json, os, subprocess, sys

import torch
from transformers import MarianMTModel, MarianTokenizer

repo, light, out = sys.argv[1:4]
devs = sys.argv[4:] or ["cpu"]
os.makedirs(out, exist_ok=True)
torch.set_grad_enabled(False)
SENTS = ["How are you?", "The weather is very nice today.", "I would like to book a table for two people tonight.",
         "Machine translation has improved a lot in the last ten years.", "Please send me the report by Friday."]
tok = MarianTokenizer.from_pretrained(repo)
model = MarianMTModel.from_pretrained(repo, dtype=torch.float32).eval()
ref = {"greedy": [], "beam": []}
for s in SENTS:
    x = tok(s, return_tensors="pt")
    g = model.generate(**x, num_beams=1, do_sample=False)
    b = model.generate(**x)
    ref["greedy"].append(tok.decode(g[0], skip_special_tokens=True))
    ref["beam"].append(tok.decode(b[0], skip_special_tokens=True))
json.dump(ref, open(os.path.join(out, "ref.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("num_beams in generation config:", model.generation_config.num_beams, flush=True)
for d in devs:
    for mode, extra in (("greedy", ["-beams", "1"]), ("beam", [])):
        r = subprocess.run([light, "translate", "-model", repo, "-json", "-device", d] + extra + SENTS,
                           capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            print(f"CHECK marian-{mode} {d} FAIL light exit {r.returncode}: {r.stderr[-400:]}", flush=True)
            continue
        got = [json.loads(l)["translation"] for l in r.stdout.splitlines() if l.strip()]
        same = sum(a.strip() == b.strip() for a, b in zip(got, ref[mode]))
        for a, b in zip(got, ref[mode]):
            if a.strip() != b.strip():
                print(f"  differs: light {a!r}\n           ref   {b!r}", flush=True)
        print(f"CHECK marian-{mode} {d} {same}/{len(SENTS)} equal {'PASS' if same == len(SENTS) else 'FAIL'}", flush=True)
print("marian done", flush=True)
