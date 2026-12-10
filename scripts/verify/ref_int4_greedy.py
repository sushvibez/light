"""Runs scripts/verify/ref_int4.py (the 4-bit checkpoint dequantized with
plain PyTorch into an F32 transformers model) and writes its prompt and
greedy tokens as llm_greedy_check.py's ref.json for TestLLMRealGreedy.

usage: python -I scripts/verify/ref_int4_greedy.py <light src> <repo> {gptq|awq} <out dir>
"""
import ast, json, os, subprocess, sys

src, repo, fmt, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
r = subprocess.run([sys.executable, "-I", os.path.join(src, "scripts", "verify", "ref_int4.py"), repo, fmt],
                   capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
if r.returncode != 0:
    sys.exit(r.returncode)
ids = greedy = text = None
for line in r.stdout.splitlines():
    if line.startswith("prompt ids:"):
        ids = ast.literal_eval(line.split(":", 1)[1].strip())
    elif line.startswith("greedy ids:"):
        greedy = ast.literal_eval(line.split(":", 1)[1].strip())
    elif line.startswith("greedy:"):
        text = ast.literal_eval(line.split(":", 1)[1].strip())
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(repo)
ref = {"repo": repo, "prompt": "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is",
       "ids": ids, "greedy": greedy, "greedy_text": tok.decode(greedy, skip_special_tokens=True), "device": "cpu"}
json.dump(ref, open(os.path.join(out, "ref.json"), "w"), indent=1)
print(repo, "greedy:", repr(ref["greedy_text"]), flush=True)
