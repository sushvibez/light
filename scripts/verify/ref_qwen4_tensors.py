#!/usr/bin/env python3
"""The tensor names, dtypes and shapes of the published Qwen4 checkpoints, for
TestQwen4CheckpointTensors in models/qwen4_test.go.

    python -I scripts/verify/ref_qwen4_tensors.py models/testdata/qwen4

reads config.json and, by range requests, the safetensors headers (no weights)
of each repo and writes <root>/<repo>/config.json and tensors.txt.gz, one
"name dtype shape" line per tensor.
"""
import gzip, json, os, struct, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

REPOS = ["Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen3.8-Flash-Next"]


def get(repo, name, start=None, n=0):
    r = Request(f"https://huggingface.co/{repo}/resolve/main/{name}", headers={"Range": f"bytes={start}-{start + n - 1}"} if n else {})
    with urlopen(r, timeout=60) as f:
        return f.read()


def header(repo, name):
    h = json.loads(get(repo, name, 8, struct.unpack("<Q", get(repo, name, 0, 8))[0]))
    return [f"{k} {t['dtype']} {'x'.join(map(str, t['shape']))}\n" for k, t in h.items() if k != "__metadata__"]


for repo in REPOS:
    files = sorted(set(json.loads(get(repo, "model.safetensors.index.json"))["weight_map"].values()))
    with ThreadPoolExecutor(4) as ex:
        lines = sorted(sum(ex.map(lambda f: header(repo, f), files), []))
    out = os.path.join(sys.argv[1], repo.split("/")[1])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tensors.txt.gz"), "wb") as f:
        f.write(gzip.compress("".join(lines).encode(), 9, mtime=0))
    c = json.loads(get(repo, "config.json"))
    c.get("quantization_config", {}).pop("modules_to_not_convert", None)  # long, and not read
    with open(os.path.join(out, "config.json"), "w", newline="\n") as f:
        json.dump(c, f, indent=1)
    print(repo, len(lines), "tensors")
