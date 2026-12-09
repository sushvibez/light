#!/usr/bin/env python3
"""Headers of lightx2v's scaled-FP8 Qwen-Image-Edit transformers, for
models/qwenimage_fp8_test.go's name-mapping test.

    python scripts/verify/qwenimage_fp8_headers.py models/testdata/qwenimage-fp8-headers.json

Reads only each file's safetensors header (two HTTP range requests: the
8-byte length, then the JSON) and writes, per file, the tensors outside
the blocks and block 0's, as name -> [dtype, shape], with the block count
(every block has block 0's tensors); the test expands them back.
"""
import json, re, struct, sys, urllib.request

FILES = [
    ("lightx2v/Qwen-Image-Edit-2511-Lightning", "qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors"),
    ("lightx2v/Qwen-Image-Edit-2511-Lightning", "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_4steps_v1.0.safetensors"),
    ("lightx2v/Qwen-Image-Lightning", "Qwen-Image-Edit-2509/qwen_image_edit_2509_fp8_e4m3fn_scaled.safetensors"),
]


def rng(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "light-header-probe"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


out = []
for repo, f in FILES:
    url = f"https://huggingface.co/{repo}/resolve/main/{f}"
    n = struct.unpack("<Q", rng(url, 0, 7))[0]
    h = json.loads(rng(url, 8, 8 + n - 1))
    h.pop("__metadata__", None)
    blocks = 1 + max(int(m.group(1)) for k in h if (m := re.match(r"transformer_blocks\.(\d+)\.", k)))
    keep = {k: [v["dtype"], v["shape"]] for k, v in sorted(h.items())
            if not k.startswith("transformer_blocks.") or k.startswith("transformer_blocks.0.")}
    for k, v in h.items():  # every block is block 0's layout
        if m := re.match(r"transformer_blocks\.\d+\.(.*)", k):
            assert keep["transformer_blocks.0." + m.group(1)] == [v["dtype"], v["shape"]], k
    per = len(keep) - sum(not k.startswith("transformer_blocks.") for k in keep)
    assert len(h) == len(keep) + (blocks - 1) * per, f
    out.append({"repo": repo, "file": f, "blocks": blocks, "count": len(h), "tensors": keep})
    print(f, len(h), "tensors,", blocks, "blocks")
json.dump(out, open(sys.argv[1], "w"), indent=0)
