#!/usr/bin/env python3
"""make_wan_bf16.py <pipe_dir> [--drop]: replaces <pipe>/transformer{,_2} with copies
whose blocks' 2-D weights are BF16 (what Light's 16-bit storage loads anyway, so
the numbers do not change; other tensors as stored); the F32 originals move to
<pipe>/../f32_<pipe>_<name> (deleted with --drop). The Wan2.2 A14B repos store
each expert at F32 (54 GB): streamed from a host with less RAM than that, every
step re-reads the blocks from disk (Colab L4, 52 GB: GPU 4 % busy, 22.6 s a
step at 832x480x21); from the 28.6 GB BF16 folder the page cache holds them
(16.0 s). FP8 folders (make_wan_fp8_real.py, 14 GB an expert) suit smaller hosts."""
import json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

pipe = sys.argv[1]
for name in ("transformer", "transformer_2"):
    src = os.path.join(pipe, name)
    if not os.path.isdir(src):
        continue
    orig = os.path.join(os.path.dirname(pipe.rstrip("/")), "f32_" + os.path.basename(pipe.rstrip("/")) + "_" + name)
    if os.path.exists(orig):
        print("already cast:", src)
        continue
    tmp = src + ".bf16"
    os.makedirs(tmp, exist_ok=True)
    for f in sorted(os.listdir(src)):
        p = os.path.join(src, f)
        if not f.endswith(".safetensors"):
            shutil.copy(p, tmp)
            continue
        sd = {}
        with safe_open(p, "pt") as h:
            for k in h.keys():
                t = h.get_tensor(k)
                if k.startswith("blocks.") and t.dim() == 2 and t.dtype == torch.float32:
                    t = t.to(torch.bfloat16)
                sd[k] = t
        save_file(sd, os.path.join(tmp, f), metadata={"format": "pt"})
        print(" ", name, f, flush=True)
        del sd
    os.rename(src, orig)
    os.rename(tmp, src)
    if "--drop" in sys.argv:
        shutil.rmtree(orig)
    print("cast", src, flush=True)
