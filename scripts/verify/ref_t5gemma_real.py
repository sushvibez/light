#!/usr/bin/env python3
"""T5Gemma 9B encoder, layer by layer, at BF16 and at F32: the reference for
models/t5gemma_real_test.go (TestT5GemmaRealLayers).

Vidu S3's caption states come from its T5GemmaTextEncoder (BF16, sdpa under
transformers 4.x, so no attention softcap). This runs that same class from
a Vidu checkout twice on one caption, once with dtype "bf16" and once with
"fp32" (TF32 off), and saves every layer's output: whether Light's
distance from Vidu's BF16 states is rounding or code shows as Light F32 vs
this F32.

    python -I scripts/verify/ref_t5gemma_real.py <Vidu-S3 checkout> <T5Gemma folder> <caption.txt> <out.safetensors>

<T5Gemma folder> is a local folder (ref_vidu_s3_real.py's _t5gemma_encoder
works). Writes ids (1, L) and, for tag in bf16 / f32: <tag>_h0 (the scaled
embeddings), <tag>_h<i> (layer i's output, i = 1 .. 42), <tag>_last (after
the final norm), all F32; prints each layer's BF16 vs F32 distance.
"""
import gc
import importlib.util
import os
import sys

import torch
from safetensors.torch import save_file

code, enc_dir, caption, out = sys.argv[1:5]
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
spec = importlib.util.spec_from_file_location("vidu_t5gemma", os.path.join(code, "engine", "text_encoder", "t5gemma.py"))
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)  # only this file: engine/__init__ pulls in the whole pipeline
prompt = open(caption, encoding="utf-8").read()


def rel(a, b):
    return ((a - b).pow(2).mean() / b.pow(2).mean()).sqrt().item()


tensors = {}
for dt, tag in (("bf16", "bf16"), ("fp32", "f32")):
    te = vt.T5GemmaTextEncoder(enc_dir, device="cuda", dtype=dt, pipeline_parallel=False)
    enc = te.encoder
    states = []
    hooks = [enc.layers[0].register_forward_pre_hook(lambda _m, a: states.append(a[0].float().cpu()))]
    for layer in enc.layers:
        hooks.append(layer.register_forward_hook(
            lambda _m, _a, o: states.append((o[0] if isinstance(o, tuple) else o).float().cpu())))
    ids = te.tokenizer(prompt, truncation=True, max_length=te.max_length)["input_ids"]
    hidden = te.encode(prompt)
    for h in hooks:
        h.remove()
    print(f"{tag}: {len(ids)} tokens, {len(states) - 1} layers, last {tuple(hidden.shape)} {hidden.dtype}")
    tensors["ids"] = torch.tensor([ids], dtype=torch.int64)
    for i, s in enumerate(states):
        tensors[f"{tag}_h{i}"] = s.contiguous()
    tensors[f"{tag}_last"] = hidden.float().cpu().contiguous()
    te.release()
    del te, enc, hidden, states
    gc.collect()
    torch.cuda.empty_cache()

n = sum(1 for k in tensors if k.startswith("f32_h"))
for i in range(n):
    print(f"layer {i:2d}: bf16 vs f32 relative RMS {rel(tensors[f'bf16_h{i}'], tensors[f'f32_h{i}']):.4g}")
print(f"last    : bf16 vs f32 relative RMS {rel(tensors['bf16_last'], tensors['f32_last']):.4g}")
save_file(tensors, out)
print("wrote", out)
