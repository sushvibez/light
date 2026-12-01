#!/usr/bin/env python3
"""Real-weight slices of the Wan2.2 A14B experts for
models/wan_a14b_real_test.go (CPU; fits a 12 GB VM).

    python scripts/colab/wan22_a14b_slice.py <out_dir>

For each expert (transformer, transformer_2) of Wan-AI/Wan2.2-T2V-A14B-
Diffusers and Wan-AI/Wan2.2-I2V-A14B-Diffusers: downloads only the shards
holding the embeddings, the output head and blocks 0-1 (two of twelve,
~9 GB), writes <out_dir>/<t2v|i2v>_<expert> (config num_layers 2, BF16 as
stored) and deletes the download; casts it with make_wan_fp8_real.py
(<name>_fp8). Then diffusers' F32 forward on the CPU (torch, no TF32) on
seeded latents (1, C, 2, 60, 104) (832 x 480 x 5 frames: 3120 tokens) at
t = 900 (high-noise expert) / 500 (low-noise), text states (1, 512, 4096)
with 24 tokens and zero padding: <name>_out, and on the FP8 folder's
dequantized weights: <name>_fp8_out. All in <out_dir>/slice.ref.safetensors.
"""
import glob, json, os, re, shutil, sys, time

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from diffusers import WanTransformer3DModel

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verify"))
from make_wan_fp8_real import convert  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(os.cpu_count())
KEEP = re.compile(r"^blocks\.[01]\.")
refs = {}
g = torch.Generator().manual_seed(3)
text = torch.randn(1, 512, 4096, generator=g) * 0.15
text[:, 24:] = 0
refs["text"] = text


def slice_expert(repo, sub, dst):
    idx = json.load(open(hf_hub_download(repo, f"{sub}/diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    need = sorted({v for k, v in idx.items() if not k.startswith("blocks.") or KEEP.match(k)})
    cfg = json.load(open(hf_hub_download(repo, f"{sub}/config.json")))
    cfg["num_layers"] = 2
    os.makedirs(dst, exist_ok=True)
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    sd = {}
    for n in need:
        t0 = time.time()
        p = hf_hub_download(repo, f"{sub}/{n}")
        with safe_open(p, "pt") as f:
            for k in f.keys():
                if not k.startswith("blocks.") or KEEP.match(k):
                    sd[k] = f.get_tensor(k).clone()
        for q in {p, os.path.realpath(p)}:
            if os.path.exists(q):
                os.remove(q)
        print(f"  {n} {time.time() - t0:.0f}s", flush=True)
    save_file(sd, os.path.join(dst, "diffusion_pytorch_model.safetensors"))
    return cfg


def dequantized(folder):
    sd = {}
    for f in glob.glob(os.path.join(folder, "*.safetensors")):
        sd.update(load_file(f))
    out_sd = {}
    for k, v in sd.items():
        if k.endswith(".weight_scale"):
            continue
        if v.dtype == torch.float8_e4m3fn:
            v = v.float() * sd[k[: -len(".weight")] + ".weight_scale"].float()
        out_sd[k] = v.float()
    m = WanTransformer3DModel.from_config(json.load(open(os.path.join(folder, "config.json")))).eval()
    m.load_state_dict(out_sd)
    return m


for tag, repo in (("t2v", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"), ("i2v", "Wan-AI/Wan2.2-I2V-A14B-Diffusers")):
    for sub, t in (("transformer", 900.0), ("transformer_2", 500.0)):
        name = f"{tag}_{sub}"
        dst = os.path.join(out, name)
        print(name, flush=True)
        cfg = slice_expert(repo, sub, dst)
        convert(dst, "", dst + "_fp8")
        x = torch.randn(1, cfg["in_channels"], 2, 60, 104, generator=g)
        ts = torch.tensor([t])
        refs[name + "_latents"], refs[name + "_t"] = x, ts
        with torch.no_grad():
            m = WanTransformer3DModel.from_pretrained(dst, torch_dtype=torch.float32).eval()
            t0 = time.time()
            refs[name + "_out"] = m(hidden_states=x, timestep=ts, encoder_hidden_states=text, return_dict=False)[0]
            print(f"  forward {time.time() - t0:.0f}s, |out| max {refs[name + '_out'].abs().max():.3f}", flush=True)
            del m
            m = dequantized(dst + "_fp8")
            refs[name + "_fp8_out"] = m(hidden_states=x, timestep=ts, encoder_hidden_states=text, return_dict=False)[0]
            d = (refs[name + "_fp8_out"] - refs[name + "_out"]).abs()
            print(f"  fp8 vs bf16 weights: mean {d.mean():.3g} max {d.max():.3g} (out mean |.| {refs[name + '_out'].abs().mean():.3g})",
                  flush=True)
            del m
        save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out, "slice.ref.safetensors"))
shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)
print("done", flush=True)
