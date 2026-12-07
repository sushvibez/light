#!/usr/bin/env python3
"""HiDream-O1-Image tiny reference for diffusion/hidream_o1_test.go.

    python ref_hidream_o1.py <HiDream-O1-Image checkout> <out_dir>

Runs HiDream-O1-Image's own code (models/qwen3_vl_transformers.py and
models/pipeline.py, transformers 4.57.1, CPU) on a seeded tiny Qwen3-VL
(text: 3 layers, hidden 16, interleaved MRoPE [4, 2, 2]; vision: 2 blocks,
deepstack after both) with HiDream-O1-Image-Dev's processor. The pipeline
source is patched before import to run in F32 without autocast or flash
attention (its non-flash path builds the same prefix-causal mask) and to
keep the final pixels before rounding; resolution snapping is turned off so
the image is 96 x 64 (3 x 2 patches of 32). Weights are rounded to BF16 and
saved as BF16, so Light reads the exact values the reference ran with.

Cases (3 steps each):
  t2i      text to image, the full model's UniPC, shift 3, CFG 5
  t2i_dev  text to image, the Dev model's Flash sampler (timesteps 999, 600,
           200, noise 7.5 clipped at 2.5 std, no CFG)
  edit     one reference image, UniPC, shift 3, CFG 3
  edit_dev one reference image, flow-match Euler on 999, 600, 200, no CFG

<out_dir>/model holds the checkpoint, ref.png the reference image,
ref.json the token ids and MRoPE positions of each forward's sample,
ref.safetensors the starting noise, the Flash draws, the first conditional
x prediction (the 6 target patches) and the final pixels of each case;
ref.json also summarises the condition image's processor patches.
"""
import importlib.util, json, os, sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, src)
import models  # noqa: E402  (HiDream's package)
import models.flash_scheduler as fs  # noqa: E402
from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration  # noqa: E402
from transformers import AutoProcessor, Qwen3VLConfig  # noqa: E402

path = os.path.join(src, "models", "pipeline.py")
code = open(path, encoding="utf-8").read()
for a, b in [
    ("dtype = torch.bfloat16", "dtype = torch.float32"),
    ('"use_flash_attn": True', '"use_flash_attn": False'),
    ("with torch.autocast(device.type, dtype=dtype, cache_enabled=False):", "if True:"),
    ("img = (z + 1) / 2", "LAST['z'] = z.clone()\n    img = (z + 1) / 2"),
]:
    assert code.count(a) == 1, a
    code = code.replace(a, b)
spec = importlib.util.spec_from_loader("models.pipeline", loader=None)
pipe = importlib.util.module_from_spec(spec)
pipe.__package__ = "models"
pipe.LAST = {}
exec(compile(code, path, "exec"), pipe.__dict__)
sys.modules["models.pipeline"] = pipe
pipe.find_closest_resolution = lambda w, h: (w, h)

cfg = Qwen3VLConfig(
    text_config=dict(vocab_size=151936, hidden_size=16, intermediate_size=48, num_hidden_layers=3,
                     num_attention_heads=2, num_key_value_heads=1, head_dim=16, rms_norm_eps=1e-6,
                     max_position_embeddings=8192, rope_theta=5000000.0, tie_word_embeddings=True,
                     rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True}),
    vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=16,
                       patch_size=16, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=16,
                       deepstack_visual_indexes=[0, 1], hidden_act="gelu_pytorch_tanh"),
    image_token_id=151655, video_token_id=151656, vision_start_token_id=151652, vision_end_token_id=151653,
    tie_word_embeddings=True)
torch.manual_seed(0)
model = Qwen3VLForConditionalGeneration._from_config(cfg, attn_implementation="eager").eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name and p.dim() == 1:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif "x_embedder.proj1" in name:
            p.normal_(0, 0.01)
        else:
            p.normal_(0, 0.08)
        p.copy_(p.to(torch.bfloat16).float())
md = os.path.join(out, "model")
model.save_pretrained(md, safe_serialization=True)
for f in os.listdir(md):
    if f.endswith(".safetensors"):
        f = os.path.join(md, f)
        save_file({k: v.to(torch.bfloat16) for k, v in load_file(f).items()}, f, metadata={"format": "pt"})
proc = AutoProcessor.from_pretrained("HiDream-ai/HiDream-O1-Image-Dev")
tok = proc.tokenizer
for t in ("boi", "bor", "eor", "bot", "tms"):
    setattr(tok, t + "_token", "<|%s_token|>" % t)

yy, xx = np.mgrid[0:64, 0:96]
ref = np.stack([xx * 255 // 95, yy * 255 // 63, (xx + yy) * 255 // 158], -1).astype(np.uint8)
ref_path = os.path.join(out, "ref.png")
Image.fromarray(ref).save(ref_path)

calls, draws = [], []
_fwd = model.forward


def fwd(**kw):
    o = _fwd(**kw)
    calls.append({
        "input_ids": kw["input_ids"][0].tolist(),
        "position_ids": kw["position_ids"][:, 0].tolist(),
        "token_types": kw["token_types"][0].tolist(),
        "timestep": float(kw["timestep"][0]),
        "x_pred": o.x_pred.detach().clone(),
        "pixel_values": kw.get("pixel_values"),
        "image_grid_thw": kw["image_grid_thw"].tolist() if kw.get("image_grid_thw") is not None else None,
    })
    return o


model.forward = fwd
_randn = fs.hack_randn_tensor


def randn_rec(*a, **k):
    x = _randn(*a, **k)
    draws.append(x.clone())
    return x


fs.hack_randn_tensor = randn_rec

prompt = "a red fox in fresh snow, golden hour"
cases = {
    "t2i": dict(ref_image_paths=[], num_inference_steps=3, guidance_scale=5.0, shift=3.0,
                timesteps_list=None, scheduler_name="default", seed=7),
    "t2i_dev": dict(ref_image_paths=[], num_inference_steps=3, guidance_scale=0.0, shift=1.0,
                    timesteps_list=[999, 600, 200], scheduler_name="flash", seed=8,
                    noise_scale_start=7.5, noise_scale_end=7.5, noise_clip_std=2.5),
    "edit": dict(ref_image_paths=[ref_path], num_inference_steps=3, guidance_scale=3.0, shift=3.0,
                 timesteps_list=None, scheduler_name="default", seed=9),
    "edit_dev": dict(ref_image_paths=[ref_path], num_inference_steps=3, guidance_scale=0.0, shift=1.0,
                     timesteps_list=[999, 600, 200], scheduler_name="flow_match", seed=10),
}
meta, tens = {}, {}
for name, kw in cases.items():
    calls.clear()
    draws.clear()
    scale = kw.get("noise_scale_start", pipe.NOISE_SCALE)
    pipe.generate_image(model=model, processor=proc, prompt=prompt, height=64, width=96, **kw)
    noise = scale * torch.randn((1, 3, 64, 96), generator=torch.Generator("cpu").manual_seed(kw["seed"] + 1))
    nsamp = 2 if kw["guidance_scale"] > 1 else 1
    first = calls[:nsamp]
    meta[name] = {k: v for k, v in kw.items() if k != "ref_image_paths"}
    meta[name].update(refs=len(kw["ref_image_paths"]), noise_scale=scale, prompt=prompt, height=64, width=96,
                      timesteps=[c["timestep"] for c in calls[::nsamp]],
                      samples=[{k: c[k] for k in ("input_ids", "position_ids", "token_types", "image_grid_thw")}
                               for c in first])
    tens[name + ".noise"] = noise.float().contiguous()
    tens[name + ".z"] = pipe.LAST["z"].float().contiguous()
    txt = len(first[0]["input_ids"])
    tens[name + ".x_pred0"] = first[0]["x_pred"][0, txt:txt + 6].float().contiguous()
    pv = first[0]["pixel_values"]
    if pv is not None:  # the condition image's patches: a summary, not the rows
        meta[name]["pixel_values"] = dict(shape=list(pv.shape), sum=float(pv.double().sum()),
                                          sumsq=float((pv.double() ** 2).sum()), head=pv[0, :32].tolist())
    for i, d in enumerate(draws):
        tens["%s.draw%d" % (name, i)] = d.float().contiguous()
    print(name, "z", tuple(pipe.LAST["z"].shape), "calls", len(calls), "draws", len(draws))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"))
save_file(tens, os.path.join(out, "ref.safetensors"))
print("ok")
