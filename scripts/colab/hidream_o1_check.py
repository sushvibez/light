#!/usr/bin/env python3
"""HiDream-O1-Image real-weight reference (GPU, F32) for
diffusion/hidream_o1_real_test.go.

    python hidream_o1_check.py <HiDream-O1-Image checkout> <model dir> <out_dir> [ref image]

Runs the repo's own pipeline (models/pipeline.py, patched as in
scripts/verify/ref_hidream_o1.py: F32, no autocast, no flash attention, no
resolution snapping, the final pixels kept) on the real checkpoint at
1024 x 1024 for 3 steps on the Dev schedule's 999 / 600 / 200: text to
image with the Flash sampler (noise 7.5 clipped at 2.5 std) and, given a
reference image, editing with flow-match Euler. HIDREAM_FULL=1 runs the
full model's recipe instead (its default UniPC, 3 steps, shift 3, CFG 5;
editing CFG 3), as scripts/verify/ref_hidream_o1.py's t2i / edit cases.
<out_dir>/ref.json holds
the settings and the conditional sample's ids and positions,
ref.safetensors each case's starting noise, Flash draws, first
conditional x prediction (target patches) and final pixels.
"""
import importlib.util, json, os, sys

import torch
from safetensors.torch import save_file

src, model_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
ref_img = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(out, exist_ok=True)
sys.path.insert(0, src)
import models  # noqa: E402
import models.flash_scheduler as fs  # noqa: E402
from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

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

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32,
                                                        attn_implementation="eager").to("cuda").eval()
proc = AutoProcessor.from_pretrained(model_dir)
tok = proc.tokenizer
for t in ("boi", "bor", "eor", "bot", "tms"):
    setattr(tok, t + "_token", "<|%s_token|>" % t)

calls, draws = [], []
_fwd = model.forward


def fwd(**kw):
    o = _fwd(**kw)
    calls.append({"input_ids": kw["input_ids"][0].tolist(), "position_ids": kw["position_ids"][:, 0].tolist(),
                  "x_pred": o.x_pred.detach()[0].float().cpu()})
    return o


model.forward = fwd
_randn = fs.hack_randn_tensor


def randn_rec(*a, **k):
    x = _randn(*a, **k)
    draws.append(x.float().cpu().clone())
    return x


fs.hack_randn_tensor = randn_rec

S = 1024
T2I = ("a red fox standing in fresh snow at golden hour, soft rim light, shallow depth of field, "
       "a wooden sign reading WINTER FOX behind it")
EDIT = "change the background to a sunlit beach at sunset, keep the subject exactly the same"
DEV = dict(num_inference_steps=3, guidance_scale=0.0, shift=1.0, timesteps_list=[999, 600, 200])
FULL = dict(num_inference_steps=3, shift=3.0, timesteps_list=None, scheduler_name="default")
if os.environ.get("HIDREAM_FULL") == "1":
    cases = {"t2i": dict(FULL, ref_image_paths=[], prompt=T2I, guidance_scale=5.0, seed=7)}
    if ref_img:
        cases["edit"] = dict(FULL, ref_image_paths=[ref_img], prompt=EDIT, guidance_scale=3.0, seed=9)
else:
    cases = {"t2i_dev": dict(DEV, ref_image_paths=[], prompt=T2I, scheduler_name="flash", seed=8,
                             noise_scale_start=7.5, noise_scale_end=7.5, noise_clip_std=2.5)}
    if ref_img:
        cases["edit_dev"] = dict(DEV, ref_image_paths=[ref_img], prompt=EDIT, scheduler_name="flow_match", seed=10)
meta, tens = {}, {}
for name, kw in cases.items():
    calls.clear()
    draws.clear()
    scale = kw.get("noise_scale_start", pipe.NOISE_SCALE)
    with torch.no_grad():
        pipe.generate_image(model=model, processor=proc, height=S, width=S, **kw)
    noise = scale * torch.randn((1, 3, S, S), generator=torch.Generator("cpu").manual_seed(kw["seed"] + 1))
    c0 = calls[0]
    txt = len(c0["input_ids"])
    n = (S // 32) ** 2
    meta[name] = {k: v for k, v in kw.items() if k != "ref_image_paths"}
    meta[name].update(refs=len(kw["ref_image_paths"]), noise_scale=scale, width=S, height=S,
                      input_ids=c0["input_ids"], position_ids=c0["position_ids"])
    tens[name + ".noise"] = noise.float().contiguous()
    tens[name + ".z"] = pipe.LAST["z"].float().cpu().contiguous()
    tens[name + ".x_pred0"] = c0["x_pred"][txt:txt + n].contiguous()
    for i, d in enumerate(draws):
        tens["%s.draw%d" % (name, i)] = d.contiguous()
    print(name, "ids", txt, "calls", len(calls), "draws", len(draws), flush=True)
json.dump(meta, open(os.path.join(out, "ref.json"), "w"))
save_file(tens, os.path.join(out, "ref.safetensors"))
print("ok")
