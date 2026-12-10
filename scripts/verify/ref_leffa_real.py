#!/usr/bin/env python3
"""Real-weight Leffa reference for diffusion/leffa_real_test.go: Leffa's
own LeffaModel and LeffaPipeline (github.com/franciszzj/Leffa, MIT) on
franciszzj/Leffa's virtual_tryon.pth (VITON-HD, tops), driven as its
app.py's leffa_predict drives it, on CUDA. The demo runs F16; this runs F32
by default (DTYPE=f16 for the demo's), with TF32 off.

    python -I scripts/verify/ref_leffa_real.py <out_dir>

Downloads (HF_HOME): franciszzj/Leffa's virtual_tryon.pth (7.2 GB), the
stable-diffusion-inpainting configs and the examples; the official mask
maker adds humanparsing/ and openpose/ (0.74 GB), DensePose densepose/
(0.26 GB).

Environment:
  LEFFA_CODE      a checkout of github.com/franciszzj/Leffa (else cloned at
                  05a259104b6927607776c7edb3e86b75406f20aa under $LIGHT_SRC)
  LEFFA_REPO      the weights (default franciszzj/Leffa; a folder works)
  WEIGHTS         virtual_tryon.pth (default) or virtual_tryon_dc.pth
  PERSON          the person photo (default the repo's
                  examples/person1/01350_00.jpg), fitted to SIZE with
                  Leffa's resize_and_center as the demo does
  GARMENT         the garment photo (default examples/garment/01449_00.jpg)
  MASK            a mask image (white: repaint); else the demo's agnostic
                  mask (its human parser and OpenPose: needs onnxruntime and
                  opencv; get_agnostic_mask_hd(..., 'upper_body')), else a
                  rectangle over the upper body (mask_source in ref.json)
  DENSEPOSE       the person's DensePose map; else detectron2's DensePose as
                  Leffa's DensePosePredictor.predict_seg makes it
                  (detectron2 and DensePose are not on PyPI, see
                  tryon_real_inputs.py), else a synthetic part map
                  (densepose_source). The comparison holds for any of them.
  SIZE            WxH (default 768x1024, the model's)
  STEPS           (default 10; the demo 50), GUIDANCE (default 2.5), SEED
  REF_ONCE=1      ref_acceleration (the reference UNet once, mid-way)
  DTYPE           f32 (default) or f16

Writes <out_dir>/person.png, garment.png, mask.png (binarized),
densepose.png (all at SIZE) and ref.safetensors: noise (the starting
latents, (1, 4, H/8, W/8): the pipeline's randn_like is replaced by them),
noise_step<i> (DDPM's variance noise of step i, drawn from a seeded
generator), step<i> (the latents after step i + 1), masked_latent and
ref_latent (posterior means x 0.18215, Light's choice; the pipeline
samples), image (1, 3, H, W) in [0, 1] (the last latents decoded in F32,
as latent_to_image before its uint8 rounding); ref.json.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import port_real_common as c  # noqa: E402
import tryon_real_inputs as ti  # noqa: E402

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
REPO = os.environ.get("LEFFA_REPO", "franciszzj/Leffa")
WEIGHTS = os.environ.get("WEIGHTS", "virtual_tryon.pth")
DT = os.environ.get("DTYPE", "f32").lower()
assert DT in ("f32", "f16"), DT
W, H = c.size((768, 1024))
STEPS = c.steps(10)
G = float(os.environ.get("GUIDANCE", "2.5"))
REF_ONCE = os.environ.get("REF_ONCE") == "1"
if DT == "f32":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

code = c.checkout("leffa", "https://github.com/franciszzj/Leffa", "05a259104b6927607776c7edb3e86b75406f20aa")
sys.path.insert(0, code)
import diffusers.schedulers.scheduling_ddpm as ddpm_mod  # noqa: E402
from leffa.model import LeffaModel  # noqa: E402
from leffa.pipeline import LeffaPipeline  # noqa: E402
from leffa.transform import LeffaTransform  # noqa: E402
from leffa_utils.utils import resize_and_center  # noqa: E402

snap = c.fetch(REPO, ["stable-diffusion-inpainting/*", WEIGHTS, "examples/*"])

# --- inputs ------------------------------------------------------------------
person = resize_and_center(c.input_image("PERSON", os.path.join(snap, "examples", "person1", "01350_00.jpg")), W, H)
garment = resize_and_center(c.input_image("GARMENT", os.path.join(snap, "examples", "garment", "01449_00.jpg")), W, H)
person, garment = person.convert("RGB"), garment.convert("RGB")
ti.save_png(out_dir, "person", person)
ti.save_png(out_dir, "garment", garment)


def official_mask():
    from huggingface_hub import hf_hub_download
    from preprocess.humanparsing.run_parsing import Parsing
    from preprocess.openpose.run_openpose import OpenPose
    from leffa_utils.utils import get_agnostic_mask_hd
    parsing = Parsing(atr_path=hf_hub_download(REPO, "humanparsing/parsing_atr.onnx"),
                      lip_path=hf_hub_download(REPO, "humanparsing/parsing_lip.onnx"))
    openpose = OpenPose(body_model_path=hf_hub_download(REPO, "openpose/body_pose_model.pth"))
    small = person.resize((384, 512))
    parse, _ = parsing(small)
    keypoints = openpose(small)
    return get_agnostic_mask_hd(parse, keypoints, "upper_body").resize((W, H))


if os.environ.get("MASK"):
    mask, mask_source = Image.open(os.environ["MASK"]).convert("L").resize((W, H), Image.NEAREST), "MASK"
else:
    try:
        mask, mask_source = official_mask(), "Leffa agnostic mask (hd, upper_body)"
    except Exception as e:
        print(f"Leffa's mask maker failed ({e!r}): a rectangle over the upper body", flush=True)
        mask, mask_source = Image.fromarray(ti.torso_mask(W, H)), "rectangle"
mask = ti.save_png(out_dir, "mask", ti.binarize(mask))

if os.environ.get("DENSEPOSE"):
    dp, dp_source = Image.open(os.environ["DENSEPOSE"]).convert("RGB").resize((W, H), Image.NEAREST), "DENSEPOSE"
else:
    a = ti.densepose_seg(np.asarray(person), "leffa")
    if a is not None:
        dp, dp_source = Image.fromarray(a), "detectron2 DensePose (predict_seg)"
    else:
        print("no DensePose: a synthetic part map", flush=True)
        dp, dp_source = Image.fromarray(ti.synthetic_densepose(W, H)), "synthetic"
ti.save_png(out_dir, "densepose", dp)
print("mask:", mask_source, "| densepose:", dp_source, flush=True)

# --- the model ------------------------------------------------------------------------
t0 = time.time()
model = LeffaModel(pretrained_model_name_or_path=os.path.join(snap, "stable-diffusion-inpainting"),
                   pretrained_model=os.path.join(snap, WEIGHTS), dtype="float16" if DT == "f16" else "float32")
model = model.to("cuda").eval()
pipe = LeffaPipeline(model=model, device="cuda")
load_s = time.time() - t0
data = LeffaTransform(height=H, width=W)({"src_image": [person], "ref_image": [garment], "mask": [mask],
                                          "densepose": [dp]})
data = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in data.items()}

# --- recorded randomness and intermediates ----------------------------------------------
ti.posterior_mean()
vae = model.vae
scale = vae.config.scaling_factor
encoded = []
enc_orig = vae.encode


def enc_rec(x, *a, **k):
    out = enc_orig(x, *a, **k)
    encoded.append(out.latent_dist.mean.detach().float().cpu() * scale)
    return out


vae.encode = enc_rec
noise = c.noise(1, 4, H // 8, W // 8)
randn_like = torch.randn_like
torch.randn_like = lambda t, **k: noise.to(t.device, t.dtype)  # the starting latents
draws = ti.NoiseRecorder(ddpm_mod, c.SEED + 1)
rec = c.Steps(model.noise_scheduler)
ti.keep_signature(rec)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
try:
    with torch.no_grad():
        pipe(src_image=data["src_image"], ref_image=data["ref_image"], mask=data["mask"], densepose=data["densepose"],
             ref_acceleration=REF_ONCE, num_inference_steps=STEPS, guidance_scale=G,
             generator=torch.Generator("cuda").manual_seed(c.SEED))
finally:
    torch.randn_like = randn_like
c.sync()
gen_s = time.time() - t0
rec.restore()
draws.restore()
print("timesteps", model.noise_scheduler.timesteps.tolist(), "variance draws", len(draws.draws))
with torch.no_grad():
    last = rec.xs[-1].to("cuda", dtype=next(vae.parameters()).dtype)
    img = (vae.decode(last / scale).sample / 2 + 0.5).clamp(0, 1)

t = {"noise": noise, "masked_latent": encoded[0], "ref_latent": encoded[1], "image": c.image_pt(img),
     **draws.tensors()}
c.save(out_dir, t, dict(model="leffa", repo=REPO, weights=WEIGHTS, prompt="", width=W, height=H, steps=STEPS,
                        guidance=G, ref_once=REF_ONCE, seed=c.SEED, dtype=DT, mask_source=mask_source,
                        densepose_source=dp_source, load_s=load_s, generate_s=gen_s), rec, t0)
