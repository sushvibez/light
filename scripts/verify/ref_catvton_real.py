#!/usr/bin/env python3
"""Real-weight CatVTON reference for diffusion/catvton_real_test.go:
CatVTONPipeline (Zheng-Chong/CatVTON's pipeline.py; the original repository
is gone, chflame163/ComfyUI_CatVTON_Wrapper keeps the code with its
cloth_masker.py, loaded here with stubs for ComfyUI's folder_paths) on SD
1.5 inpainting + zhengchong/CatVTON's mix-48k-1024 attention (CC BY-NC-SA
4.0) + stabilityai/sd-vae-ft-mse, F32 on CUDA with TF32 off (the pipeline's
use_tf32 is passed False), as Light loads them: the inpainting UNet's FP16
safetensors (stable-diffusion-v1-5/stable-diffusion-inpainting) widened to
F32.

The mask is CatVTON's own: AutoMasker (DensePose + SCHP ATR / LIP,
zhengchong/CatVTON's DensePose/ and SCHP/) for 'upper' clothes, blurred
(factor 9) and binarized as CatVTON's app does: the mask shape Light's
clothes parser does not make yet (ROADMAP: CatVTON's mask for tops). The
Go test runs Light on that mask, so the check covers the pipeline on it.

    python -I scripts/verify/ref_catvton_real.py <out_dir>

Downloads (HF_HOME): the inpainting UNet (1.7 GB F16), the VAE (0.33 GB),
the attention (0.2 GB); AutoMasker adds DensePose (0.26 GB) and SCHP
(0.53 GB).

Environment:
  CATVTON_CODE    a checkout of github.com/chflame163/ComfyUI_CatVTON_Wrapper
                  (else cloned at e2ae9b62c53a7c2e009f2448975c6909c83f73b5
                  under $LIGHT_SRC)
  CATVTON_BASE    the SD 1.5 inpainting repo (default
                  stable-diffusion-v1-5/stable-diffusion-inpainting)
  VERSION         mix-48k-1024 (default), vitonhd-16k-512, dresscode-16k-512
  PERSON          the person photo (default the wrapper's workflow/girl.jpg),
                  cropped to SIZE with CatVTON's resize_and_crop
  GARMENT         the garment photo (default workflow/panda_t_shirt.jpg),
                  padded with resize_and_padding
  MASK            a mask image (white: repaint) in place of AutoMasker's;
                  AutoMasker needs detectron2 + DensePose (not on PyPI, see
                  tryon_real_inputs.py), opencv; without them a rectangle
                  over the upper body stands in (mask_source in ref.json)
  CLOTH_TYPE      AutoMasker's part: upper (default), lower, overall
  SIZE            WxH (default 768x1024, the model's)
  STEPS           (default 10; the app 50), GUIDANCE (default 2.5), SEED

Writes <out_dir>/person.png, garment.png (at SIZE), mask.png (binarized),
mask_raw.png (AutoMasker's before the blur), ref.safetensors: noise (the
starting latents (1, 4, 2 x H/8, W/8), person over garment), noise_step<i>
(DDIM's eta-1 variance noise of step i), step<i> (the stacked latents
after step i + 1), masked_latent and condition_latent (posterior means x
0.18215: Light's choice; the pipeline samples), image (1, 3, H, W) in
[0, 1] (the person half decoded); ref.json.
"""
import importlib.util, os, sys, tempfile, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import port_real_common as c  # noqa: E402
import tryon_real_inputs as ti  # noqa: E402

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
BASE = os.environ.get("CATVTON_BASE", "stable-diffusion-v1-5/stable-diffusion-inpainting")
ATTN = "zhengchong/CatVTON"
VAE = "stabilityai/sd-vae-ft-mse"
VERSION = os.environ.get("VERSION", "mix-48k-1024")
W, H = c.size((768, 1024))
STEPS = c.steps(10)
G = float(os.environ.get("GUIDANCE", "2.5"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

code = c.checkout("catvton", "https://github.com/chflame163/ComfyUI_CatVTON_Wrapper",
                  "e2ae9b62c53a7c2e009f2448975c6909c83f73b5")
base = c.fetch(BASE, ["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors", "scheduler/*"])
vae_dir = c.fetch(VAE, ["config.json", "diffusion_pytorch_model.safetensors"])
attn = c.fetch(ATTN, [VERSION + "/attention/*", "DensePose/*", "SCHP/*"] if not os.environ.get("MASK")
               else [VERSION + "/attention/*"])

# --- the wrapper's modules as package cvw (py/) with cvw.catvton; ComfyUI's
# folder_paths stubbed: models_dir/CatVTON/sd-vae-ft-mse is where the
# pipeline reads the VAE.
models_dir = tempfile.mkdtemp(prefix="catvton-models-")
os.makedirs(os.path.join(models_dir, "CatVTON"))
os.symlink(vae_dir, os.path.join(models_dir, "CatVTON", "sd-vae-ft-mse"))
fp = types.ModuleType("folder_paths")
fp.models_dir = models_dir
sys.modules["folder_paths"] = fp
for name, path in (("cvw", os.path.join(code, "py")), ("cvw.catvton", os.path.join(code, "py", "catvton"))):
    pkg = types.ModuleType(name)
    pkg.__path__ = [path]
    sys.modules[name] = pkg


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=None)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


import diffusers.schedulers.scheduling_ddim as ddim_mod  # noqa: E402
from diffusers import UNet2DConditionModel  # noqa: E402
from diffusers.image_processor import VaeImageProcessor  # noqa: E402

pl = load("cvw.catvton.pipeline", os.path.join(code, "py", "catvton", "pipeline.py"))
u1 = sys.modules["cvw.catvton.utils1"]


class FP16UNet:  # the pipeline loads unet/ plainly: the repo has only the fp16 variant, as Light reads it
    @staticmethod
    def from_pretrained(path, subfolder=None, **k):
        return UNet2DConditionModel.from_pretrained(path, subfolder=subfolder, variant="fp16", torch_dtype=torch.float32)


pl.UNet2DConditionModel = FP16UNet

# --- inputs --------------------------------------------------------------------------
wf = os.path.join(code, "workflow")
person = u1.resize_and_crop(c.input_image("PERSON", os.path.join(wf, "girl.jpg")), (W, H))
garment = u1.resize_and_padding(c.input_image("GARMENT", os.path.join(wf, "panda_t_shirt.jpg")), (W, H))
ti.save_png(out_dir, "person", person)
ti.save_png(out_dir, "garment", garment)


def auto_mask():
    """CatVTON's AutoMasker on the cropped person."""
    for name, path in (("cvw.model", os.path.join(code, "py", "catvton")),):
        pkg = types.ModuleType(name)
        pkg.__path__ = [path]
        sys.modules[name] = pkg
    for sub in ("SCHP", "DensePose"):  # cloth_masker imports ..model.SCHP / ..model.DensePose
        d = os.path.join(code, "py", "catvton", sub)
        spec = importlib.util.spec_from_file_location("cvw.model." + sub, os.path.join(d, "__init__.py"),
                                                      submodule_search_locations=[d])
        m = importlib.util.module_from_spec(spec)
        sys.modules["cvw.model." + sub] = m
        spec.loader.exec_module(m)
    cm = load("cvw.catvton.cloth_masker", os.path.join(code, "py", "catvton", "cloth_masker.py"))
    masker = cm.AutoMasker(densepose_ckpt=os.path.join(attn, "DensePose"), schp_ckpt=os.path.join(attn, "SCHP"),
                           device="cuda")
    return masker(person, os.environ.get("CLOTH_TYPE", "upper"))["mask"]


if os.environ.get("MASK"):
    raw, mask_source = Image.open(os.environ["MASK"]).convert("L").resize((W, H), Image.NEAREST), "MASK"
else:
    try:
        raw, mask_source = auto_mask(), "CatVTON AutoMasker (%s)" % os.environ.get("CLOTH_TYPE", "upper")
    except Exception as e:
        print(f"AutoMasker failed ({e!r}): a rectangle over the upper body", flush=True)
        raw, mask_source = Image.fromarray(ti.torso_mask(W, H)), "rectangle"
ti.save_png(out_dir, "mask_raw", raw.convert("L"))
blurred = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True,
                            do_convert_grayscale=True).blur(raw.convert("L"), blur_factor=9)  # as CatVTON's app
mask = ti.save_png(out_dir, "mask", ti.binarize(blurred))
print("mask:", mask_source, flush=True)

# --- the pipeline ------------------------------------------------------------------------
t0 = time.time()
pipe = pl.CatVTONPipeline(base_ckpt=base, attn_ckpt=attn, attn_ckpt_version={"mix-48k-1024": "mix",
                          "vitonhd-16k-512": "vitonhd", "dresscode-16k-512": "dresscode"}[VERSION],
                          weight_dtype=torch.float32, device="cuda", use_tf32=False)
load_s = time.time() - t0

ti.posterior_mean()
encoded = []
enc_orig = pl.compute_vae_encodings


def enc_rec(image, vae):
    z = enc_orig(image, vae)
    encoded.append(z.detach().float().cpu().clone())
    return z


pl.compute_vae_encodings = enc_rec
start = ti.NoiseRecorder(pl, c.SEED)  # the starting latents (the pipeline's randn_tensor)
draws = ti.NoiseRecorder(ddim_mod, c.SEED + 1)
rec = c.Steps(pipe.noise_scheduler)
ti.keep_signature(rec)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
with torch.no_grad():
    pipe(image=person, condition_image=garment, mask=mask, num_inference_steps=STEPS, guidance_scale=G,
         height=H, width=W, generator=torch.Generator("cuda").manual_seed(c.SEED), eta=1.0)
c.sync()
gen_s = time.time() - t0
for r in (rec, start, draws):
    r.restore()
print("timesteps", pipe.noise_scheduler.timesteps.tolist(), "variance draws", len(draws.draws))
with torch.no_grad():
    last = rec.xs[-1].to("cuda")
    top = last.split(last.shape[-2] // 2, dim=-2)[0]
    img = (pipe.vae.decode(top / pipe.vae.config.scaling_factor).sample / 2 + 0.5).clamp(0, 1)

t = {"noise": start.draws[0], "masked_latent": encoded[0], "condition_latent": encoded[1], "image": c.image_pt(img),
     **draws.tensors()}
c.save(out_dir, t, dict(model="catvton", repo=BASE, attention=ATTN, version=VERSION, vae=VAE, prompt="",
                        width=W, height=H, steps=STEPS, guidance=G, eta=1.0, seed=c.SEED, dtype="f32",
                        mask_source=mask_source, load_s=load_s, generate_s=gen_s), rec, t0)
