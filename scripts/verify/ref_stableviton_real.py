#!/usr/bin/env python3
"""Real-weight StableVITON reference for diffusion/stableviton_real_test.go:
rlawjdghek/StableVITON's own ControlLDM (cldm.model.create_model on
configs/VITONHD.yaml) with the released ckpts/VITONHD.ckpt (Hub
rlawjdghek/StableVITON, 10 GB; FrozenCLIPImageEmbedder also fetches
openai/clip-vit-large-patch14's config and weights, 1.7 GB, before the
checkpoint overwrites them), sampled as inference.py does: F32 on CUDA,
PLMS from q_sample(person latent, 999) at guidance 1.

    python -I scripts/verify/ref_stableviton_real.py <out_dir>

Inputs: StableVITON needs a VITON-HD style sample, which Light cannot
make and which has no pip-installable maker: the DensePose map must come
from the DensePose model VITON-HD used (detectron2's DensePose R50-FPN,
rendered as VITON-HD's image-densepose), the agnostic image and mask from
VITON-HD's agnostic-v3.2 / agnostic-mask (human parsing + OpenPose). The
StableVITON repo ships no examples. So they are arguments, either a
VITON-HD test folder (github.com/shadow2496/VITON-HD's zalando-hd-resized,
which has all of them) or five files:

  SV_DATA         <zalando-hd-resized>/test (folders image, image-densepose,
                  agnostic-v3.2, agnostic-mask, cloth) with SV_NAME (default
                  00006_00.jpg) and SV_CLOTH (default: the same name, the
                  paired garment)
  SV_PERSON, SV_AGNOSTIC, SV_MASK, SV_DENSEPOSE, SV_GARMENT   the files
                  themselves (instead of SV_DATA)

Other environment:
  SV_CODE         a StableVITON checkout (default: cloned at COMMIT under
                  $LIGHT_SRC)
  SV_CKPT         VITONHD.ckpt (default: rlawjdghek/StableVITON's)
  SIZE            WxH (default 384x512, inference.py's; multiples of 64)
  STEPS           PLMS steps (default 20; 1000 / STEPS must leave the last
                  timestep below 1000)
  SEED            default 42
Packages (README's environment): pytorch-lightning 1.5, omegaconf,
opencv-python, einops, open-clip-torch, transformers; xformers is replaced
by torch's SDPA when it is missing.

Two deviations from inference.py, both for a replayable run: the start
latent's noise is drawn from SEED (q_sample(z, 999, noise=...)), and the
VAE encodings take the posterior mode where get_first_stage_encoding
samples (Light takes the mode). Inputs are read as dataset.py's imread
reads them (cv2, resized with INTER_LINEAR to SIZE, masks >= 128 and
inverted).

Writes <out_dir>/: person, agnostic, mask, densepose, garment (the input
files, copied), ref.safetensors: noise, start (x_T), context (the
garment's CLIP image embedding after proj_out, (1, 1, 768)), first_stage_cond (agnostic
latent, mask, DensePose latent: (1, 9, h, w)), person_latent, step<i>
(PLMS's x_prev after step i), latents (the final latent) and image (1, 3,
H, W) in [0, 1]; ref.json.
"""
import os, shutil, sys, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import port_real_common as c  # noqa: E402

COMMIT = "1d8ef0d8df15ad2aa2a0eb77508f4bb80aa37fa8"
out_dir = os.path.abspath(sys.argv[1])
code = c.checkout("SV", "https://github.com/rlawjdghek/StableVITON", COMMIT)
W, H = c.size((384, 512))
STEPS = c.steps(20)

# inputs
if os.environ.get("SV_DATA"):
    d = os.environ["SV_DATA"]
    name = os.environ.get("SV_NAME", "00006_00.jpg")
    cloth = os.environ.get("SV_CLOTH", name)
    files = dict(person=os.path.join(d, "image", name), agnostic=os.path.join(d, "agnostic-v3.2", name),
                 mask=os.path.join(d, "agnostic-mask", name.replace(".jpg", "_mask.png")),
                 densepose=os.path.join(d, "image-densepose", name), garment=os.path.join(d, "cloth", cloth))
else:
    files = {k: os.environ.get("SV_" + k.upper(), "") for k in ("person", "agnostic", "mask", "densepose", "garment")}
files = {k: os.path.abspath(p) if p else p for k, p in files.items()}
missing = [k for k, p in files.items() if not p or not os.path.exists(p)]
if missing:
    raise SystemExit(f"StableVITON needs VITON-HD style inputs: set SV_DATA (a VITON-HD test folder) or "
                     f"SV_PERSON / SV_AGNOSTIC / SV_MASK / SV_DENSEPOSE / SV_GARMENT; missing {missing}")
os.makedirs(out_dir, exist_ok=True)
for k, p in files.items():
    shutil.copy(p, os.path.join(out_dir, k + os.path.splitext(p)[1].lower()))

try:
    import xformers.ops  # noqa: F401
except ImportError:
    x = types.ModuleType("xformers")
    x.ops = types.ModuleType("xformers.ops")
    x.ops.memory_efficient_attention = lambda q, k, v, attn_bias=None, op=None: F.scaled_dot_product_attention(q, k, v)
    sys.modules["xformers"], sys.modules["xformers.ops"] = x, x.ops
import cv2  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

sys.path.insert(0, code)
os.chdir(code)  # the config and modules use paths relative to the checkout
from cldm.model import create_model  # noqa: E402
from cldm.plms_hacked import PLMSSampler  # noqa: E402


def imread(p, h, w, is_mask=False, in_inverse_mask=False):  # dataset.py's
    img = cv2.imread(p)
    if not is_mask:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (w, h))
        img = (img.astype(np.float32) / 127.5) - 1.0
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (w, h))
        img = (img >= 128).astype(np.float32)[:, :, None]
        if in_inverse_mask:
            img = 1 - img
    return img


agn_mask = imread(files["mask"], H, W, is_mask=True, in_inverse_mask=True)
items = dict(agn=imread(files["agnostic"], H, W), agn_mask=agn_mask, cloth=imread(files["garment"], H, W),
             cloth_mask=np.zeros_like(agn_mask), image=imread(files["person"], H, W),
             image_densepose=imread(files["densepose"], H, W), gt_cloth_warped_mask=np.zeros_like(agn_mask))
batch = {k: torch.from_numpy(v)[None] for k, v in items.items()}
batch.update(txt=[""], img_fn=[os.path.basename(files["person"])], cloth_fn=[os.path.basename(files["garment"])])

torch.set_grad_enabled(False)
t0 = time.time()
config = OmegaConf.load(os.path.join(code, "configs", "VITONHD.yaml"))
config.model.params.img_H, config.model.params.img_W = H, W
params = config.model.params
model = create_model(config_path=None, config=config)
ckpt = os.environ.get("SV_CKPT")
if not ckpt:
    from huggingface_hub import hf_hub_download
    ckpt = hf_hub_download("rlawjdghek/StableVITON", "ckpts/VITONHD.ckpt")
sd = torch.load(ckpt, map_location="cpu")
model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
del sd
model = model.cuda().eval()
load_s = time.time() - t0
model.get_first_stage_encoding = lambda post: model.scale_factor * post.mode()  # Light's choice (see above)

sampler = PLMSSampler(model)
rec, stamps = {}, []
orig = sampler.p_sample_plms


def p_sample_plms(*a, **k):
    out = orig(*a, **k)
    c.sync()
    stamps.append(time.time())
    rec[f"step{len(stamps) - 1}"] = out[0].detach().float().cpu().clone()
    return out


sampler.p_sample_plms = p_sample_plms

torch.cuda.reset_peak_memory_stats()
c.sync()
t1 = time.time()
z, cond = model.get_input(batch, params.first_stage_key)
cross = cond["c_crossattn"][0][:1]
if cross.ndim == 4:
    cross = model.get_learned_conditioning(cross)
    cond["c_crossattn"] = [cross]
uc = {"c_concat": cond["c_concat"], "c_crossattn": [model.get_unconditional_conditioning(1)],
      "first_stage_cond": cond["first_stage_cond"]}
sampler.model.batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
noise = torch.randn(z.shape, generator=torch.Generator().manual_seed(c.SEED))
start = model.q_sample(z, torch.full((1,), 999, device=z.device, dtype=torch.long), noise=noise.to(z.device))
samples, _, _ = sampler.sample(STEPS, 1, (4, H // 8, W // 8), cond, x_T=start, verbose=False, eta=0.0,
                               unconditional_conditioning=uc)
x = model.decode_first_stage(samples)
c.sync()
gen_s = time.time() - t1
steady = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else gen_s
ctx = cross
if getattr(model, "proj_out", None) is not None and cross.shape[-1] == 1024:
    ctx = model.proj_out(cross)  # apply_model projects the 1024-wide embedding to the UNet's 768
rec.update(noise=noise, start=start, context=ctx, first_stage_cond=cond["first_stage_cond"], person_latent=z,
           latents=samples, image=((x.clamp(-1, 1) + 1) / 2).float().cpu())
c.save(out_dir, rec, dict(model="stableviton", repo="rlawjdghek/StableVITON", ckpt=ckpt, files={k: os.path.basename(p) for k, p in files.items()},
                          prompt="", width=W, height=H, steps=STEPS, guidance=1.0, seed=c.SEED, load_s=load_s,
                          generate_s=gen_s, steady_step_s=steady, timesteps=sampler.ddim_timesteps.tolist(), peak_gib=c.peak()))
