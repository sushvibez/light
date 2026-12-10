#!/usr/bin/env python3
"""Real-weight IDM-VTON reference for diffusion/idm_vton_real_test.go:
IDM-VTON's own try-on pipeline (yisol/IDM-VTON's src/tryon_pipeline.py,
the UNets of src/unet_hacked_tryon.py and src/unet_hacked_garmnet.py)
driven as gradio_demo/app.py drives it, on yisol/IDM-VTON's weights (CC
BY-NC-SA 4.0: research only), on CUDA. The demo runs F16; this runs F32 by
default (DTYPE=f16 for the demo's), with TF32 off, so that Light's F32 run
can be held to tight bars.

    python -I scripts/verify/ref_idm_vton_real.py <out_dir>

Downloads (HF_HOME): yisol/IDM-VTON's unet (12.0 GB .bin, F32),
unet_encoder (10.3 GB), image_encoder (2.5 GB), text encoders (3.3 GB),
VAE and tokenizers: 28 GB. The official mask maker adds humanparsing/ and
openpose/ (0.74 GB) and DensePose franciszzj/Leffa's densepose/ (0.26 GB).

Environment:
  IDM_VTON_CODE   a checkout of github.com/yisol/IDM-VTON (else cloned at
                  06ad89ba2f78d77a5ba21d7f7fd392254971fda2 under $LIGHT_SRC)
  IDM_VTON_REPO   the weights (default yisol/IDM-VTON; a folder works)
  PERSON          the person photo (default the demo's
                  gradio_demo/example/human/00034_00.jpg), stretched to SIZE
                  as the demo stretches it to 768 x 1024
  GARMENT         the garment photo (default example/cloth/04469_00.jpg)
  DESC            the garment description (default "a short sleeve round
                  neck t-shirt")
  MASK            a mask image (white: repaint); else the demo's auto-mask
                  (its human parser and OpenPose: needs onnxruntime and
                  opencv; get_mask_location('hd', 'upper_body')), else a
                  rectangle over the upper body (mask_source in ref.json)
  DENSEPOSE       the person's DensePose map; else detectron2's DensePose
                  as apply_net show dp_segm makes it (detectron2 and
                  DensePose are not on PyPI, see tryon_real_inputs.py), else
                  a synthetic part map (densepose_source in ref.json). The
                  comparison with Light holds for any mask and map.
  SIZE            WxH (default 768x1024, the model's)
  STEPS           (default 10; the demo 30), GUIDANCE (default 2), SEED
  DTYPE           f32 (default) or f16 (the demo's)

Writes <out_dir>/person.png, garment.png, mask.png (binarized as the
pipeline does), pose.png (all at SIZE, so Light reads them unresized) and
ref.safetensors: noise (1, 4, H/8, W/8; the pipeline's starting latents),
noise_step<i> (DDPM's variance noise of step i, drawn here from a seeded
generator), step<i> (the latents after step i + 1), masked_latent,
pose_latent, garment_latent (posterior means x 0.13025: Light takes the
mean, the pipeline samples, so the sample is replaced by the mean),
image_hidden (CLIP's penultimate states, zero image then garment),
ip_tokens (the Resampler's), image (1, 3, H, W) in [0, 1]; ref.json.
"""
import os, sys, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import port_real_common as c  # noqa: E402
import tryon_real_inputs as ti  # noqa: E402

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
REPO = os.environ.get("IDM_VTON_REPO", "yisol/IDM-VTON")
DT = os.environ.get("DTYPE", "f32").lower()
dt = {"f32": torch.float32, "f16": torch.float16}[DT]
W, H = c.size((768, 1024))
STEPS = c.steps(10)
G = float(os.environ.get("GUIDANCE", "2"))
DESC = os.environ.get("DESC", "a short sleeve round neck t-shirt")
NEG = "monochrome, lowres, bad anatomy, worst quality, low quality"
if dt == torch.float32:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

code = c.checkout("idm-vton", "https://github.com/yisol/IDM-VTON", "06ad89ba2f78d77a5ba21d7f7fd392254971fda2")

# --- diffusers 0.25 names IDM-VTON's modules import (as ref_idm_vton.py) ---
import diffusers.models.embeddings as emb  # noqa: E402
import diffusers.pipelines.controlnet as pcn  # noqa: E402

if not hasattr(emb, "PositionNet"):
    emb.PositionNet = emb.GLIGENTextBoundingboxProjection
if not hasattr(pcn, "MultiControlNetModel"):
    from diffusers.models.controlnets.multicontrolnet import MultiControlNetModel
    pcn.MultiControlNetModel = MultiControlNetModel
for name, attrs in {"diffusers.models.dual_transformer_2d": ["DualTransformer2DModel"],
                    "diffusers.models.lora": ["LoRALinearLayer"],
                    "diffusers.models.transformer_2d": ["Transformer2DModel"]}.items():
    try:
        __import__(name)
        mod = sys.modules[name]
    except ImportError:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    for a in attrs:
        if not hasattr(mod, a):
            if a == "Transformer2DModel":
                from diffusers.models.transformers.transformer_2d import Transformer2DModel as T
                setattr(mod, a, T)
            else:
                setattr(mod, a, type(a, (torch.nn.Module,), {}))
from diffusers.models.attention_processor import Attention as _Attention  # noqa: E402

_set_processor = _Attention.set_processor
_Attention.set_processor = lambda self, processor, _remove_lora=False: _set_processor(self, processor)

sys.path.insert(0, code)
import src.tryon_pipeline as tp  # noqa: E402
import src.unet_hacked_garmnet as uhg  # noqa: E402
import src.unet_hacked_tryon as uht  # noqa: E402
import diffusers.schedulers.scheduling_ddpm as ddpm_mod  # noqa: E402
from diffusers import AutoencoderKL, DDPMScheduler  # noqa: E402
from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPTextModel, CLIPTextModelWithProjection,  # noqa: E402
                          CLIPVisionModelWithProjection)

# --- inputs ------------------------------------------------------------------
ex = os.path.join(code, "gradio_demo", "example")
person = c.input_image("PERSON", os.path.join(ex, "human", "00034_00.jpg")).resize((W, H))
garment = c.input_image("GARMENT", os.path.join(ex, "cloth", "04469_00.jpg")).resize((W, H))
ti.save_png(out_dir, "person", person)
ti.save_png(out_dir, "garment", garment)


def official_mask():
    """The demo's auto-mask: parser and OpenPose at 384 x 512, then
    get_mask_location('hd', 'upper_body'), resized to the output."""
    from huggingface_hub import hf_hub_download
    links = {"ckpt/humanparsing/parsing_atr.onnx": "humanparsing/parsing_atr.onnx",
             "ckpt/humanparsing/parsing_lip.onnx": "humanparsing/parsing_lip.onnx",
             "ckpt/openpose/ckpts/body_pose_model.pth": "openpose/ckpts/body_pose_model.pth"}
    for dst, src in links.items():
        p = os.path.join(code, dst)
        if (os.path.getsize(p) if os.path.exists(p) else 0) < 1000:  # the clone holds placeholders
            f = hf_hub_download(REPO, src)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if os.path.lexists(p):
                os.remove(p)
            os.symlink(f, p)
    sys.path.insert(0, os.path.join(code, "gradio_demo"))
    sys.path.insert(0, os.path.join(code, "preprocess", "openpose"))
    from preprocess.humanparsing.run_parsing import Parsing
    from preprocess.openpose.run_openpose import OpenPose
    from utils_mask import get_mask_location
    small = person.resize((384, 512))
    keypoints = OpenPose(0)(small)
    parse, _ = Parsing(0)(small)
    mask, _ = get_mask_location("hd", "upper_body", parse, keypoints)
    return mask.resize((W, H))


if os.environ.get("MASK"):
    mask, mask_source = Image.open(os.environ["MASK"]).convert("L").resize((W, H), Image.NEAREST), "MASK"
else:
    try:
        mask, mask_source = official_mask(), "IDM-VTON auto-mask"
    except Exception as e:
        print(f"the demo's auto-mask failed ({e!r}): a rectangle over the upper body", flush=True)
        mask, mask_source = Image.fromarray(ti.torso_mask(W, H)), "rectangle"
mask = ti.save_png(out_dir, "mask", ti.binarize(mask))

if os.environ.get("DENSEPOSE"):
    pose, pose_source = Image.open(os.environ["DENSEPOSE"]).convert("RGB").resize((W, H)), "DENSEPOSE"
else:
    dp = ti.densepose_seg(np.asarray(person.resize((384, 512))), "idm")
    if dp is not None:
        pose, pose_source = Image.fromarray(dp).resize((W, H)), "detectron2 DensePose (apply_net dp_segm)"
    else:
        print("no DensePose: a synthetic part map", flush=True)
        pose, pose_source = Image.fromarray(ti.synthetic_densepose(W, H)), "synthetic"
ti.save_png(out_dir, "pose", pose)
print("mask:", mask_source, "| pose:", pose_source, flush=True)

# --- the pipeline, as the demo builds it -------------------------------------------
snap = c.fetch(REPO, ["model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*",
                      "tokenizer_2/*", "unet/*", "unet_encoder/*", "image_encoder/*", "vae/*"])
t0 = time.time()
unet = uht.UNet2DConditionModel.from_pretrained(snap, subfolder="unet", torch_dtype=dt)
garm = uhg.UNet2DConditionModel.from_pretrained(snap, subfolder="unet_encoder", torch_dtype=dt)
pipe = tp.StableDiffusionXLInpaintPipeline.from_pretrained(
    snap, unet=unet, vae=AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=dt),
    feature_extractor=CLIPImageProcessor(),
    text_encoder=CLIPTextModel.from_pretrained(snap, subfolder="text_encoder", torch_dtype=dt),
    text_encoder_2=CLIPTextModelWithProjection.from_pretrained(snap, subfolder="text_encoder_2", torch_dtype=dt),
    tokenizer=AutoTokenizer.from_pretrained(snap, subfolder="tokenizer", use_fast=False),
    tokenizer_2=AutoTokenizer.from_pretrained(snap, subfolder="tokenizer_2", use_fast=False),
    scheduler=DDPMScheduler.from_pretrained(snap, subfolder="scheduler"),
    image_encoder=CLIPVisionModelWithProjection.from_pretrained(snap, subfolder="image_encoder", torch_dtype=dt),
    torch_dtype=dt)
pipe.unet_encoder = garm
pipe.to("cuda")
garm.to("cuda")
for m in (unet, garm, pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe.image_encoder):
    m.eval().requires_grad_(False)
load_s = time.time() - t0

# --- recorded randomness and intermediates -----------------------------------------
ti.posterior_mean()
noise = c.noise(1, 4, H // 8, W // 8)
draws = ti.NoiseRecorder(ddpm_mod, c.SEED + 1)
cap = {}
orig_proj = unet.encoder_hid_proj.forward


def proj_rec(x):
    y = orig_proj(x)
    cap.setdefault("image_hidden", x.detach().float().cpu().clone())
    cap.setdefault("ip_tokens", y.detach().float().cpu().clone())
    return y


unet.encoder_hid_proj.forward = proj_rec


def tt(img):  # transforms.ToTensor() then Normalize([0.5], [0.5])
    a = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)
    return ((a - 0.5) / 0.5)[None].to("cuda", dt)


rec = c.Steps(pipe.scheduler)
ti.keep_signature(rec)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
with torch.no_grad():
    pe, npe, ppe, nppe = pipe.encode_prompt("model is wearing " + DESC, num_images_per_prompt=1,
                                            do_classifier_free_guidance=True, negative_prompt=NEG)
    pec, _, _, _ = pipe.encode_prompt(["a photo of " + DESC], num_images_per_prompt=1,
                                      do_classifier_free_guidance=False, negative_prompt=[NEG])
    peak_enc = torch.cuda.max_memory_allocated()
    img = pipe(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=ppe,
               negative_pooled_prompt_embeds=nppe, num_inference_steps=STEPS, strength=1.0, pose_img=tt(pose),
               text_embeds_cloth=pec, cloth=tt(garment), mask_image=mask, image=person, height=H, width=W,
               ip_adapter_image=garment, guidance_scale=G, latents=noise.to("cuda", dt), output_type="pt")[0]
c.sync()
gen_s = time.time() - t0
rec.restore()
draws.restore()
print("timesteps", pipe.scheduler.timesteps.tolist(), "variance draws", len(draws.draws))

with torch.no_grad():  # the pipeline's own preprocessing, for the latent checks
    vae, s = pipe.vae, pipe.vae.config.scaling_factor
    init_image = pipe.image_processor.preprocess(person, height=H, width=W).to("cuda", dt)
    m = pipe.mask_processor.preprocess(mask, height=H, width=W).to("cuda", dt)
    if vae.config.force_upcast and dt == torch.float16:
        vae.to(torch.float32)
        init_image, m = init_image.float(), m.float()
    vdt = next(vae.parameters()).dtype
    lat = lambda x: vae.encode(x.to(vdt)).latent_dist.mean * s
    masked = lat(init_image * (m < 0.5))
    pose_lat = lat(tt(pose))
    garm_lat = lat(tt(garment))

t = {"noise": noise, "masked_latent": masked, "pose_latent": pose_lat, "garment_latent": garm_lat,
     "image": c.image_pt(img), **cap, **draws.tensors()}
c.save(out_dir, t, dict(model="idm_vton", repo=REPO, prompt=DESC, negative=NEG, width=W, height=H, steps=STEPS,
                        guidance=G, seed=c.SEED, dtype=DT, mask_source=mask_source, densepose_source=pose_source,
                        load_s=load_s, generate_s=gen_s), rec, t0, peak_enc)
