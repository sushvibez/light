#!/usr/bin/env python3
"""Real-weight OOTDiffusion reference for diffusion/ootd_real_test.go:
levihsu/OOTDiffusion's own OotdPipeline (ootd/pipelines_ootd, the code's
pinned diffusers 0.24 / transformers 4.36) on the released checkpoints, on
CUDA, the way ootd/inference_ootd_{hd,dc}.py and run/run_ootd.py drive it,
for the half-body (hd) and full-body (dc) models in turn.

    python -I scripts/verify/ref_ootd_real.py <out_dir>

The mask is made by OOTDiffusion's own tools as run_ootd.py makes it:
OpenPose body keypoints (preprocess/openpose, checkpoints/openpose) and the
ATR / LIP human parsers (preprocess/humanparsing, ONNX on the CPU), then
run/utils_ootd.get_mask_location; the masked person is the 127 grey
composited over the mask. These need opencv-python, onnxruntime,
scikit-image, einops and the "config" package (OOTDiffusion's
requirements.txt). OOTD_MASK skips them with a mask image of your own.

The only random draw is the starting latents, drawn from SEED on the CPU
(1, 4, H/8, W/8) and passed as latents=, so Light starts from the same.
The VAE encodings take latent_dist.mode() in the pipeline itself.

Weights: levihsu/OOTDiffusion's checkpoints/ootd (VAE and text encoder
.bin, 0.8 GB; per model two F32 UNets, 6.9 GB: 13.8 GB for hd + dc),
checkpoints/humanparsing/*.onnx (0.5 GB), checkpoints/openpose (0.2 GB)
and openai/clip-vit-large-patch14 (1.7 GB of safetensors). They are linked
into the checkout's checkpoints/ folder, where the code looks for them.

Environment:
  OOTD_CODE       an OOTDiffusion checkout (default: cloned at COMMIT under
                  $LIGHT_SRC)
  OOTD_PACKAGES   a folder put first on sys.path with the code's pinned
                  packages (pip install --no-deps --target <dir>
                  diffusers==0.24.0 transformers==4.36.2
                  huggingface-hub==0.20.3 tokenizers==0.15.2
                  accelerate==0.26.1); newer diffusers lack what
                  pipeline_ootd.py imports
  OOTD_REPO       the weights repo or folder (levihsu/OOTDiffusion)
  OOTD_MODELS     the models to run (default "hd dc")
  OOTD_PERSON     the person (default run/examples/model/01008_00.jpg)
  OOTD_GARMENT    the garment (default run/examples/garment/00055_00.jpg)
  OOTD_CATEGORY   dc's category: 0 upperbody (default), 1 lowerbody, 2 dress
  OOTD_MASK       a mask image (white: repaint) instead of OpenPose + parsing
  OOTD_DTYPE      f32 (default: the UNets as stored, tight bars) or f16
                  (inference_ootd_*.py's dtype)
  SIZE            WxH (default 768x1024, run_ootd.py's)
  STEPS           default 10 (run_ootd.py: 20)
  SCALE           image guidance (default 2.0, run_ootd.py's)
  SEED            default 42

Writes <out_dir>/<model>/ (model hd, dc): person.png, garment.png (resized
to SIZE as run_ootd.py does), mask.png, masked.png, ref.safetensors (noise,
prompt_embeds, step<i>: the latents after step i's scheduler step and mask
blend, latents, image (1, 3, H, W) in [0, 1]) and ref.json.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("OOTD_PACKAGES"):
    sys.path.insert(0, os.environ["OOTD_PACKAGES"])
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import port_real_common as c  # noqa: E402

# F32 means F32: cuDNN would otherwise run the convolutions (the CLIP
# vision tower's patch embedding among them) in TF32.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

COMMIT = "13ef0faba266cdde9febc8ad39be2395bbb89d9c"
CATEGORIES = ["upperbody", "lowerbody", "dress"]
CATEGORIES_UTILS = ["upper_body", "lower_body", "dresses"]

out_root = sys.argv[1]
code = c.checkout("OOTD", "https://github.com/levihsu/OOTDiffusion", COMMIT)
repo = os.environ.get("OOTD_REPO", "levihsu/OOTDiffusion")
MODELS = os.environ.get("OOTD_MODELS", "hd dc").split()
W, H = c.size((768, 1024))
STEPS = c.steps(10)
SCALE = float(os.environ.get("SCALE", "2.0"))
CAT = int(os.environ.get("OOTD_CATEGORY", "0"))
DT = torch.float16 if os.environ.get("OOTD_DTYPE", "f32").lower() == "f16" else torch.float32
dev = "cuda"

weights = c.fetch(repo, ["checkpoints/ootd/*.json"] + [f"checkpoints/ootd/{s}/*" for s in
                  ("vae", "text_encoder", "tokenizer", "scheduler", "feature_extractor")] +
                  ["checkpoints/humanparsing/*.onnx", "checkpoints/openpose/*"] +
                  [f"checkpoints/ootd/ootd_{m}/*" for m in MODELS])
clip_dir = c.fetch("openai/clip-vit-large-patch14", ["*.json", "*.txt", "model.safetensors"])
ck = os.path.join(code, "checkpoints")
os.makedirs(ck, exist_ok=True)
for name, target in (("ootd", os.path.join(weights, "checkpoints", "ootd")),
                     ("humanparsing", os.path.join(weights, "checkpoints", "humanparsing")),
                     ("openpose", os.path.join(weights, "checkpoints", "openpose")),
                     ("clip-vit-large-patch14", clip_dir)):
    link = os.path.join(ck, name)
    if not os.path.exists(link):
        os.symlink(target, link, target_is_directory=True)

sys.path[:0] = [os.path.join(code, "ootd"), os.path.join(code, "run"), code]
from diffusers import AutoencoderKL, UniPCMultistepScheduler  # noqa: E402
from pipelines_ootd.pipeline_ootd import OotdPipeline  # noqa: E402
from pipelines_ootd.unet_garm_2d_condition import UNetGarm2DConditionModel  # noqa: E402
from pipelines_ootd.unet_vton_2d_condition import UNetVton2DConditionModel  # noqa: E402
from transformers import AutoProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection  # noqa: E402

person = c.input_image("OOTD_PERSON", os.path.join(code, "run", "examples", "model", "01008_00.jpg")).resize((W, H))
garment = c.input_image("OOTD_GARMENT", os.path.join(code, "run", "examples", "garment", "00055_00.jpg")).resize((W, H))


def make_mask(model_type):
    """run_ootd.py's mask: OpenPose and the parsers at 384 x 512."""
    if os.environ.get("OOTD_MASK"):
        m = Image.open(os.environ["OOTD_MASK"]).convert("L").resize((W, H), Image.NEAREST)
        m = Image.fromarray(np.where(np.array(m) >= 127, 255, 0).astype(np.uint8))
        return m, Image.fromarray((np.array(m) // 255 * 127).astype(np.uint8))
    from preprocess.humanparsing.run_parsing import Parsing
    from preprocess.openpose.run_openpose import OpenPose
    from utils_ootd import get_mask_location
    small = person.resize((384, 512))
    keypoints = OpenPose(0)(small)
    parse, _ = Parsing(0)(small)
    cat = CATEGORIES_UTILS[CAT if model_type == "dc" else 0]
    mask, gray = get_mask_location(model_type, cat, parse, keypoints)
    return mask.resize((W, H), Image.NEAREST), gray.resize((W, H), Image.NEAREST)


torch.set_grad_enabled(False)
ootd_dir = os.path.join(ck, "ootd")
for model_type in MODELS:
    out_dir = os.path.join(out_root, model_type)
    os.makedirs(out_dir, exist_ok=True)
    category = CATEGORIES[CAT if model_type == "dc" else 0]
    mask, mask_gray = make_mask(model_type)
    masked = Image.composite(mask_gray, person, mask)
    person.save(os.path.join(out_dir, "person.png"))
    garment.save(os.path.join(out_dir, "garment.png"))
    mask.save(os.path.join(out_dir, "mask.png"))
    masked.save(os.path.join(out_dir, "masked.png"))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    unets = os.path.join(ootd_dir, f"ootd_{model_type}", "checkpoint-36000")
    vae = AutoencoderKL.from_pretrained(ootd_dir, subfolder="vae", torch_dtype=DT)
    garm = UNetGarm2DConditionModel.from_pretrained(unets, subfolder="unet_garm", torch_dtype=DT, use_safetensors=True)
    vton = UNetVton2DConditionModel.from_pretrained(unets, subfolder="unet_vton", torch_dtype=DT, use_safetensors=True)
    te = CLIPTextModel.from_pretrained(ootd_dir, subfolder="text_encoder").to(dev)
    tok = CLIPTokenizer.from_pretrained(ootd_dir, subfolder="tokenizer")
    sched = UniPCMultistepScheduler.from_config(UniPCMultistepScheduler.load_config(ootd_dir, subfolder="scheduler"))
    proc = AutoProcessor.from_pretrained(clip_dir)
    venc = CLIPVisionModelWithProjection.from_pretrained(clip_dir).to(dev)
    pipe = OotdPipeline(vae=vae, text_encoder=te, tokenizer=tok, unet_garm=garm, unet_vton=vton, scheduler=sched,
                        safety_checker=None, feature_extractor=None, requires_safety_checker=False).to(dev)
    pipe.set_progress_bar_config(disable=True)
    load_s = time.time() - t0

    def tokenize(captions, n):  # OOTDiffusion*.tokenize_captions
        return tok(captions, max_length=n, padding="max_length", truncation=True, return_tensors="pt").input_ids

    # OOTDiffusionHD / DC.__call__
    prompt_image = venc(proc(images=garment, return_tensors="pt").to(dev).data["pixel_values"]).image_embeds.unsqueeze(1)
    if model_type == "hd":
        prompt_embeds = te(tokenize([""], 2).to(dev))[0]
        prompt_embeds[:, 1:] = prompt_image[:]
    else:
        prompt_embeds = torch.cat([te(tokenize([category], 3).to(dev))[0], prompt_image], dim=1)
    g = torch.Generator().manual_seed(c.SEED)
    init = torch.randn(1, 4, H // 8, W // 8, generator=g)
    lats, stamps = [], []

    def on_step(p, i, t, kw):
        c.sync()
        stamps.append(time.time())
        lats.append(kw["latents"].detach().float().cpu().clone())
        return {}

    c.sync()
    t0 = time.time()
    img = pipe(prompt_embeds=prompt_embeds.to(DT), image_garm=garment, image_vton=masked, mask=mask, image_ori=person,
               num_inference_steps=STEPS, image_guidance_scale=SCALE, latents=init.to(dev, DT), output_type="pt",
               callback_on_step_end=on_step).images
    c.sync()
    gen_s = time.time() - t0
    steady = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else stamps[0] - t0
    rec = {"noise": init, "prompt_embeds": prompt_embeds[0], "latents": lats[-1], "image": c.image_pt(img)}
    for i, z in enumerate(lats):
        rec[f"step{i}"] = z
    c.save(out_dir, rec, dict(model="ootd-" + model_type, ootd_model=model_type, repo=repo, prompt="", category=category,
                              width=W, height=H, steps=STEPS, guidance=SCALE, seed=c.SEED,
                              dtype="f16" if DT == torch.float16 else "f32", load_s=load_s, generate_s=gen_s,
                              step_s=[stamps[0] - t0] + [b - a for a, b in zip(stamps, stamps[1:])], steady_step_s=steady,
                              peak_gib=c.peak(), timesteps=sched.timesteps.tolist()))
    del pipe, garm, vton, vae, te, venc
    torch.cuda.empty_cache()
