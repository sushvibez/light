"""HunyuanVideo 1.5 on real weights with diffusers' own pipeline code, for
diffusion/hunyuanvideo15_real_test.go.

usage: ref_hunyuanvideo15_real.py <pipeline folder> <out dir> [image] [steps] [frames] [vae folder] [text folder]

The weights' licence (Tencent Hunyuan Community) does not cover the EU, the
UK or South Korea: run this only on machines outside those territories.

Without an image: text to video with a HunyuanVideo15Pipeline folder (the
480p_t2v_distilled one: no guidance); with one: image to video with a
HunyuanVideo15ImageToVideoPipeline folder (480p_i2v_step_distilled:
meanflow). The vae and the text encoders (text_encoder, tokenizer,
text_encoder_2, tokenizer_2) may come from other folders (the same
weights in every variant). BF16 as the release's examples, the VAE tiled;
the loop is the pipeline's own (checked against a pipe() call on the same
noise), so each step's latents can be saved. F32 yardstick: the prompt
states with the encoder at F32, the transformer at F32 teacher-forced on
some of the BF16 run's steps (F32 timesteps and prompt states) and a whole
F32 run; the decoder at F32 on the BF16 run's final latents. Writes
<out>/ref.safetensors, ref.json, frames.npy (F, H, W, 3) in [0, 1] and
ref.mp4:

  ids                   the prompt's Qwen token ids (template included)
  text_bf16, text_f32   the prompt states (valid tokens), encoder at BF16 / F32
  text2, glyph_ids      the ByT5 states of the quoted text, and their ids
  image_bf16/_f32       SigLIP states of the first frame (image to video)
  image_latent          its VAE latent, scaled (1, 32, 1, h, w)
  noise                 the seeded initial latents (BF16-rounded)
  step<i>               the BF16 run's latents after step i
  f32_step<i>           x_i + dt·v_f32(x_i): F32 teacher-forced steps
  latents, latents_f32  the BF16 and F32 runs' final latents
"""
import gc
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

from diffusers import (AutoencoderKLHunyuanVideo15, FlowMatchEulerDiscreteScheduler, HunyuanVideo15ImageToVideoPipeline,
                       HunyuanVideo15Pipeline, HunyuanVideo15Transformer3DModel)
from diffusers.utils import export_to_video, load_image
from transformers import ByT5Tokenizer, Qwen2_5_VLTextModel, Qwen2TokenizerFast, T5EncoderModel

repo, out = sys.argv[1], sys.argv[2]
image_path = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else ""
steps = int(sys.argv[4]) if len(sys.argv) > 4 else (12 if image_path else 30)
frames = int(sys.argv[5]) if len(sys.argv) > 5 else 33
vae_dir = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "-" else os.path.join(repo, "vae")
text_dir = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] != "-" else repo
os.makedirs(out, exist_ok=True)
dev, bf = os.environ.get("HV15_DEVICE", "cuda"), torch.bfloat16
seed = 0
if image_path:
    # The image: e.g. the text-to-video run's first frame (frame0.png).
    prompt = ("The camera keeps pushing in toward the glowing neon sign above the noodle shop while rain falls "
              "and people with umbrellas walk past.")
else:
    prompt = ('A neon sign that reads "OPEN" glows above a small noodle shop on a rainy street at night; '
              "people with umbrellas walk past and the camera slowly pushes in.")
F32_STEPS = sorted({0, steps // 4, steps // 2, (3 * steps) // 4, steps - 1})


def free():
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()


ref = {}
tok = Qwen2TokenizerFast.from_pretrained(os.path.join(text_dir, "tokenizer"))
tok2 = ByT5Tokenizer.from_pretrained(os.path.join(text_dir, "tokenizer_2"))
sched = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(repo, "scheduler"))
tr_cfg = HunyuanVideo15Transformer3DModel.load_config(os.path.join(repo, "transformer"))


@torch.no_grad()
def encode(dtype):
    enc = Qwen2_5_VLTextModel.from_pretrained(os.path.join(text_dir, "text_encoder"), torch_dtype=dtype).to(dev).eval()
    enc2 = T5EncoderModel.from_pretrained(os.path.join(text_dir, "text_encoder_2"), torch_dtype=dtype).to(dev).eval()
    pe, pm = HunyuanVideo15Pipeline._get_mllm_prompt_embeds(enc, tok, prompt, dev, 1000, crop_start=108)
    pe2, pm2 = HunyuanVideo15Pipeline._get_byt5_prompt_embeds(tok2, enc2, prompt, dev, 256)
    del enc, enc2
    free()
    return pe, pm, pe2, pm2


pe32, pm32, pe2_32, pm2_32 = encode(torch.float32)
pe, pm, pe2, pm2 = encode(bf)
n, n2 = int(pm.sum()), int(pm2.sum())
ref["text_f32"], ref["text_bf16"] = pe32[:, :n].float().cpu(), pe[:, :n].float().cpu()
if n2:
    ref["text2"] = pe2[:, :n2].float().cpu()
    ref["text2_f32"] = pe2_32[:, :n2].float().cpu()
    from diffusers.pipelines.hunyuan_video1_5.pipeline_hunyuan_video1_5 import extract_glyph_texts
    ref["glyph_ids"] = tok2(extract_glyph_texts(prompt), max_length=256, truncation=True,
                            add_special_tokens=True, return_tensors="pt").input_ids[0].float()
from diffusers.pipelines.hunyuan_video1_5.pipeline_hunyuan_video1_5 import format_text_input
msgs = format_text_input([prompt], HunyuanVideo15Pipeline._get_mllm_prompt_embeds.__defaults__[2])
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                              return_tensors="pt").input_ids[0]
ref["ids"] = ids.float()  # ids < 2^24: exact in F32
d = (pe[:, :n].float() - pe32[:, :n].float()).norm() / pe32[:, :n].float().norm()
print(f"prompt: {len(ids)} ids, {n} states kept, BF16 {d:.4g} from F32; glyph tokens {n2}", flush=True)

# Size, image conditioning.
vae32 = AutoencoderKLHunyuanVideo15.from_pretrained(vae_dir, torch_dtype=torch.float32).to(dev).eval()
vae32.enable_tiling()
T = (frames - 1) // 4 + 1
if image_path:
    from diffusers.pipelines.hunyuan_video1_5.image_processor import HunyuanVideo15ImageProcessor
    from transformers import SiglipImageProcessor, SiglipVisionModel
    img = load_image(image_path).convert("RGB")
    vp = HunyuanVideo15ImageProcessor(vae_scale_factor=16, do_resize=False, do_convert_rgb=True)
    H, W = vp.calculate_default_height_width(height=img.size[1], width=img.size[0], target_size=tr_cfg["target_size"])
    img = vp.resize(img, height=H, width=W, resize_mode="crop")
    fe = SiglipImageProcessor.from_pretrained(os.path.join(repo, "feature_extractor"))
    embs = {}
    for name, dtype in [("f32", torch.float32), ("bf16", bf)]:
        ie = SiglipVisionModel.from_pretrained(os.path.join(repo, "image_encoder"), torch_dtype=dtype).to(dev).eval()
        with torch.no_grad():
            embs[name] = HunyuanVideo15ImageToVideoPipeline._get_image_embeds(ie, fe, img, dev)
        del ie
        free()
    ref["image_bf16"], ref["image_f32"] = embs["bf16"].float().cpu(), embs["f32"].float().cpu()
    vae16 = AutoencoderKLHunyuanVideo15.from_pretrained(vae_dir, torch_dtype=bf).to(dev).eval()
    vae16.enable_tiling()
    with torch.no_grad():
        il = HunyuanVideo15ImageToVideoPipeline._get_image_latents(vae16, vp, img, H, W, dev)
        il32 = HunyuanVideo15ImageToVideoPipeline._get_image_latents(vae32, vp, img, H, W, dev)
    del vae16
    free()
    ref["image_latent"], ref["image_latent_f32"] = il.float().cpu(), il32.float().cpu()
    img.save(os.path.join(out, "first_frame.png"))
else:
    H, W = (int(v) for v in os.environ.get("HV15_SIZE", "480x848").split("x"))  # the pipeline's 16:9 480p bucket
vae32.to("cpu")  # back for the decode: room for the F32 transformer
free()
h, w = H // 16, W // 16
gen = torch.Generator("cpu").manual_seed(seed)
noise = torch.randn((1, vae32.config.latent_channels, T, h, w), generator=gen, dtype=torch.float32).to(bf)
ref["noise"] = noise.float()


def cond_inputs(dtype, il):
    c = torch.zeros(1, vae32.config.latent_channels, T, h, w, dtype=dtype, device=dev)
    m = torch.zeros(1, 1, T, h, w, dtype=dtype, device=dev)
    if il is not None:
        c[:, :, :1] = il.to(dtype)
        m[:, :, 0] = 1
    return c, m


sched.set_timesteps(sigmas=np.linspace(1.0, 0.0, steps + 1)[:-1], device=dev)
timesteps = sched.timesteps.clone()
sigmas = sched.sigmas.clone()


@torch.no_grad()
def call(tr, x, i, dtype, text, mask, text2, mask2, image, il):
    c, m = cond_inputs(dtype, il)
    inp = torch.cat([x.to(dtype), c, m], dim=1)
    t = timesteps[i]
    r = None
    if tr.config.use_meanflow:
        r = (timesteps[i + 1] if i + 1 < len(timesteps) else torch.tensor(0.0, device=dev)).expand(1).to(dtype)
    return tr(hidden_states=inp, image_embeds=image, timestep=t.expand(1).to(dtype), encoder_hidden_states=text,
              encoder_attention_mask=mask, encoder_hidden_states_2=text2, encoder_attention_mask_2=mask2, timestep_r=r,
              return_dict=False)[0]


def image_states(dtype):
    if image_path:
        return (embs["bf16"] if dtype == bf else embs["f32"]).to(dtype)
    return torch.zeros(1, 729, tr_cfg["image_embed_dim"], dtype=dtype, device=dev)


# The BF16 run (the pipeline's loop).
tr = HunyuanVideo15Transformer3DModel.from_pretrained(os.path.join(repo, "transformer"), torch_dtype=bf).to(dev).eval()
il16 = ref["image_latent"].to(dev) if image_path else None
lat = noise.to(dev)
traj = [lat.clone()]
import time
t0 = time.time()
for i in range(steps):
    v = call(tr, lat, i, bf, pe.to(bf), pm.to(bf), pe2.to(bf), pm2.to(bf), image_states(bf), il16)
    lat = sched.step(v, timesteps[i], lat, return_dict=False)[0]
    ref[f"step{i}"] = lat.float().cpu()
    traj.append(lat.clone())
    print(f"bf16 step {i + 1}/{steps} {time.time() - t0:.1f} s", flush=True)
ref["latents"] = lat.float().cpu()
peak = 0.0
if dev == "cuda":
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1e9
print(f"bf16 run: {(time.time() - t0) / steps:.2f} s a step, peak {peak:.1f} GB", flush=True)

# The same noise through pipe() itself: the loop above is the pipeline's.
sched2 = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(repo, "scheduler"))
from diffusers import ClassifierFreeGuidance
kw = dict(transformer=tr, vae=vae32, scheduler=sched2, text_encoder=None, tokenizer=tok, text_encoder_2=None,
          tokenizer_2=tok2, guider=ClassifierFreeGuidance(guidance_scale=1.0))
if image_path:
    pipe = HunyuanVideo15ImageToVideoPipeline(image_encoder=None, feature_extractor=None, **kw)
    pipe.encode_image = lambda image, batch_size, device, dtype: embs["bf16"].to(dtype)
    pipe.prepare_cond_latents_and_mask = lambda latents, image, batch_size, height, width, dtype, device: cond_inputs(dtype, il16)
    extra = dict(image=load_image(image_path).convert("RGB"))
else:
    pipe = HunyuanVideo15Pipeline(**kw)
    extra = dict(height=H, width=W)
with torch.no_grad():
    pl = pipe(prompt_embeds=pe.to(bf), prompt_embeds_mask=pm.to(bf), prompt_embeds_2=pe2.to(bf),
              prompt_embeds_mask_2=pm2.to(bf), num_frames=frames, num_inference_steps=steps, latents=noise.to(dev),
              output_type="latent", return_dict=False, **extra)[0]
dpl = (pl.float() - lat.float()).abs().max().item()
print(f"pipe() vs the loop: max |diff| {dpl:.3g}", flush=True)
del pipe, tr
free()

# F32 yardstick: teacher-forced steps and a whole run.
tr = HunyuanVideo15Transformer3DModel.from_pretrained(os.path.join(repo, "transformer"), torch_dtype=torch.float32).to(dev).eval()
img32 = image_states(torch.float32)
il32d = ref["image_latent_f32"].to(dev) if image_path else None
for i in F32_STEPS:
    x = traj[i].float()
    v = call(tr, x, i, torch.float32, pe32, pm32.float(), pe2_32, pm2_32.float(), img32, il32d)
    ref[f"f32_step{i}"] = (x + (sigmas[i + 1] - sigmas[i]) * v.float()).cpu()
    print(f"f32 teacher-forced step {i + 1}", flush=True)
lat32 = noise.float().to(dev)
t0 = time.time()
for i in range(steps):
    v = call(tr, lat32, i, torch.float32, pe32, pm32.float(), pe2_32, pm2_32.float(), img32, il32d)
    lat32 = lat32 + (sigmas[i + 1] - sigmas[i]) * v.float()
print(f"f32 run: {(time.time() - t0) / steps:.2f} s a step", flush=True)
ref["latents_f32"] = lat32.cpu()
d = (lat.float() - lat32).norm() / lat32.norm()
print(f"final latents: BF16 run {d:.4g} from the F32 run", flush=True)
del tr
free()

vae32.to(dev)
with torch.no_grad():
    vid = vae32.decode(lat.float() / vae32.config.scaling_factor, return_dict=False)[0]
vid = ((vid.float() + 1) / 2).clamp(0, 1)[0].permute(1, 2, 3, 0).cpu().numpy()  # (F, H, W, 3)
np.save(os.path.join(out, "frames.npy"), vid.astype(np.float32))
from PIL import Image
Image.fromarray((vid[0] * 255).round().astype(np.uint8)).save(os.path.join(out, "frame0.png"))

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
with open(os.path.join(out, "ref.json"), "w") as f:
    json.dump({"pipe": repo, "prompt": prompt, "image": image_path, "width": W, "height": H, "frames": frames,
               "steps": steps, "f32_steps": F32_STEPS, "text_tokens": n, "glyph_tokens": n2, "vae": vae_dir,
               "text": text_dir, "pipe_vs_loop": dpl}, f)
try:
    export_to_video(list(vid), os.path.join(out, "ref.mp4"), fps=24)
except ImportError as e:  # imageio-ffmpeg (or OpenCV) missing
    print("no ref.mp4:", str(e).strip().splitlines()[0])
print("done", vid.shape)
