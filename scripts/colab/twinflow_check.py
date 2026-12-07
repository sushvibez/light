#!/usr/bin/env python3
"""TwinFlow-Qwen-Image real-weight reference (GPU) for
diffusion/twinflow_real_test.go.

    python twinflow_check.py <TwinFlow checkout> <pipeline dir> <out_dir>

TwinFlow's QwenImageTransformer2DModelWrapper, GenTransformer and
UnifiedSampler on the real checkpoint with its BF16 weights widened to F32
(as Light computes: BF16 storage, F32 arithmetic): the text encoder runs
first and is freed, then the transformer goes to the GPU. 768 x 768, the
repo's 2-step config, seed 42. <out_dir>/ref.json holds the settings,
ref.safetensors the noise, each step's fresh noise and model output, the
prompt states and the final image in [0, 1].
"""
import gc, json, os, sys
from functools import partial

import torch
from safetensors.torch import save_file

src, md, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, src)
from diffusers import QwenImagePipeline  # noqa: E402
from diffusers_patch.qwen_image.modeling_qwen_image import GenTransformer  # noqa: E402
from diffusers_patch.qwen_image.transformer_qwenimage import QwenImageTransformer2DModelWrapper  # noqa: E402
import unified_sampler as us  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
prompt = "a lighthouse on a rocky cliff at dusk, waves below, a wooden sign reading TWIN FLOW, photograph"
H = W = 768
seed = 42
tr = QwenImageTransformer2DModelWrapper.from_pretrained(md, subfolder="transformer", torch_dtype=torch.bfloat16)
pipe = QwenImagePipeline.from_pretrained(md, torch_dtype=torch.bfloat16, transformer=tr)
pipe.text_encoder.to("cuda", torch.float32)
with torch.no_grad():
    emb, mask = pipe.encode_prompt(prompt, device="cuda", max_sequence_length=1024)
if mask is None:
    mask = torch.ones(emb.shape[:2], dtype=torch.long, device="cuda")
emb, mask = emb.float(), mask.float()
pipe.text_encoder.to("cpu")
pipe.text_encoder = None
gc.collect()
torch.cuda.empty_cache()
tr.to("cuda", torch.float32).eval()
gen = GenTransformer(tr, pipe.vae_scale_factor, True)
draws, outs = [], []
_randn = torch.randn


def randn_rec(*a, **k):
    x = _randn(*a, **k)
    if "generator" not in k:
        draws.append(x.detach().float().cpu().clone())
    return x


us.torch.randn = randn_rec
torch.randn = randn_rec


def model_fn(x_t, t, c, tt=None):
    o = gen(x_t, t, c, tt)
    outs.append(o.detach().float().cpu().clone())
    return o


noise = _randn([1, 16, H // 8, W // 8], dtype=torch.float32, generator=torch.Generator("cpu").manual_seed(seed))
torch.manual_seed(seed)
cfg = dict(sampling_steps=2, stochast_ratio=1.0, extrapol_ratio=0.0, sampling_order=1,
           time_dist_ctrl=[1.0, 1.0, 1.0], rfba_gap_steps=[0.001, 0.6])
with torch.no_grad():
    traj = us.UnifiedSampler().sampling_loop(noise.cuda(), model_fn, c=[emb, mask], **cfg)
    lat = traj[-1].cuda().float()
    del gen, tr
    pipe.transformer = None
    gc.collect()
    torch.cuda.empty_cache()
    vae = pipe.vae.to("cuda", torch.float32)
    x = lat.unsqueeze(2)
    mean = torch.tensor(vae.config.latents_mean).view(1, 16, 1, 1, 1).to(x)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, 16, 1, 1, 1).to(x)
    img = vae.decode(x / std + mean, return_dict=False)[0][:, :, 0]
ids = pipe.tokenizer(pipe.prompt_template_encode.format(prompt))["input_ids"]
json.dump({"prompt": prompt, "width": W, "height": H, "steps": 2, "gap": [0.001, 0.6], "seed": seed, "ids": ids},
          open(os.path.join(out, "ref.json"), "w"))
t = {"noise": noise.contiguous(), "embeds": emb[0].cpu().contiguous(),
     "image": ((img[0] + 1) / 2).clamp(0, 1).float().cpu().contiguous()}
for i, d in enumerate(draws):
    t["draw%d" % i] = d.contiguous()
for i, o in enumerate(outs):
    t["out%d" % i] = o.contiguous()
save_file(t, os.path.join(out, "ref.safetensors"))
print("embeds", tuple(emb.shape), "draws", len(draws), "outs", len(outs), "image", tuple(img.shape), "ok")
