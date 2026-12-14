#!/usr/bin/env python3
"""References for the tiny VAE (AutoencoderTiny, TAESD); diffusers 0.42, CPU,
F32. For models/sd_tiny_vae_test.go.

    python -I scripts/verify/ref_sd_taesd.py tiny <models/testdata>
    python -I scripts/verify/ref_sd_taesd.py real <repo> <frame.png> <out.safetensors>

tiny writes taesd-tiny/: a random AutoencoderTiny of two stages (the latents of
sd2-tiny-pipe, which ref_sd_restyle.py wrote) and ref.safetensors: an image, its
latents, the picture of other latents, and an image-to-image run of
sd2-tiny-pipe with it (48 x 32, 4 steps at strength 0.5, the noise given).
real records the encoder and decoder of a repo's weights on a frame.
"""
import os, sys
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
import diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img as m_i2i
from diffusers import AutoencoderTiny, StableDiffusionImg2ImgPipeline


def pixels(path):
    x = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).float() / 127.5 - 1
    return x.permute(2, 0, 1)[None].contiguous()


torch.set_grad_enabled(False)
if sys.argv[1] == "real":
    v = AutoencoderTiny.from_pretrained(sys.argv[2], torch_dtype=torch.float32).eval()
    x = pixels(sys.argv[3])
    z = v.encode(x).latents
    out = {"image": x, "latents": z, "decoded": v.decode(z).sample}
    save_file({k: t.contiguous() for k, t in out.items()}, sys.argv[4])
    print({k: (tuple(t.shape), round(t.min().item(), 3), round(t.max().item(), 3)) for k, t in out.items()})
    sys.exit()

td = sys.argv[2]
out = os.path.join(td, "taesd-tiny")
torch.manual_seed(31)
v = AutoencoderTiny(encoder_block_out_channels=(8, 8), decoder_block_out_channels=(8, 8),
                    num_encoder_blocks=(1, 2), num_decoder_blocks=(2, 1)).eval()
v.save_pretrained(out)
x, z = torch.rand(1, 3, 32, 48) * 2 - 1, torch.randn(1, 4, 16, 24) * 2
ref = {"image": x, "latents": v.encode(x).latents, "z": z, "decoded": v.decode(z).sample}

p = StableDiffusionImg2ImgPipeline.from_pretrained(os.path.join(td, "sd2-tiny-pipe"), vae=v, safety_checker=None,
                                                   requires_safety_checker=False)
noise = torch.randn(1, 4, 16, 24)
m_i2i.randn_tensor = lambda *a, **k: noise.clone()
ref["noise"] = noise
ref["restyled"] = p(prompt="a red fox in the snow", image=Image.open(os.path.join(td, "sd-edit-init.png")).convert("RGB"),
                    strength=0.5, num_inference_steps=4, guidance_scale=0.0, output_type="pt").images
save_file({k: t.contiguous().float() for k, t in ref.items()}, os.path.join(out, "ref.safetensors"))
print({k: (tuple(t.shape), round(t.std().item(), 4)) for k, t in ref.items()})
