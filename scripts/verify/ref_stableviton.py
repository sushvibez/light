#!/usr/bin/env python3
"""Tiny-weight StableVITON reference (F32, CPU) for models/stableviton_test.go.

    python -I scripts/verify/ref_stableviton.py <StableVITON checkout> <out dir>

StableVITON (rlawjdghek/StableVITON, CC BY-NC-SA 4.0) is SD 1.5 with a
13-channel UNet input (the noisy latent, the agnostic person's latent, the
agnostic mask at latent size and the DensePose map's latent), a
ControlNet-like spatial encoder on the same input plus the garment's latent
(NoZeroConvControlNet: no zero convolutions on its outputs), and nine zero
cross-attention blocks in the UNet decoder that attend from the decoder
features to the encoder's features of the garment. The text context is a
CLIP image embedding of the garment (Paint-by-Example's mapper). Its
inference.py samples with PLMS (cldm/plms_hacked.py) from q_sample(person
latent, 999) at guidance 1.

This script builds the model from StableVITON's own classes with tiny
configs (model channels 32, VAE channels 32, a 2-layer CLIP vision tower of
width 64, a 2-layer mapper), random weights rounded to F16, and runs
inference.py's path for two cases: 5 PLMS steps at guidance 1 (every PLMS
order) and 2 steps at guidance 3 (the learnable unconditional vector). It
writes <out dir>/: model.safetensors (the checkpoint's ldm key names, F16),
person.png, agnostic.png, mask.png, densepose.png, garment.png,
ref.safetensors (F32) and cases.json.

Deviations from the original, all outside the model math:
- Missing packages (pytorch_lightning, omegaconf, cv2, skimage, cleanfid,
  diffusers, xformers) are stubbed; xformers' memory_efficient_attention is
  torch's scaled_dot_product_attention (the same softmax attention).
- StableVITON's __init__ hard-codes the SD 1.5 channels of its warp blocks
  (320 / 640 / 1280); a subclass maps them to the tiny channels with a
  property, leaving the code itself as it is.
- FrozenCLIPImageEmbedder is assembled from its parts (CLIPVisionModel,
  xf.LayerNorm, xf.Transformer) at tiny widths, and ControlLDM.apply_model
  runs on a stub holding the parts; its proj_out (1024 -> 768) applies only
  to 1024-wide embeddings, so the tiny embedding is projected beforehand.
- VAE encodings take the posterior mean (Light's choice) where
  get_first_stage_encoding samples.
- torchvision's resize runs with antialias=False, what the pinned
  torchvision 0.15 does for tensors.
"""
import json
import math
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

C = 32  # model channels
CTX = 32  # UNet context width
W, H = 64, 128  # image size
SCALE = 0.18215


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def install_stubs():
    stub("pytorch_lightning", LightningModule=nn.Module)
    stub("pytorch_lightning.utilities")
    stub("pytorch_lightning.utilities.distributed", rank_zero_only=lambda f: f)
    stub("pytorch_lightning.utilities.types", STEP_OUTPUT=object)
    for n in ("cv2", "skimage", "cleanfid", "cleanfid.fid", "diffusers", "diffusers.models"):
        stub(n)
    stub("skimage.metrics", structural_similarity=None)

    class ListConfig(list):
        pass

    stub("omegaconf", ListConfig=ListConfig)
    stub("omegaconf.listconfig", ListConfig=ListConfig)
    stub("eval_models", PerceptualLoss=None)
    stub("diffusers.models.autoencoder_kl", AutoencoderKLOutput=type("AutoencoderKLOutput", (), {}))
    stub("diffusers.models.vae", DecoderOutput=type("DecoderOutput", (), {}))

    def mea(q, k, v, attn_bias=None, op=None):
        return F.scaled_dot_product_attention(q, k, v)

    x = stub("xformers")
    x.ops = stub("xformers.ops", memory_efficient_attention=mea)


def randomize(m, gen):
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.ndim >= 2:
                fan_in = p[0].numel()
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(fan_in))
            elif name.endswith("weight"):  # norms
                p.copy_(1 + 0.2 * torch.randn(p.shape, generator=gen))
            else:
                p.copy_(0.05 * torch.randn(p.shape, generator=gen))
            p.copy_(p.half().float())


def blobs(gen, n, palette=None):
    """A smooth random RGB image (H, W, 3) uint8."""
    img = np.zeros((H, W, 3), np.float32)
    ys, xs = np.mgrid[0:H, 0:W]
    for _ in range(n):
        cy, cx = torch.rand(2, generator=gen).numpy() * [H, W]
        r = 8 + 20 * float(torch.rand(1, generator=gen))
        col = torch.rand(3, generator=gen).numpy() * 255
        w = np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * r * r))[..., None]
        img = img * (1 - w) + col * w
    return np.clip(img + 20, 0, 255).astype(np.uint8)


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    install_stubs()
    sys.path.insert(0, root)
    from cldm.warping_cldm_network import StableVITON, NoZeroConvControlNet
    from cldm.cldm import ControlLDM
    from cldm.plms_hacked import PLMSSampler
    from ldm.models.autoencoder import AutoencoderKL
    from ldm.modules.diffusionmodules.util import make_beta_schedule
    from ldm.modules.image_encoders.modules import FrozenCLIPImageEmbedder
    from ldm.modules.image_encoders import xf
    from torchvision.transforms.functional import resize
    import torchvision.transforms as T
    from transformers import CLIPVisionConfig, CLIPVisionModel

    mult = [1, 1, 1, 1]
    chans = {320: C * mult[0], 640: C * mult[1], 1280: C * mult[2]}

    def tiny_chs(attr):
        def get(self):
            return self.__dict__["_" + attr]

        def put(self, v):
            self.__dict__["_" + attr] = [chans[c] for c in v]

        return property(get, put)

    class TinyStableVITON(StableVITON):
        encode_output_chs = tiny_chs("encode_output_chs")
        encode_output_chs2 = tiny_chs("encode_output_chs2")

    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    common = dict(image_size=32, in_channels=13, model_channels=C, attention_resolutions=[4, 2, 1],
                  num_res_blocks=2, channel_mult=mult, num_heads=8, use_spatial_transformer=True,
                  transformer_depth=1, context_dim=CTX, use_checkpoint=False, legacy=False)
    unet = TinyStableVITON(out_channels=4, dim_head_denorm=1, **common).eval()
    control = NoZeroConvControlNet(hint_channels=3, use_VAEdownsample=True, cond_first_ch=4, **common).eval()
    vae = AutoencoderKL(ddconfig=dict(double_z=True, z_channels=4, resolution=H, in_channels=3, out_ch=3, ch=32,
                                      ch_mult=[1, 1, 1, 1], num_res_blocks=1, attn_resolutions=[], dropout=0.0),
                        lossconfig={"target": "torch.nn.Identity"}, embed_dim=4).eval()
    clip = CLIPVisionModel(CLIPVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                            num_attention_heads=1, image_size=224, patch_size=32,
                                            hidden_act="quick_gelu", layer_norm_eps=1e-5)).eval()
    emb = FrozenCLIPImageEmbedder.__new__(FrozenCLIPImageEmbedder)
    nn.Module.__init__(emb)
    emb.transformer = clip
    emb.final_ln = xf.LayerNorm(64)
    emb.mapper = xf.Transformer(1, 64, 2, 1)
    emb.eval()
    proj_out = nn.Linear(64, CTX)
    learnable = nn.Parameter(torch.randn((1, 1, CTX), generator=gen))
    for m in (unet, control, vae, emb, proj_out):
        randomize(m, gen)
    with torch.no_grad():
        learnable.copy_(learnable.half().float())

    # The checkpoint's key names (ControlLDM's state dict). transformers 5
    # leaves out CLIPVisionModel's "vision_model." the checkpoint (saved
    # with transformers 4) has.
    sd = {}
    for prefix, m in (("model.diffusion_model.", unet), ("control_model.", control), ("first_stage_model.", vae),
                      ("cond_stage_model.", emb), ("proj_out.", proj_out)):
        for k, v in m.state_dict().items():
            if k.startswith("transformer.") and not k.startswith("transformer.vision_model."):
                k = "transformer.vision_model." + k[len("transformer."):]
            if v.is_floating_point():
                sd[prefix + k] = v.detach().half().contiguous()
    sd["learnable_vector"] = learnable.detach().half().contiguous()
    save_file(sd, os.path.join(out, "model.safetensors"))

    # Inputs: a person, its agnostic version (the mask's pixels grey), the
    # mask (white: the garment's area), a DensePose-like map and a garment.
    person = blobs(gen, 12)
    mask = np.zeros((H, W), bool)
    mask[30:90, 12:52] = True
    mask[40:70, 6:58] = True
    agn = person.copy()
    agn[mask] = 128
    densepose = blobs(gen, 6)
    garment = blobs(gen, 8)
    Image.fromarray(person).save(os.path.join(out, "person.png"))
    Image.fromarray(agn).save(os.path.join(out, "agnostic.png"))
    Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(out, "mask.png"))
    Image.fromarray(densepose).save(os.path.join(out, "densepose.png"))
    Image.fromarray(garment).save(os.path.join(out, "garment.png"))

    # dataset.py's imread: [-1, 1] images; masks >= 128, inverted (1: keep).
    def img(a):
        return torch.from_numpy(a.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]

    x_person, x_agn, x_dp, x_cloth = img(person), img(agn), img(densepose), img(garment)
    agn_mask = torch.from_numpy(1 - mask.astype(np.float32))[None, None]

    def encode(x):
        return SCALE * vae.encode(x).mode()

    # DDPM's schedule (linear, 0.00085 .. 0.012).
    betas = make_beta_schedule("linear", 1000, linear_start=0.00085, linear_end=0.012)
    alphas_cumprod = np.cumprod(1.0 - betas, axis=0)
    alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
    f32 = lambda a: torch.tensor(a, dtype=torch.float32)

    class Stub:
        pass

    s = Stub()
    s.model = types.SimpleNamespace(diffusion_model=unet)
    s.proj_out = None
    s.always_learnable_param = False
    s.use_VAEDownsample = True
    s.img_H, s.img_W = H, W
    s.encode_first_stage = lambda x: vae.encode(x)
    s.get_first_stage_encoding = lambda post: SCALE * post.mode()
    s.control_model = control
    s.control_scales = [1.0] * 13
    s.use_attn_mask = False
    s.only_mid_control = False
    s.num_timesteps = 1000
    s.betas = f32(betas)
    s.alphas_cumprod = f32(alphas_cumprod)
    s.alphas_cumprod_prev = f32(alphas_cumprod_prev)
    s.device = torch.device("cpu")
    calls = []

    def apply_model(x, t, cond):
        e = ControlLDM.apply_model(s, x, t, cond)
        calls.append(e[0])
        return e

    s.apply_model = apply_model
    PLMSSampler.register_buffer = lambda self, name, attr: setattr(self, name, attr)
    sqrt_ac, sqrt_1m_ac = f32(np.sqrt(alphas_cumprod)), f32(np.sqrt(1.0 - alphas_cumprod))

    ref, cases = {}, {}
    with torch.no_grad():
        # get_input: the garment for CLIP (224 x 224, CLIP's normalisation),
        # the conditions' latents and the mask at latent size.
        xc = resize(x_cloth, (224, 224), antialias=False)
        xc = T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))((xc + 1) / 2)
        image_emb = emb.encode(xc)
        ctx = proj_out(image_emb)
        first_stage_cond = torch.cat([encode(x_agn), resize(agn_mask, (H // 8, W // 8), antialias=False),
                                      encode(x_dp)], dim=1)
        z = encode(x_person)

        ref["image_embed"] = image_emb
        ref["context"] = ctx
        ref["first_stage_cond"] = first_stage_cond
        ref["hint"] = encode(x_cloth)
        ref["person_latent"] = z
        for name, steps, guidance in (("a", 5, 1.0), ("b", 2, 3.0)):
            c = {"c_crossattn": [ctx], "c_concat": [x_cloth], "first_stage_cond": first_stage_cond}
            uc = {"c_crossattn": [learnable.repeat(1, 1, 1)], "c_concat": [x_cloth],
                  "first_stage_cond": first_stage_cond}
            noise = torch.randn(z.shape, generator=gen)
            x_t = sqrt_ac[999] * z + sqrt_1m_ac[999] * noise  # q_sample(z, 999)
            calls.clear()
            sampler = PLMSSampler(s)
            samples, _, _ = sampler.sample(steps, 1, (4, H // 8, W // 8), c, x_T=x_t, verbose=False, eta=0.0,
                                           unconditional_guidance_scale=guidance, unconditional_conditioning=uc)
            x = vae.decode(samples / SCALE)
            ref[name + "_noise"] = noise
            ref[name + "_xt"] = x_t
            ref[name + "_eps0"] = calls[0]  # the first (conditional) prediction
            ref[name + "_latent"] = samples
            ref[name + "_image"] = (x.clamp(-1, 1) + 1) / 2
            cases[name] = {"steps": steps, "guidance": guidance, "timesteps": sampler.ddim_timesteps.tolist()}
    save_file({k: v.float().contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump({"width": W, "height": H, "cases": cases}, f, indent=1)
    n = sum(v.numel() for v in sd.values())
    print(f"{n} parameters; wrote {out}")


if __name__ == "__main__":
    main()
