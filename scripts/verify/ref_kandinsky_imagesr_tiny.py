#!/usr/bin/env python3
"""Tiny random Kandinsky ImageSR 2.0 bundles (kandinsky-image-sr 1.2,
diffusers 0.42) and their outputs, F32 on the CPU, for
models/kandinsky_imagesr_test.go and diffusion/kandinsky_imagesr_test.go.

models/testdata/kandinsky-imagesr-tiny: the baked transformer as released
(baked_visual_modulation) and an unbaked one, each run at two baked
timesteps. diffusion/testdata/kandinsky-imagesr-tiny-pipe: an unbaked
transformer with a tiny FLUX-style AutoencoderKL as a whole pipeline (the
baked bundle insists on BF16 autocast), x1, x2 and x4 on a 40 x 52 image, so
padding, several tiles and their Hann blending are covered.

    python scripts/verify/ref_kandinsky_imagesr_tiny.py [kandinsky-image-sr/src]
"""
import json, os, sys

if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKL
from diffusers.models.transformers.transformer_kandinsky import fractal_flatten, fractal_unflatten
from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel, KandinskyImageSRPipeline
from kandinsky_image_sr.tiling import pad_to_min_tile

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
STEPS = [0.05, 0.15, 0.244]
LAT = 8  # baked latent size: 64-pixel tiles


def tiny(baked):
    m = KandinskyImageSRBakedTransformer3DModel(
        in_visual_dim=4, out_visual_dim=4, time_dim=12, patch_size=(1, 2, 2), model_dim=16, ff_dim=32,
        num_visual_blocks=2, axes_dims=(2, 2, 4), baked_timesteps=STEPS, baked_latent_size=LAT,
        baked_visual_modulation=baked).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
        for name, b in m.named_buffers():
            if b is not None and b.is_floating_point() and "args" not in name:
                b.copy_((torch.randn_like(b.float()) * 0.3).to(b.dtype))
    return m


def forward(m, x, ti):
    # The module's own forward without its BF16-autocast guard: F32 here.
    idx = torch.tensor([ti])
    ve = m.visual_embeddings(x)
    shape = ve.shape[:-1]
    pos = (torch.arange(shape[1]), torch.arange(shape[2]), torch.arange(shape[3]))
    rope = m.visual_rope_embeddings(shape, pos, (1.0, 1.0, 1.0))
    ve, rope = fractal_flatten(ve, rope, shape, block_mask=False)
    temb = m.time_embed_table.index_select(0, idx)
    for b in m.visual_transformer_blocks:
        ve = b(ve, temb, rope, None, idx)
    ve = fractal_unflatten(ve, shape, block_mask=False)
    return m.out_layer(ve, None, temb)


torch.manual_seed(0)
out = os.path.join(root, "models", "testdata", "kandinsky-imagesr-tiny")
refs = {"latent": torch.randn(1, 1, LAT, LAT, 4)}
with torch.no_grad():
    for name, baked in (("baked", True), ("unbaked", False)):
        m = tiny(baked)
        m.save_pretrained(os.path.join(out, name), safe_serialization=True)
        for ti in (0, 2):
            refs[f"{name}_t{ti}"] = forward(m, refs["latent"], ti)
save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))

# Whole pipeline.
pipe_dir = os.path.join(root, "diffusion", "testdata", "kandinsky-imagesr-tiny-pipe")
tr = tiny(False)
vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 4,
                    up_block_types=["UpDecoderBlock2D"] * 4, block_out_channels=[32, 32, 32, 32], layers_per_block=1,
                    latent_channels=4, norm_num_groups=32, sample_size=64, scaling_factor=0.3611, shift_factor=0.1159,
                    use_quant_conv=False, use_post_quant_conv=False, mid_block_add_attention=True).float().eval()
with torch.no_grad():
    for p in vae.parameters():
        p.add_(torch.randn_like(p) * 0.02)
pipe = KandinskyImageSRPipeline(tr, vae, upscale_factors=[1, 2, 4],
                                one_step_t_by_factor={"1": 0.05, "2": 0.15, "4": 0.244}, tile_size=LAT * 8)
pipe.save_pretrained(pipe_dir, safe_serialization=True)
g = torch.Generator().manual_seed(1)
img = torch.rand(1, 3, 40, 52, generator=g)
res = {"image": img}
with torch.no_grad():
    for f in (1, 2, 4):
        res[f"out_x{f}"] = pipe(img, upscale_factor=f, output_type="pt").images
        # The first tile's stages, for a closer look when the whole differs.
        lq_tile = LAT * 8 // f
        tile = pad_to_min_tile(img, lq_tile)[0][:, :, :lq_tile, :lq_tile]
        if f != 1:
            tile = torch.nn.functional.interpolate(tile, size=(LAT * 8, LAT * 8), mode="bicubic", align_corners=False)
        tile = tile.clamp(0, 1)
        lq = pipe._encode(tile, torch.device("cpu"))
        res[f"tile_x{f}"] = tile
        res[f"lq_x{f}"] = lq
        res[f"pred_x{f}"] = pipe._predict_latents(lq, pipe.default_timestep(f), torch.device("cpu"), None)
save_file({k: v.contiguous() for k, v in res.items()}, os.path.join(pipe_dir, "ref.safetensors"))
print({k: tuple(v.shape) for k, v in {**refs, **res}.items()})
