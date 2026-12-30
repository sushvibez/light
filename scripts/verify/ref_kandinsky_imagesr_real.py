#!/usr/bin/env python3
"""Kandinsky ImageSR 2.0 (kandinsky-image-sr's KandinskyImageSRPipeline) on
the released bundle, for diffusion/kandinsky_imagesr_real_test.go.

For each case (image, factor) it saves, at the release's precision (BF16
transformer and VAE, as from_pretrained(dtype=bfloat16)):
  out_<c>        the whole pipeline's output (1, 3, fH, fW) in [0, 1]
  tile_<c>       the first tile's pixels (bicubic-resized, clamped)
  lq_<c>         its scaled latent (VAE encode, mode)
  pred_<c>       the corrected latent z - t·v
  dec_<c>        pred decoded to [0, 1]
and an F32 yardstick (the transformer's own blocks run in F32 without the
bundle's BF16-autocast guard, the VAE in F32): out32_, lq32_, pred32_ (from
the BF16 lq, to compare transformers alone), dec32_ (from the BF16 pred).
ref.json lists the cases with their timesteps, the warm BF16 pipeline time
per case and its peak allocated memory.

    python ref_kandinsky_imagesr_real.py <bundle dir> <out dir> <image:factor>...
"""
import gc, json, os, sys, time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from diffusers.models.transformers.transformer_kandinsky import fractal_flatten, fractal_unflatten
from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.image_processor import image_to_tensor
from kandinsky_image_sr.tiling import pad_to_min_tile

bundle, out = sys.argv[1], sys.argv[2]
cases = [(a.rsplit(":", 1)[0], int(a.rsplit(":", 1)[1])) for a in sys.argv[3:]]
os.makedirs(out, exist_ok=True)
dev = torch.device("cuda")
refs, meta = {}, {"cases": []}


def first_tile(img, f, ts):
    lq_tile = ts // f
    tile = pad_to_min_tile(img, lq_tile)[0][:, :, :lq_tile, :lq_tile]
    if f != 1:
        tile = F.interpolate(tile, size=(ts, ts), mode="bicubic", align_corners=False)
    return tile.clamp(0, 1)


def run_cases(pipe, suffix, timed):
    for path, f in cases:
        name = f"{os.path.splitext(os.path.basename(path))[0]}_x{f}"
        img = image_to_tensor(path)
        t = pipe.default_timestep(f)
        ts = pipe.config.tile_size
        with torch.no_grad():
            if timed:
                pipe(img, upscale_factor=f, output_type="pt")  # warm-up
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(2):
                    t0 = time.time()
                    o = pipe(img, upscale_factor=f, output_type="pt").images
                    torch.cuda.synchronize()
                    times.append(time.time() - t0)
                meta["cases"].append({"name": name, "image": os.path.basename(path), "factor": f, "t": t,
                                      "seconds": min(times), "peak_gb": torch.cuda.max_memory_allocated() / 1e9})
            else:
                o = pipe(img, upscale_factor=f, output_type="pt").images
            refs[f"out{suffix}_{name}"] = o.float().cpu()
            tile = first_tile(img, f, ts)
            if suffix == "":
                refs[f"tile_{name}"] = tile
            lq = pipe._encode(tile, dev)
            refs[f"lq{suffix}_{name}"] = lq.float().cpu()
            src_lq = refs[f"lq_{name}"].to(dev)
            idx = pipe.transformer._timestep_indices(torch.tensor([t * 1000.0], device=dev))
            pred = pipe._predict_latents(src_lq, t, dev, idx)
            refs[f"pred{suffix}_{name}"] = pred.float().cpu()
            dec = pipe._decode(refs[f"pred_{name}"].to(dev))
            refs[f"dec{suffix}_{name}"] = dec.float().cpu()
            print(name, suffix or "bf16", "done", flush=True)


# 1. The release: BF16.
pipe = KandinskyImageSRPipeline.from_pretrained(bundle, dtype=torch.bfloat16).to(dev)
meta["load_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
run_cases(pipe, "", True)
del pipe
gc.collect()
torch.cuda.empty_cache()

# 2. F32 yardstick (no TF32 convolutions either).
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
pipe = KandinskyImageSRPipeline.from_pretrained(bundle, dtype=torch.float32).to(dev)
tr = pipe.transformer


def f32_forward(hidden_states, encoder_hidden_states, timestep, pooled_projections, visual_rope_pos, text_rope_pos,
                scale_factor=(1.0, 1.0, 1.0), sparse_params=None, return_dict=True, baked_timestep_indices=None):
    idx = tr._timestep_indices(timestep) if baked_timestep_indices is None else baked_timestep_indices
    x = hidden_states.float()
    ve = tr.visual_embeddings(x)
    shape = ve.shape[:-1]
    rope = tr.visual_rope_embeddings(shape, visual_rope_pos, scale_factor)
    ve, rope = fractal_flatten(ve, rope, shape, block_mask=False)
    temb = tr.time_embed_table.index_select(0, idx)
    for b in tr.visual_transformer_blocks:
        ve = b(ve, temb, rope, None, idx)
    ve = fractal_unflatten(ve, shape, block_mask=False)
    return (tr.out_layer(ve, None, temb),)


tr.forward = f32_forward
run_cases(pipe, "32", False)

save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"), indent=1)
print(json.dumps(meta, indent=1))
