#!/usr/bin/env python3
"""Tiny LTX-2.5 diffusion decoder, tiled (diffusers 0.42.1, CPU, F32), for
TestLTX25DiffusionDecoderTiledMatchesDiffusers.

The tiny decoder ref_ltx25_decoder.py wrote (ltx25-tiny-pipe/
diffusion_decoder) with enable_tiling at sizes that cut latents (1, 8, 2,
3, 3) into 2 temporal tiles (the origin tile, the trailing one with the
ghost frames) x 3 rows x 2 columns (the last a merged remnant): tiles of
24 x 28 px x 6 frames, starts 16 / 20 px and 4 frames apart. Attention is
the dense NATTEN-rule mask of ref_ltx25_decoder.py (checked there against
diffusers' FlexAttention mask). The decoder's randn_tensor draws are
replaced by an integer hash of the flat index (the k-th draw: ((j + 1) *
2654435761 + (k + 1) * 97531) mod 2^32 over [-1.7, 1.7)), so the Go test
rebuilds them instead of storing them: one draw per tile for one x0 step,
one canvas for three steps.

    python -I scripts/verify/ref_ltx25_decoder_tiled.py <tiny diffusion_decoder dir> <out.safetensors>
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders import ltx2_diffusion_decoder as dd
from safetensors.torch import save_file

dec_dir, out_st = sys.argv[1:3]


def natten_start(i, n, kernel, dil, causal):
    g, ig = i % dil, i // dil
    if causal:
        s = max(ig - kernel + 1, 0)
        return g + s * dil, ig - s + 1, dil
    length_pdp = (n + dil - 1) // dil
    num_padded = length_pdp * dil - n
    length_pdp -= 1 if g >= dil - num_padded else 0
    ns = kernel // 2
    s = max(ig - ns, 0) + (length_pdp - ig - ns - 1 if ig + ns >= length_pdp else 0)
    return g + s * dil, kernel, dil


def na_mask(dims, kernel):
    T, H, W = dims
    N = T * H * W
    m = torch.zeros(N, N, dtype=torch.bool)
    axes = [[natten_start(i, n, kernel[a], 1, False) for i in range(n)] for a, n in enumerate(dims)]
    for t in range(T):
        for y in range(H):
            for x in range(W):
                qi = (t * H + y) * W + x
                (t0, tn, _), (y0, yn, _), (x0, xn, _) = axes[0][t], axes[1][y], axes[2][x]
                for it in range(tn):
                    for iy in range(yn):
                        m[qi, ((t0 + it) * H + y0 + iy) * W + x0:((t0 + it) * H + y0 + iy) * W + x0 + xn] = True
    return m


class DenseNA:
    def __call__(self, attn, hidden_states, block_mask=None):
        B, T, H, W, C = hidden_states.shape
        q, k, v = attn.project_qkv(hidden_states)
        NH, D = q.shape[-2], q.shape[-1]
        f = lambda x: x.reshape(B, T * H * W, NH, D).transpose(1, 2)
        o = F.scaled_dot_product_attention(f(q), f(k), f(v), attn_mask=na_mask((T, H, W), attn.kernel_size), scale=1.0)
        return attn.to_out[0](o.transpose(1, 2).reshape(B, T, H, W, C))


draws = [0]


def hash_noise(shape, generator=None, device=None, dtype=None, **kw):
    k = draws[0]
    draws[0] += 1
    n = int(np.prod(shape))
    j = np.arange(1, n + 1, dtype=np.uint64)
    u = (j * np.uint64(2654435761) + np.uint64((k + 1) * 97531)) & np.uint64(0xFFFFFFFF)
    v = (u.astype(np.float64) / 4294967296 * 3.4 - 1.7).astype(np.float32)
    return torch.from_numpy(v.reshape(shape)).to(dtype or torch.float32)


dd.randn_tensor = hash_noise
dec = dd.LTX2VideoDiffusionDecoderModel.from_pretrained(dec_dir).eval()
for m in dec.modules():
    if isinstance(m, dd.LTX2VideoVaeNeighborhoodAttention):
        m.set_processor(DenseNA())
torch.manual_seed(1)
z = torch.randn(1, 8, 2, 3, 3)
dec.enable_tiling(tile_sample_min_height=24, tile_sample_min_width=28, tile_sample_min_num_frames=6,
                  tile_sample_stride_height=16, tile_sample_stride_width=20, tile_sample_stride_num_frames=4)
out = {"z": z}
with torch.no_grad():
    for steps in (1, 3):
        draws[0] = 0
        out[f"tiled{steps}"] = dec.decode(z, num_inference_steps=steps, return_dict=False)[0].contiguous()
        print(f"{steps} steps: {draws[0]} draws, video {tuple(out[f'tiled{steps}'].shape)}")
        assert draws[0] == (12 if steps == 1 else 1), draws[0]
    dec.disable_tiling()
    draws[0] = 0
    untiled = dec.decode(z, num_inference_steps=3, return_dict=False)[0]
    print("tiled vs untiled (3 steps, same canvas): max diff", (untiled - out["tiled3"]).abs().max().item())
save_file(out, out_st)
