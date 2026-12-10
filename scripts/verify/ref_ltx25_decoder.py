#!/usr/bin/env python3
"""Tiny LTX-2.5 diffusion decoder and NATTEN reference (diffusers 0.42.1,
CPU, F32) for diffusion/ltx25_decoder_test.go.

Neighbourhood attention: NATTEN (na3d) itself has no CPU build, so the
reference is NATTEN's window rule written out per axis (its C++
get_window_start / causal window: centred, shifted inward at the borders,
inside the query's dilation residue class; causal = the query and up to
K-1 before it) as a dense mask, then softmax attention. For the decoder's
case (no dilation, not causal) the mask is checked against diffusers' own
_neighborhood_block_mask (the FlexAttention stand-in for na3d). The
decoder outputs come from the dense-mask processor, checked against
diffusers' default FlexAttention processor (to 1e-5) where FlexAttention
runs on this CPU. Non-causal kernels are odd (NATTEN's rule).

The decoder (LTX2VideoDiffusionDecoderModel) is shrunk: latent 8 channels,
stage widths 64 32 32 32 | 16 (head 16, so the RoPE has a time part),
kernels (3,3,3) and a (3,5,5) stage 5, LTX-2.5's upsample strides, patch 2
(16x spatial, 8x temporal).

    python scripts/verify/ref_ltx25_decoder.py <out decoder dir> <out.safetensors>
"""
import os, shutil, sys

import torch
import torch.nn.functional as F
from diffusers.models.autoencoders import ltx2_diffusion_decoder as dd
from safetensors.torch import save_file

out_dir, out_st = sys.argv[1:3]
torch.manual_seed(0)


def natten_start(i, n, kernel, dil, causal):
    """NATTEN's window along one axis: (start, count, stride)."""
    g, ig = i % dil, i // dil
    if causal:
        s = max(ig - kernel + 1, 0)
        return g + s * dil, ig - s + 1, dil
    # get_window_start: the residue class holds ceil((n - g) / dil) positions.
    length_pdp = (n + dil - 1) // dil
    num_padded = length_pdp * dil - n
    length_pdp -= 1 if g >= dil - num_padded else 0
    ns = kernel // 2
    s = max(ig - ns, 0) + (length_pdp - ig - ns - 1 if ig + ns >= length_pdp else 0)
    return g + s * dil, kernel, dil


def na_mask(dims, kernel, dil, causal):
    T, H, W = dims
    N = T * H * W
    m = torch.zeros(N, N, dtype=torch.bool)
    axes = []
    for a, n in enumerate(dims):
        axes.append([natten_start(i, n, kernel[a], dil[a], causal[a]) for i in range(n)])
    for t in range(T):
        for y in range(H):
            for x in range(W):
                qi = (t * H + y) * W + x
                (t0, tn, ts), (y0, yn, ys), (x0, xn, xs) = axes[0][t], axes[1][y], axes[2][x]
                for it in range(tn):
                    for iy in range(yn):
                        for ix in range(xn):
                            m[qi, ((t0 + it * ts) * H + y0 + iy * ys) * W + x0 + ix * xs] = True
    return m


def na_ref(q, k, v, kernel, dil=(1, 1, 1), causal=(False, False, False), scale=None):
    B, T, H, W, NH, D = q.shape
    m = na_mask((T, H, W), kernel, dil, causal)
    f = lambda x: x.reshape(B, T * H * W, NH, D).transpose(1, 2)
    o = F.scaled_dot_product_attention(f(q), f(k), f(v), attn_mask=m, scale=scale)
    return o.transpose(1, 2).reshape(B, T, H, W, NH, D)


# diffusers' FlexAttention mask for na3d, captured from _neighborhood_block_mask.
captured = {}
import torch.nn.attention.flex_attention as fa
_cbm = fa.create_block_mask
fa.create_block_mask = lambda mask_mod, **kw: captured.setdefault("mod", mask_mod)
dd._neighborhood_block_mask(4, 6, 7, (3, 5, 5), "cpu")
fa.create_block_mask = _cbm
qi = torch.arange(4 * 6 * 7)
flex = captured["mod"](None, None, qi[:, None], qi[None, :])
assert torch.equal(flex, na_mask((4, 6, 7), (3, 5, 5), (1, 1, 1), (False,) * 3)), "NATTEN rule != diffusers' mask"

tensors = {}
cases = [((4, 6, 7), (3, 5, 5), (1, 1, 1), (False, False, False)),
         ((5, 7, 8), (3, 3, 3), (1, 2, 2), (False, False, False)),
         ((6, 5, 9), (3, 3, 3), (2, 1, 3), (True, False, False)),
         ((5, 6, 7), (2, 3, 5), (1, 2, 1), (True, False, False))]
for c, (dims, kernel, dil, causal) in enumerate(cases):
    q, k, v = (torch.randn(1, *dims, 2, 8) for _ in range(3))
    o = na_ref(q, k, v, kernel, dil, causal)
    tensors.update({f"na{c}.q": q, f"na{c}.k": k, f"na{c}.v": v, f"na{c}.out": o,
                    f"na{c}.opts": torch.tensor([*kernel, *dil, *map(int, causal)], dtype=torch.int32)})


class DenseNA:
    """The decoder's attention with the dense NATTEN mask (diffusers' processor contract)."""

    def __call__(self, attn, hidden_states, block_mask=None):
        B, T, H, W, C = hidden_states.shape
        q, k, v = attn.project_qkv(hidden_states)
        o = na_ref(q, k, v, attn.kernel_size, scale=1.0)
        return attn.to_out[0](o.reshape(B, T, H, W, C))


cfg = dict(out_channels=3, latent_channels=8, patch_size=2, scaling_factor=1.0, decoder_head_dim=16,
           decoder_stage_channels=(64, 32, 32, 32, 16), decoder_stage_depths=(1, 2, 1, 1, 2),
           decoder_stage_kernels=((3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3)),
           decoder_upsample_strides=((1, 2, 2), (2, 1, 1), (2, 2, 2), (2, 2, 2)),
           decoder_upsample_channel_reductions=(2, 1, 1, 2), decoder_stage5_kernel=(3, 5, 5), decoder_t_emb_dim=24,
           decoder_timestep_scale_multiplier=1000.0, decoder_model_output_type="x0", decoder_num_inference_steps=1,
           spatial_compression_ratio=16, temporal_compression_ratio=8)
dec = dd.LTX2VideoDiffusionDecoderModel(**cfg).eval()
with torch.no_grad():
    for n, p in dec.named_parameters():
        if "scale_shift_table" in n:
            p.normal_(0, 0.5)
        elif n.endswith("norm1.weight") or n.endswith("norm2.weight") or "norm_" in n:
            p.copy_(1 + 0.3 * torch.randn_like(p))
        else:
            p.normal_(0, 0.3 / max(1, p.shape[-1] ** 0.5) * 3 if p.ndim > 1 else 0.2)
    dec.latents_mean.copy_(torch.randn(8) * 0.3)
    dec.latents_std.copy_(torch.rand(8) + 0.5)

z = torch.randn(1, 8, 2, 3, 3)
d3 = dec.decoder
with torch.no_grad():
    ctx = d3.forward_stage_4(d3.forward_stages_1_to_3(z))
    shape = (1, 3, ctx.shape[1], ctx.shape[2] * 2, ctx.shape[3] * 2)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(7))
    flex_ok = True
    try:
        one_flex = d3.denoise(ctx, noise.clone(), 1)
    except Exception as e:  # FlexAttention needs a compiler on some CPUs
        print("flex attention unavailable on this CPU:", type(e).__name__)
        flex_ok = False
    for m in dec.modules():
        if isinstance(m, dd.LTX2VideoVaeNeighborhoodAttention):
            m.set_processor(DenseNA())
    ctx = d3.forward_stage_4(d3.forward_stages_1_to_3(z))
    one = d3.denoise(ctx, noise.clone(), 1)
    three = d3.denoise(ctx, noise.clone(), 3)
    if flex_ok:
        print("flex vs dense max diff", (one_flex - one).abs().max().item())
        assert torch.allclose(one_flex, one, atol=1e-5)
print("context", tuple(ctx.shape), "video", tuple(one.shape))
tensors.update({"z": z, "noise": noise, "context": ctx.contiguous(), "decode1": one, "decode3": three})
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
dec.save_pretrained(out_dir, safe_serialization=True)
save_file({k: v.contiguous() for k, v in tensors.items()}, out_st)
