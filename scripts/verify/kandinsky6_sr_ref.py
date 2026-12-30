"""Shared by the Kandinsky 6.0 VSR reference scripts.

Kandinsky6SRAttnProcessor hands NABLA's BlockMask (full blocks, no mask_mod)
to flex attention. Run eagerly, flex attention ignores such a mask and
computes dense attention; compiled (as the release's model card requires),
each query block attends to every token of its kept key blocks and nothing
else. use_sparse_attention() swaps the processor's dispatch for that
compiled behaviour, written as SDPA with the block mask expanded to tokens
(in query chunks, to bound the mask's memory).
"""
import torch
import torch.nn.functional as F

import diffusers.models.transformers.transformer_kandinsky6_sr as trmod

CHUNK_BLOCKS = 16


def sparse_dispatch(query, key, value, attn_mask=None, backend=None, parallel_config=None):
    bs = attn_mask.BLOCK_SIZE[0] if isinstance(attn_mask.BLOCK_SIZE, tuple) else attn_mask.BLOCK_SIZE
    m = attn_mask.to_dense().bool()  # (B, heads, query blocks, key blocks)
    q, k, v = (x.transpose(1, 2) for x in (query, key, value))
    if m.all():
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
    outs = []
    for r0 in range(0, m.shape[2], CHUNK_BLOCKS):
        mc = m[:, :, r0:r0 + CHUNK_BLOCKS].repeat_interleave(bs, -2).repeat_interleave(bs, -1)
        outs.append(F.scaled_dot_product_attention(q[:, :, r0 * bs:(r0 + mc.shape[2] // bs) * bs], k, v, attn_mask=mc))
    return torch.cat(outs, 2).transpose(1, 2)


def use_sparse_attention():
    trmod.dispatch_attention_fn = sparse_dispatch
