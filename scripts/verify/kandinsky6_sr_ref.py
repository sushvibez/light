"""Shared by the Kandinsky 6.0 VSR reference scripts.

Kandinsky6SRAttnProcessor hands NABLA's BlockMask (full blocks, no mask_mod)
to flex attention. Run eagerly, flex attention ignores such a mask and
computes dense attention; compiled (as the release's model card requires),
each query block attends to every token of its kept key blocks and nothing
else. use_sparse_attention() swaps the processor's dispatch for that
compiled behaviour, written as SDPA with the block mask expanded to tokens.
"""
import torch
import torch.nn.functional as F

import diffusers.models.transformers.transformer_kandinsky6_sr as trmod


def sparse_dispatch(query, key, value, attn_mask=None, backend=None, parallel_config=None):
    bs = attn_mask.BLOCK_SIZE[0] if isinstance(attn_mask.BLOCK_SIZE, tuple) else attn_mask.BLOCK_SIZE
    m = attn_mask.to_dense().bool()  # (B, heads, query blocks, key blocks)
    m = m.repeat_interleave(bs, -2).repeat_interleave(bs, -1)
    q, k, v = (x.transpose(1, 2) for x in (query, key, value))
    if m.all():
        o = F.scaled_dot_product_attention(q, k, v)
    else:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    return o.transpose(1, 2)


def use_sparse_attention():
    trmod.dispatch_attention_fn = sparse_dispatch
