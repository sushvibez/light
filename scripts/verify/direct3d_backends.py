"""Stand-ins that let Direct3D-V3's own code run without its compiled extras.

install(src, ...) puts the release checkout <src> on the path and registers:

  flash_attn     the three functions sparse_atten.py calls, as plain PyTorch
                 scaled_dot_product_attention per sequence (the same math:
                 softmax(q k^T / sqrt(D)) v with no mask inside a sequence);
                 flash-attn does not take F32, this does
  direct3d       a package stub, so importing direct3d.models.* does not run
                 direct3d/__init__.py (the pipeline's imports: trimesh,
                 huggingface_hub, the texture code)
  fillhole_cpp   only when stub_fill=True and the extension is not built
  skimage LUTs   only when luts= names skimage's _marching_cubes_lewiner_luts.py
                 and scikit-image is not installed
"""

import importlib.machinery
import importlib.util
import os
import sys
import types

import torch
import torch.nn.functional as F


def _segments(cu):
    cu = cu.tolist()
    return list(zip(cu[:-1], cu[1:]))


def _attend(q, k, v):
    # (S, H, D) each -> (S, H, D)
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    return o[0].transpose(0, 1)


def flash_attn_varlen_kvpacked_func(q, kv, cu_q, cu_k, max_q, max_k, **_):
    out = torch.empty_like(q)
    for (a, b), (c, d) in zip(_segments(cu_q), _segments(cu_k)):
        out[a:b] = _attend(q[a:b], kv[c:d, 0], kv[c:d, 1])
    return out


def flash_attn_varlen_qkvpacked_func(qkv, cu, max_len, **_):
    out = torch.empty_like(qkv[:, 0])
    for a, b in _segments(cu):
        out[a:b] = _attend(qkv[a:b, 0], qkv[a:b, 1], qkv[a:b, 2])
    return out


def flash_attn_qkvpacked_func(qkv, **_):
    B, N = qkv.shape[:2]
    out = torch.empty_like(qkv[:, :, 0])
    for i in range(B):
        out[i] = _attend(qkv[i, :, 0], qkv[i, :, 1], qkv[i, :, 2])
    return out


def install(src, stub_fill=False, luts=None):
    sys.path.insert(0, src)
    # transformers probes for the flash_attn package: keep it answering "no"
    # for the shim (its DINOv3 runs on SDPA).
    from transformers.utils import import_utils

    probe = import_utils._is_package_available

    def no_flash(name, *a, **k):
        if name == "flash_attn":
            name = "flash_attn_shim_absent"  # the "missing" answer, in this version's shape
        return probe(name, *a, **k)

    import_utils._is_package_available = no_flash
    fa = types.ModuleType("flash_attn")
    fa.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
    fa.flash_attn_varlen_kvpacked_func = flash_attn_varlen_kvpacked_func
    fa.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
    fa.flash_attn_qkvpacked_func = flash_attn_qkvpacked_func
    sys.modules["flash_attn"] = fa
    pkg = types.ModuleType("direct3d")
    pkg.__path__ = [os.path.join(src, "direct3d")]
    sys.modules["direct3d"] = pkg
    if stub_fill and importlib.util.find_spec("fillhole_cpp") is None:
        sys.modules["fillhole_cpp"] = types.ModuleType("fillhole_cpp")  # fill_holes_torch then fails: skipped
    if luts and importlib.util.find_spec("skimage") is None:
        spec = importlib.util.spec_from_file_location("skimage.measure._marching_cubes_lewiner_luts", luts)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in ("skimage", "skimage.measure"):
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m
        sys.modules["skimage.measure._marching_cubes_lewiner_luts"] = mod
