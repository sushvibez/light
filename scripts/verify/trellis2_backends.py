"""Plain-PyTorch stand-ins for the compiled libraries TRELLIS.2's inference
path calls, so microsoft/TRELLIS.2's own module code runs on a CPU (imported
by ref_trellis2.py).

Call install(src) before importing trellis2.*, with src the TRELLIS.2
checkout (its o-voxel/ folder is read for flexible_dual_grid.py). Each
stand-in covers exactly the calls the image-to-3D path makes; anything else
raises. install(src, fast=True) swaps the per-voxel Python dictionaries for
the same lookups vectorised (sorted keys and searchsorted, on the tensors'
device) and builds the convolution's im2col in row chunks: the same
arithmetic at real sizes on a GPU (ref_pixal3d_real.py).

flex_gemm (JeffreyXiang/FlexGEMM, Triton / CUDA)
  ops.spconv.sparse_submanifold_conv3d(feats, coords, shape, weight, bias,
                     cache, dilation)   submanifold 3-D convolution, written
                     from FlexGEMM's own torch path (SubMConv3dFunction.
                     _compute_neighbor_cache_torch and the EXPLICIT_GEMM
                     branch of _sparse_submanifold_conv_forward): neighbour
                     v = (i0 * K1 + i1) * K2 + i2 of a voxel (b, x, y, z) is
                     (b, x + (i0 - K0//2) d0, y + ..., z + ...) inside the
                     spatial shape (absent: zero), out = im2col (N, V * Ci) @
                     weight.view(Co, V * Ci)^T + bias, the weight stored as
                     (Co, K0, K1, K2, Ci). The neighbour lookup uses a dict
                     instead of FlexGEMM's GPU hashmap.
  ops.spconv.set_algorithm, set_hashmap_ratio   no-ops (only the explicit
                     GEMM arithmetic above exists here).
  ops.grid_sample.grid_sample_3d(feats, coords, shape, grid, mode)
                     FlexGEMM's GridSample3dTorch._trilinear / _nearest
                     verbatim except the hashmap: the 8 corner voxels
                     int(q + (+-0.5)) of each query q, weight prod(1 - |n +
                     0.5 - q|) for the present ones, normalised by their sum
                     (clamped at 1e-12).
o_voxel._C (o-voxel's CUDA extension)
  hashmap_insert_3d_idx_as_val_cuda(keys, vals, coords, W, H, D) and
  hashmap_lookup_3d_cuda(keys, vals, query, W, H, D)   a dict from (b, x,
                     y, z) to the row index; lookups of absent voxels give
                     0xffffffff as the CUDA hashmap does (uint32). o_voxel.
                     convert.flexible_dual_grid itself is TRELLIS.2's file,
                     loaded unchanged.
cumesh (JeffreyXiang/CuMesh)
  imported by representations/mesh/base.py at module level; only Mesh.
                     fill_holes / simplify / remove_faces use it, which the
                     reference does not call (CuMesh's hole filling has no
                     CPU stand-in; Light's own is tested on its own).
xformers.ops       the sparse attention runs on SPARSE_ATTN_BACKEND=xformers
                     with trellis_backends.py's memory_efficient_attention /
                     BlockDiagonalMask stand-ins (per-sequence SDPA).
torch.Tensor.cuda  DinoV3FeatureExtractor.__call__ moves its input with
                     .cuda(); cpu_only() makes .cuda() a no-op.
"""
import importlib.util
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis_backends  # noqa: E402

UNSET = 0xFFFFFFFF


# --- flex_gemm ------------------------------------------------------------------
def _neighbour_map(coords, shape, ks, dil):
    _, _, W, H, D = shape
    lim = (W, H, D)
    index = {tuple(c): i for i, c in enumerate(coords.tolist())}
    offs = [(a, b, c)
            for a in range(-(ks[0] // 2) * dil[0], ks[0] // 2 * dil[0] + 1, dil[0])
            for b in range(-(ks[1] // 2) * dil[1], ks[1] // 2 * dil[1] + 1, dil[1])
            for c in range(-(ks[2] // 2) * dil[2], ks[2] // 2 * dil[2] + 1, dil[2])]
    nm = torch.full((coords.shape[0], len(offs)), -1, dtype=torch.long)
    for i, (b, x, y, z) in enumerate(coords.tolist()):
        for v, (dx, dy, dz) in enumerate(offs):
            p = (x + dx, y + dy, z + dz)
            if all(0 <= p[k] < lim[k] for k in range(3)):
                j = index.get((b, *p))
                if j is not None:
                    nm[i, v] = j
    return nm


def sparse_submanifold_conv3d(feats, coords, shape, weight, bias=None, neighbor_cache=None, dilation=(1, 1, 1)):
    Co, K0, K1, K2, Ci = weight.shape
    if neighbor_cache is None:
        neighbor_cache = {"neighbor_map": _neighbour_map(coords, shape, (K0, K1, K2), tuple(dilation))}
    nm = neighbor_cache["neighbor_map"]
    N, V = nm.shape
    im2col = feats.new_zeros(N * V, Ci)
    m = nm.reshape(-1) >= 0
    im2col[m] = feats[nm.reshape(-1)[m]]
    out = im2col.reshape(N, V * Ci) @ weight.reshape(Co, V * Ci).t()
    if bias is not None:
        out = out + bias
    return out, neighbor_cache


def _corner_lookup(coords, pts):
    index = {tuple(c): i for i, c in enumerate(coords.tolist())}
    return torch.tensor([index.get(tuple(p), UNSET) for p in pts.tolist()], dtype=torch.long)


def grid_sample_3d(feats, coords, shape, grid, mode="trilinear"):
    B, L = grid.shape[:2]
    C = feats.shape[1]
    if mode == "nearest":
        q = torch.cat([torch.arange(B, dtype=torch.int32).reshape(B, 1, 1).repeat(1, L, 1), grid.int()], dim=2)
        idx = _corner_lookup(coords, q.view(-1, 4))
        valid = idx != UNSET
        return (valid.unsqueeze(1) * feats.index_select(0, torch.where(valid, idx, 0))).view(B, L, C)
    assert mode == "trilinear"
    neigh = torch.cat([
        torch.arange(B, dtype=torch.int32).reshape(B, 1, 1).repeat(1, 8 * L, 1),
        (grid.unsqueeze(2) + torch.tensor([
            [-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5],
            [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5],
        ]).unsqueeze(0)).reshape(B, 8 * L, 3).int(),
    ], dim=2)
    idx = _corner_lookup(coords, neigh.view(-1, 4))
    valid = idx != UNSET
    weight = torch.where(
        valid,
        torch.prod(1 - torch.abs(neigh[..., 1:] + 0.5 - grid.repeat_interleave(8, dim=1)), dim=-1).reshape(-1),
        torch.zeros(valid.shape[0], dtype=torch.float32),
    )
    feat = weight.unsqueeze(1) * feats.index_select(0, torch.where(valid, idx, 0))
    weight = weight.reshape(-1, 8).sum(dim=1)
    feat = feat.reshape(-1, 8, C).sum(dim=1) / torch.clamp_min(weight.unsqueeze(1), 1e-12)
    return feat.view(B, L, C)


# --- o_voxel._C -------------------------------------------------------------------
_hashmaps = {}


def hashmap_insert_3d_idx_as_val_cuda(keys, vals, coords, W, H, D):
    _hashmaps[id(keys)] = {tuple(c): i for i, c in enumerate(coords.tolist())}


def hashmap_lookup_3d_cuda(keys, vals, query, W, H, D):
    m = _hashmaps[id(keys)]
    return torch.tensor([m.get(tuple(q), UNSET) for q in query.tolist()], dtype=torch.long)


# --- vectorised lookups (install(src, fast=True)) -----------------------------------
def _row_keys(rows, M):
    k = torch.zeros(rows.shape[0], dtype=torch.long, device=rows.device)
    for j in range(rows.shape[1]):
        k = k * (M + 1) + rows[:, j].long()
    return k


def _lookup_fast(table, query):
    """The row of table holding each query row (rows of ints), UNSET when
    absent (rows with a negative entry are absent)."""
    table, query = table.long(), query.long().to(table.device)
    if table.shape[0] == 0 or query.shape[0] == 0:
        return torch.full((query.shape[0],), UNSET, dtype=torch.long, device=table.device)
    M = int(max(table.max().item(), query.max().item(), 0))
    sk, perm = _row_keys(table, M).sort()
    qk = _row_keys(query.clamp(min=0), M)
    i = torch.searchsorted(sk, qk).clamp(max=sk.shape[0] - 1)
    hit = (query >= 0).all(dim=1) & (sk[i] == qk)
    return torch.where(hit, perm[i], torch.full_like(qk, UNSET))


def _neighbour_map_fast(coords, shape, ks, dil):
    _, _, W, H, D = shape
    c = coords.long()
    lim = torch.tensor([W, H, D], device=c.device)
    offs = [(a, b, e)
            for a in range(-(ks[0] // 2) * dil[0], ks[0] // 2 * dil[0] + 1, dil[0])
            for b in range(-(ks[1] // 2) * dil[1], ks[1] // 2 * dil[1] + 1, dil[1])
            for e in range(-(ks[2] // 2) * dil[2], ks[2] // 2 * dil[2] + 1, dil[2])]
    M = int(max(W, H, D, c[:, 0].max().item() if c.shape[0] else 0))
    sk, perm = _row_keys(c, M).sort()
    nm = torch.full((c.shape[0], len(offs)), -1, dtype=torch.long, device=c.device)
    for v, o in enumerate(offs):
        p = c[:, 1:] + torch.tensor(o, device=c.device)
        inb = ((p >= 0) & (p < lim)).all(dim=1)
        qk = _row_keys(torch.cat([c[:, :1], p.clamp(min=0)], dim=1), M)
        i = torch.searchsorted(sk, qk).clamp(max=sk.shape[0] - 1)
        hit = inb & (sk[i] == qk)
        nm[:, v] = torch.where(hit, perm[i], torch.full_like(qk, -1))
    return nm


def sparse_submanifold_conv3d_fast(feats, coords, shape, weight, bias=None, neighbor_cache=None, dilation=(1, 1, 1)):
    """sparse_submanifold_conv3d with the vectorised neighbour map and the
    im2col (N, V * Ci) @ weight^T done in row chunks."""
    Co, K0, K1, K2, Ci = weight.shape
    if neighbor_cache is None:
        neighbor_cache = {"neighbor_map": _neighbour_map_fast(coords, shape, (K0, K1, K2), tuple(dilation))}
    nm = neighbor_cache["neighbor_map"]
    N, V = nm.shape
    w = weight.reshape(Co, V * Ci).t()
    fz = torch.cat([feats, feats.new_zeros(1, Ci)])
    idx = torch.where(nm >= 0, nm, torch.full_like(nm, N))
    out = feats.new_empty(N, Co)
    step = max(1, (1 << 27) // (V * Ci))
    for s in range(0, N, step):
        out[s:s + step] = fz[idx[s:s + step]].reshape(-1, V * Ci) @ w
    if bias is not None:
        out = out + bias
    return out, neighbor_cache


def grid_sample_3d_fast(feats, coords, shape, grid, mode="trilinear"):
    """grid_sample_3d with the vectorised corner lookup, on grid's device."""
    B, L = grid.shape[:2]
    C = feats.shape[1]
    dev = grid.device
    bidx = torch.arange(B, dtype=torch.int32, device=dev).reshape(B, 1, 1)
    if mode == "nearest":
        q = torch.cat([bidx.repeat(1, L, 1), grid.int()], dim=2)
        idx = _lookup_fast(coords, q.view(-1, 4))
        valid = idx != UNSET
        return (valid.unsqueeze(1) * feats.index_select(0, torch.where(valid, idx, 0))).view(B, L, C)
    assert mode == "trilinear"
    neigh = torch.cat([
        bidx.repeat(1, 8 * L, 1),
        (grid.unsqueeze(2) + torch.tensor([
            [-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5],
            [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5],
        ], device=dev).unsqueeze(0)).reshape(B, 8 * L, 3).int(),
    ], dim=2)
    idx = _lookup_fast(coords, neigh.view(-1, 4))
    valid = idx != UNSET
    weight = torch.where(
        valid,
        torch.prod(1 - torch.abs(neigh[..., 1:] + 0.5 - grid.repeat_interleave(8, dim=1)), dim=-1).reshape(-1),
        torch.zeros(valid.shape[0], dtype=torch.float32, device=dev),
    )
    feat = weight.unsqueeze(1) * feats.index_select(0, torch.where(valid, idx, 0))
    weight = weight.reshape(-1, 8).sum(dim=1)
    feat = feat.reshape(-1, 8, C).sum(dim=1) / torch.clamp_min(weight.unsqueeze(1), 1e-12)
    return feat.view(B, L, C)


def hashmap_insert_fast(keys, vals, coords, W, H, D):
    _hashmaps[id(keys)] = coords


def hashmap_lookup_fast(keys, vals, query, W, H, D):
    return _lookup_fast(_hashmaps[id(keys)], query)


def _unsupported(name):
    def f(*a, **k):
        raise NotImplementedError(f"{name}: not on TRELLIS.2's image-to-3D path here; no CPU stand-in")
    return f


def install(src, fast=False):
    trellis_backends.install(spconv=False, xformers=True, utils3d=False)

    fg = types.ModuleType("flex_gemm")
    fops = types.ModuleType("flex_gemm.ops")
    fsp = types.ModuleType("flex_gemm.ops.spconv")
    fsp.sparse_submanifold_conv3d = sparse_submanifold_conv3d_fast if fast else sparse_submanifold_conv3d
    fsp.set_algorithm = lambda *a, **k: None
    fsp.set_hashmap_ratio = lambda *a, **k: None
    fgs = types.ModuleType("flex_gemm.ops.grid_sample")
    fgs.grid_sample_3d = grid_sample_3d_fast if fast else grid_sample_3d
    fg.ops, fops.spconv, fops.grid_sample = fops, fsp, fgs
    for n, m in [("flex_gemm", fg), ("flex_gemm.ops", fops), ("flex_gemm.ops.spconv", fsp),
                 ("flex_gemm.ops.grid_sample", fgs)]:
        sys.modules[n] = m

    ov = types.ModuleType("o_voxel")
    ov.__path__ = []
    c = types.ModuleType("o_voxel._C")
    c.hashmap_insert_3d_idx_as_val_cuda = hashmap_insert_fast if fast else hashmap_insert_3d_idx_as_val_cuda
    c.hashmap_lookup_3d_cuda = hashmap_lookup_fast if fast else hashmap_lookup_3d_cuda
    c.mesh_to_flexible_dual_grid_cpu = _unsupported("o_voxel._C.mesh_to_flexible_dual_grid_cpu")
    ov._C = c
    conv = types.ModuleType("o_voxel.convert")
    conv.__path__ = []
    sys.modules["o_voxel"], sys.modules["o_voxel._C"], sys.modules["o_voxel.convert"] = ov, c, conv
    path = os.path.join(src, "o-voxel", "o_voxel", "convert", "flexible_dual_grid.py")
    spec = importlib.util.spec_from_file_location("o_voxel.convert.flexible_dual_grid", path)
    fdg = importlib.util.module_from_spec(spec)
    sys.modules["o_voxel.convert.flexible_dual_grid"] = fdg
    spec.loader.exec_module(fdg)
    conv.flexible_dual_grid_to_mesh = fdg.flexible_dual_grid_to_mesh
    ov.convert = conv

    cm = types.ModuleType("cumesh")
    cm.CuMesh = _unsupported("cumesh.CuMesh")
    sys.modules["cumesh"] = cm


def cpu_only():
    torch.Tensor.cuda = lambda t, *a, **k: t
