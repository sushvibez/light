"""Tiny-weight reference for MeshFM (threedle/MeshFM, inference code).

Usage: python -I ref_meshfm.py <light testdata dir> <MeshFM checkout>

Builds MeshFM's SimpleTriplaneModel from its own classes with a small
config and random weights (F32, CPU): the PVCNN point-voxel encoder, the
3D-aware triplane UNet and a 2-layer, 32-wide TriplaneTransformer (the real
one is 6 x 1024, hard-coded in SimpleTriplaneModel, so the script swaps in
the same class with smaller arguments). Samples a tiny mesh with MeshFM's
own surface sampler (seeded; the face indices and barycentric draws are
saved so Go can rebuild the points), encodes the points to a triplane and
queries features at the mesh vertices and a few other points. Saves
weights, inputs, intermediates and outputs to <testdata>/meshfm-tiny/.

Only the first PVConv block's point features reach the output
(use_point_scatter scatters out_features_list[0]); the script checks that
dropping the other three blocks leaves the triplane unchanged, then saves
the model without them to keep the files small.
"""
import json
import os
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file


def load_meshfm(root):
    # mesh_io imports trimesh at the top but the functions used here do not
    # need it.
    sys.modules.setdefault("trimesh", types.ModuleType("trimesh"))
    sys.path.insert(0, root)
    import meshfm.mesh_io as mesh_io
    import meshfm.sampling as sampling
    import meshfm.model.simple_triplane_model as stm
    import meshfm.model.triplane as tri
    from meshfm.config import _to_dot_dict
    return mesh_io, sampling, stm, tri, _to_dot_dict


# MeshFM's config layout with tiny sizes (configs/meshfm_1536d.yaml: 128 /
# 1536 / 128, pvcnn 256 channels at 128, UNet depth 3 from 32 channels).
CFG = {
    "triplane_channels_low": 16,
    "triplane_channels_high": 24,
    "triplane_resolution": 16,
    "pvcnn": {
        "point_encoder_type": "pvcnn",
        "use_point_scatter": True,
        "z_triplane_channels": 64,
        "z_triplane_resolution": 16,
        "unet_cfg": {"depth": 3, "enabled": True, "rolled": True, "use_3d_aware": True,
                     "start_hidden_channels": 4, "use_initial_conv": False},
    },
}
TRANSFORMER = {"transformer_dim": 32, "transformer_layers": 2, "transformer_heads": 4}


def tiny_mesh():
    # An irregular octahedron-like closed mesh plus a sliver, off-centre so
    # normalisation does something.
    v = np.array([
        [0.9, 0.1, 0.2], [-0.7, 0.3, 0.1], [0.2, 1.1, -0.3], [0.1, -0.8, 0.4],
        [0.3, 0.2, 1.3], [-0.1, 0.0, -0.9], [0.6, 0.7, 0.8],
    ], dtype=np.float64) + np.array([0.4, -0.2, 0.3])
    f = np.array([
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        [0, 6, 2], [6, 4, 2],
    ], dtype=np.int64)
    return v, f


def main():
    out_dir = os.path.join(sys.argv[1], "meshfm-tiny")
    os.makedirs(out_dir, exist_ok=True)
    mesh_io, sampling, stm, tri, to_dot = load_meshfm(sys.argv[2])
    cfg = to_dot(CFG)

    # SimpleTriplaneModel hard-codes a 1024-wide, 6-layer, 8-head
    # transformer; build the same class at a small size.
    real_tt = stm.TriplaneTransformer
    stm.TriplaneTransformer = lambda **kw: real_tt(**{**kw, **TRANSFORMER})
    torch.manual_seed(0)
    model = stm.SimpleTriplaneModel(cfg=cfg, apply_tanh=True).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("pos_embed"):
                p.copy_(0.5 * torch.randn_like(p))

    # Surface sampling with MeshFM's own code; redo its generator draws to
    # get the face indices and barycentric uniforms behind the points.
    v, f = tiny_mesh()
    vn = mesh_io.normalize_vertices(v)
    n_points, seed = 600, 3
    pts = sampling.sample_surface_points(vn, f, n_points, backend="torch",
                                         generator=torch.Generator().manual_seed(seed))
    g = torch.Generator().manual_seed(seed)
    tri_v = torch.from_numpy(vn).float()[torch.from_numpy(f)]
    ab, ac = tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0]
    areas = 0.5 * torch.linalg.cross(ab, ac, dim=-1).norm(dim=-1)
    face_idx = torch.multinomial(areas, n_points, replacement=True, generator=g)
    uv = torch.rand(n_points, 2, generator=g)
    su = uv[:, :1].sqrt()
    w1, w2 = su * (1.0 - uv[:, 1:]), su * uv[:, 1:]
    picked = tri_v[face_idx]
    again = picked[:, 0] + w1 * (picked[:, 1] - picked[:, 0]) + w2 * (picked[:, 2] - picked[:, 0])
    assert torch.equal(again, pts), "sampler draws do not reproduce the points"

    # Query points: the vertices (mode='vertex'), face centroids and a few
    # off-surface points, some outside [-1, 1] to exercise the clamp.
    torch.manual_seed(9)
    extra = torch.rand(7, 3) * 2.6 - 1.3
    queries = np.concatenate([vn, mesh_io.face_centroids(vn, f), extra.double().numpy()], 0)

    x = pts.float().unsqueeze(0)
    enc = model.pvcnn
    with torch.no_grad():
        planes_full = model(x)
        # The stages, as TriPlanePC2Encoder.encode runs them.
        pcx = (x - enc.shape_min) / enc.shape_length - 0.5
        pc = torch.cat([pcx, x], dim=-1)
        _, pfeat = enc.pc_encoder(pc)
        point_feat = pfeat[0]
        from meshfm.model.pvcnn import encoder_pc as epc
        scat = [epc.generate_plane_features(pcx, point_feat, resolution=cfg.pvcnn.z_triplane_resolution, plane=p)
                for p in ("xy", "yz", "xz")]
        plane_idx = [epc.coordinate2index(epc.normalize_coordinate(pcx.clone(), plane=p, padding=0.0),
                                          cfg.pvcnn.z_triplane_resolution)[0, 0] for p in ("xy", "yz", "xz")]
        scattered = torch.stack(scat, dim=1)
        unet = enc.unet_encoder(scattered)
        encoded = enc(x, x)
        assert torch.equal(encoded, unet)

        # Voxel indices of the first PVConv block (Voxelization).
        coords = (pc.permute(0, 2, 1) * 2)[:, :3, :]
        r = enc.pc_encoder.encoder[0].resolution
        nc = torch.clamp((coords + 1) / 2.0 * r, 0, r - 1)
        vc = torch.round(nc)
        vox_idx = (vc[:, 0] * r * r + vc[:, 1] * r + vc[:, 2]).long()[0]

        # Only block 0 matters: drop the rest and check.
        enc.pc_encoder.encoder = torch.nn.ModuleList(list(enc.pc_encoder.encoder)[:1])
        planes = model(x)
        assert torch.equal(planes, planes_full), "later PVCNN blocks changed the output"

        q = torch.from_numpy(queries).float()
        feats = torch.clamp(q, -1.0, 1.0).unsqueeze(0)
        feats = model.sample_triplane_features_from_points(planes, feats)[0]

    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    meta = {"meshfm.config": json.dumps({"z_channels": CFG["pvcnn"]["z_triplane_channels"],
                                         "resolution": CFG["pvcnn"]["z_triplane_resolution"],
                                         "triplane_dim": CFG["triplane_channels_high"],
                                         "heads": TRANSFORMER["transformer_heads"]})}
    save_file(state, os.path.join(out_dir, "model.safetensors"), metadata=meta)
    save_file({
        "vertices": torch.from_numpy(v),           # F64, as loaded
        "faces": torch.from_numpy(f),              # I64
        "vertices_norm": torch.from_numpy(vn),     # F64
        "face_idx": face_idx.contiguous(),         # I64
        "uv": uv.contiguous(),
        "points": pts.contiguous(),
        "vox_idx": vox_idx.contiguous(),
        "plane_idx": torch.stack(plane_idx).contiguous(),
        "point_feat": point_feat[0].contiguous(),  # (C, N)
        "scattered": scattered[0].contiguous(),    # (3, C, R, R)
        "unet": unet[0].contiguous(),              # (3, C, R, R)
        "triplane": planes[0].contiguous(),        # (3, D, R, R)
        "queries": torch.from_numpy(queries).float().contiguous(),
        "features": feats.contiguous(),            # (Nq, D)
    }, os.path.join(out_dir, "ref.safetensors"))
    print("points", tuple(pts.shape), "triplane", tuple(planes.shape), "features", tuple(feats.shape),
          float(feats.abs().mean()))
    for k, t in state.items():
        print(k, tuple(t.shape))


if __name__ == "__main__":
    main()
