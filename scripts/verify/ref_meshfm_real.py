"""Real-weight reference for MeshFM (threedle/MeshFM, the released meshfm.pth).

Usage: python -I ref_meshfm_real.py <MeshFM checkout> <meshfm.pth> <mesh> <out dir> [n points] [seed]

Loads the checkpoint with MeshFM's own MeshFM.from_checkpoint
(configs/meshfm_1536d.yaml) on the CPU in F32, reads the mesh with its
loader, normalises it and samples the surface with its sampler (seeded),
and saves each stage as TriPlanePC2Encoder.encode runs it: the PVConv
block 0 point features, the planes they are scattered to, the UNet's
planes, the output triplane, and the features at the vertices, face
centroids and a few off-surface points (MeshFM.query, clamped). The
sampler's draws (face indices and uniforms) are saved so Light can rebuild
the points. Writes <out>/meshfm_real.safetensors (about 0.6 GB for 100k
points) and timings in <out>/meshfm_real.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file


def main():
    root, ckpt, mesh_path, out = sys.argv[1:5]
    n_points = int(sys.argv[5]) if len(sys.argv) > 5 else 100000
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, root)
    from meshfm.inference import MeshFM
    from meshfm.mesh_io import face_centroids, load_mesh, normalize_vertices
    from meshfm.sampling import sample_surface_points
    from meshfm.model.pvcnn import encoder_pc as epc

    torch.set_grad_enabled(False)
    t0 = time.time()
    mf = MeshFM.from_checkpoint(ckpt, os.path.join(root, "configs", "meshfm_1536d.yaml"), device="cpu")
    model, cfg = mf.model.float().eval(), mf.cfg
    t_load = time.time() - t0

    v, f = load_mesh(mesh_path)
    vn = normalize_vertices(v)
    pts = sample_surface_points(vn, f, n_points, backend="torch", generator=torch.Generator().manual_seed(seed))
    # The sampler's draws again (no face subsampling below 2**23 faces).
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

    torch.manual_seed(9)
    extra = torch.rand(64, 3) * 2.6 - 1.3
    queries = np.concatenate([vn, face_centroids(vn, f), extra.double().numpy()], 0)

    x = pts.float().unsqueeze(0)
    enc = model.pvcnn
    R = cfg.pvcnn.z_triplane_resolution
    t1 = time.time()
    planes = mf.encode(pts)
    t_encode = time.time() - t1
    t2 = time.time()
    feats = mf.query(planes, queries)
    t_query = time.time() - t2

    pcx = (x - enc.shape_min) / enc.shape_length - 0.5
    pc = torch.cat([pcx, x], dim=-1)
    _, pfeat = enc.pc_encoder(pc)
    point_feat = pfeat[0]
    scat = torch.stack([epc.generate_plane_features(pcx, point_feat, resolution=R, plane=p)
                        for p in ("xy", "yz", "xz")], dim=1)
    unet = enc.unet_encoder(scat)
    assert torch.equal(enc(x, x), unet)
    plane_idx = [epc.coordinate2index(epc.normalize_coordinate(pcx.clone(), plane=p, padding=0.0), R)[0, 0]
                 for p in ("xy", "yz", "xz")]
    coords = (pc.permute(0, 2, 1) * 2)[:, :3, :]
    r = enc.pc_encoder.encoder[0].resolution
    vc = torch.round(torch.clamp((coords + 1) / 2.0 * r, 0, r - 1))
    vox_idx = (vc[:, 0] * r * r + vc[:, 1] * r + vc[:, 2]).long()[0]

    save_file({
        "vertices": torch.from_numpy(np.asarray(v, dtype=np.float64)),
        "faces": torch.from_numpy(np.asarray(f, dtype=np.int64)),
        "vertices_norm": torch.from_numpy(vn),
        "face_idx": face_idx.contiguous(),
        "uv": uv.contiguous(),
        "points": pts.contiguous(),
        "vox_idx": vox_idx.contiguous(),
        "plane_idx": torch.stack(plane_idx).contiguous(),
        "point_feat": point_feat[0].contiguous(),  # (C, N)
        "scattered": scat[0].contiguous(),         # (3, C, R, R)
        "unet": unet[0].contiguous(),              # (3, C, R, R)
        "triplane": planes[0].contiguous(),        # (3, D, R, R)
        "queries": torch.from_numpy(queries).float().contiguous(),
        "features": feats.contiguous(),            # (Nq, D)
    }, os.path.join(out, "meshfm_real.safetensors"))
    info = {"mesh": os.path.basename(mesh_path), "vertices": len(v), "faces": len(f), "points": n_points,
            "seed": seed, "queries": len(queries), "load_s": t_load, "encode_s": t_encode, "query_s": t_query,
            "threads": torch.get_num_threads()}
    with open(os.path.join(out, "meshfm_real.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(info, "features |mean|", float(feats.abs().mean()), "triplane |max|", float(planes.abs().max()))


if __name__ == "__main__":
    main()
