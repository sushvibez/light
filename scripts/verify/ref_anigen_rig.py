#!/usr/bin/env python3
"""AniGen rig post-processing and skinned-GLB references (AniGen's own
utils/skin_utils.py and utils/export_utils.py, CPU) for
mesh/skin_test.go.

    python -I scripts/verify/ref_anigen_rig.py <AniGen checkout> <models/testdata> <mesh/testdata>

On the tiny decoder fixture's mesh (models/testdata/anigen-dec.safetensors:
488 vertices, 956 faces, RGB colours), with a synthetic 24-joint skeleton
(two roots, a parent cycle) and softmax skin weights, runs AniGen's run()
post-processing without simplification / texture baking (simplify_ratio 0,
texture_size 0, as Light exports): repair_skeleton_parents,
filter_skinning_weights (2-hop... max_hops = 2·max(1, J // 10) on the
skeleton graph from each vertex's argmax joint), smooth_skin_weights_on_mesh
(100 iterations, alpha 1, over trimesh's edges_unique), then
convert_to_glb_from_data (pygltflib) with the vertex colours. Also repairs
a few hand-made cyclic parent arrays. sklearn's PCA (imported by
skin_utils, unused here) is stubbed.

Writes mesh/testdata/anigen-rig.safetensors (inputs, the repaired parents,
the filtered and smoothed weights, trimesh's vertex normals, the cycle
cases) and mesh/testdata/anigen-rig.glb (AniGen's GLB).
"""
import os, sys, types

import numpy as np
import torch
import trimesh
from safetensors.torch import load_file, save_file

src, mtd, otd = sys.argv[1], sys.argv[2], sys.argv[3]
sk = types.ModuleType("sklearn")
skd = types.ModuleType("sklearn.decomposition")
skd.PCA = object
sk.decomposition = skd
sys.modules["sklearn"], sys.modules["sklearn.decomposition"] = sk, skd
for name, sub in [("anigen", ""), ("anigen.utils", "utils")]:
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(src, "anigen", sub)]
    sys.modules[name] = m
from anigen.utils.skin_utils import repair_skeleton_parents, filter_skinning_weights, smooth_skin_weights_on_mesh  # noqa: E402
from anigen.utils.export_utils import convert_to_glb_from_data  # noqa: E402

ref = load_file(os.path.join(mtd, "anigen-dec.safetensors"))
V = ref["mesh.vertices"].numpy().astype(np.float32)
F = ref["mesh.faces"].numpy().astype(np.int64)
C = ref["mesh.colors"].numpy()[:, :3].astype(np.float32)
mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)

rng = np.random.default_rng(7)
J = 24
joints = (rng.random((J, 3)) - 0.5).astype(np.float32) * 0.6
parents = np.array([-1, 0, 1, 2, 3, 2, 5, 6, 0, 8, 9, 10, 0, 12, 13, 14, 15,
                    -1, 17, 18, 21, 20, 19, 22])  # two roots; 20 -> 21 -> 20 is a cycle
logits = rng.normal(size=(len(V), J)) * 2
w = np.exp(logits - logits.max(1, keepdims=True))
w = (w / w.sum(1, keepdims=True)).astype(np.float32)

par = repair_skeleton_parents(joints=joints, parents=parents, verbose=False).astype(np.int32)
wf = filter_skinning_weights(mesh, w, joints, par)
ws = smooth_skin_weights_on_mesh(mesh, wf, iterations=100, alpha=1.0)
out_glb = os.path.join(otd, "anigen-rig.glb")
convert_to_glb_from_data(mesh, joints, par, ws, out_glb, vertex_colors=C)

cycles = {
    "a": ([1, 2, 0, -1], [[0, 0, 0], [1, 0, 0], [2, 0, 0], [5, 0, 0]]),
    "b": ([1, 2, 3, 1, 3, 9], [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [3, 1, 0], [9, 9, 9]]),
    "c": ([1, 0], [[0, 0, 0], [1, 1, 1]]),
}
out = {"vertices": V, "faces": F.astype(np.float32), "colors": C, "joints": joints,
       "parents_in": parents.astype(np.float32), "weights_in": w, "parents": par.astype(np.float32),
       "weights_filtered": wf.astype(np.float32), "weights_smoothed": ws.astype(np.float32),
       "normals": mesh.vertex_normals.astype(np.float32)}
for k, (p, j) in cycles.items():
    r = repair_skeleton_parents(joints=np.array(j, np.float32), parents=np.array(p), verbose=False)
    out[f"cycle_{k}.in"] = np.array(p, np.float32)
    out[f"cycle_{k}.joints"] = np.array(j, np.float32)
    out[f"cycle_{k}.out"] = r.astype(np.float32)
    print("cycle", k, p, "->", r.tolist())
print("parents", par.tolist())
print("filtered zeros", float((wf == 0).mean()), "smoothed rows", ws.sum(1).min(), ws.sum(1).max())
save_file({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}, os.path.join(otd, "anigen-rig.safetensors"))
