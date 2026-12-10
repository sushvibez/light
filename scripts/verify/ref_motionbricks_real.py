#!/usr/bin/env python3
"""Real-weight MotionBricks reference for models/motionbricks_real_test.go:
nvidia/MotionBricks's released SOMA and Unitree G1 checkpoints (1.6 GB of
F32 safetensors, NVIDIA Open Model Agreement) built by MotionBricks' own
exporter (tools/onnx: checkpoints.load_sources verifies the checksums,
models.soma.build_soma / models.g1.build_g1 load them into the inference
graphs), run in F32 on the CPU as the ONNX export traces them.

    python -I scripts/verify/ref_motionbricks_real.py <out_dir>

MOTIONBRICKS_CODE names a checkout of github.com/NVlabs/motionbricks
(else it is cloned at 54fc563 under $LIGHT_SRC). Its rig files
tools/onnx/assets/*_model_rig.npz are Git LFS objects: when the checkout
holds LFS pointers they are fetched from GitHub's media host. Needs
numpy and safetensors besides torch.

Cases (the exporter's trace inputs, example_inputs, one request at a
time, plus a walk): SOMA standing still with 6 and with 16 tokens
allowed, and a walk to targets 1.5 m ahead with any count; G1 a 1 m walk
with 6, 16 and any count. For each, <out_dir>/<rig>/<case>.safetensors
holds the inputs and, as scripts/verify/ref_motionbricks.py records them
on tiny weights, the token-count logits, the root path, the pose tokens,
the decoder output, the motion before the rig's output step and the
output (SOMA motion; G1 qpos and foot contacts), with token_margin /
pose_margin (the top-2 gaps of the token count and of the pose-token
logits) to tell near ties. ref.json lists the cases and the checkpoint
folders Light loads (the Hub snapshot's soma/ and g1/).
"""
import json, os, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import port_real_common as c  # noqa: E402

COMMIT = "54fc563aeaaf819a753d72cc9fdc6713989cdd43"
out_dir = os.path.abspath(sys.argv[1])
root = c.checkout("motionbricks", "https://github.com/NVlabs/motionbricks", COMMIT)
assets = os.path.join(root, "tools", "onnx", "assets")
for name in ("soma_model_rig.npz", "g1_model_rig.npz"):
    p = os.path.join(assets, name)
    if not os.path.exists(p) or os.path.getsize(p) < 1024:  # a Git LFS pointer
        url = f"https://media.githubusercontent.com/media/NVlabs/motionbricks/{COMMIT}/tools/onnx/assets/{name}"
        print("fetching", url, flush=True)
        urllib.request.urlretrieve(url, p)

# The tiny reference's helpers (hooks, margins) on the real graphs; it
# reads its arguments at import.
argv = sys.argv
sys.argv = [argv[0], out_dir, root, assets]
import ref_motionbricks as tiny  # noqa: E402
sys.argv = argv
import checkpoints  # noqa: E402  (tools/onnx, on sys.path through the tiny reference)
from checksums import CHECKPOINTS  # noqa: E402
from models.g1.networks import pose_backbone_network, root_backbone_network  # noqa: E402
from models.soma.networks import pose_mmm_network, root_mmm_network  # noqa: E402
from models.vqvae import VQVAE  # noqa: E402

torch.set_grad_enabled(False)
torch.backends.mha.set_fastpath_enabled(False)
t0 = time.time()
snap = snapshot_download("nvidia/MotionBricks", allow_patterns=["soma/*", "g1/*"])
print(f"nvidia/MotionBricks: {snap} ({time.time() - t0:.0f} s)", flush=True)


def nets(graph, pose_cls, root_cls):
    mods = list(graph.modules())
    one = lambda cls: next(m for m in mods if isinstance(m, cls))  # noqa: E731
    return one(pose_cls), one(root_cls), one(VQVAE)


def example(kind):
    allowed = torch.eye(11, dtype=torch.int32)[[0, 10]]
    masks = [torch.ones(2, 8, dtype=torch.int32) for _ in range(3)]
    for m in masks:
        m[:, 4:6] = 0
    return allowed, masks


meta = dict(model="motionbricks", repo="nvidia/MotionBricks", commit=COMMIT, rigs={}, cases={})

# --- SOMA ------------------------------------------------------------------------
t0 = time.time()
rel = CHECKPOINTS["soma"]
graph = tiny.sm.build_soma(checkpoints.load_sources(checkpoints.checkpoint_root(Path(snap) / "soma", rel), rel))
load_s = time.time() - t0
pose_net, root_net, vqvae = nets(graph, pose_mmm_network, root_mmm_network)
rec = tiny.capture(pose_net, root_net, vqvae)
core = graph.model
orig_predict = core.predict


def predict(*a, **k):
    out = orig_predict(*a, **k)
    rec["core_motion"] = out[0].clone()
    return out


core.predict = predict
allowed2, masks = example("soma")
J = 30
groot = torch.zeros(1, 8, 5)
groot[..., 1], groot[..., 3] = 1.0, 1.0
lroot = torch.zeros(1, 8, 4)
lroot[..., 3] = 1.0
lposes = torch.zeros(1, 8, (J - 1) * 3 + J * 6)
lposes[..., (J - 1) * 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(J)
walk = groot.clone()
walk[:, 6:, 0] = 1.5
d = os.path.join(out_dir, "soma")
os.makedirs(d, exist_ok=True)
cases = {"soma_still_6": (groot, allowed2[:1]), "soma_still_16": (groot, allowed2[1:]),
         "soma_walk_any": (walk, torch.ones(1, 11, dtype=torch.int32))}
for name, (gr, allowed) in cases.items():
    t1 = time.time()
    motion, ntok = graph(gr, masks[0][:1], lroot, masks[1][:1], lposes, masks[2][:1], allowed)
    sec = time.time() - t1
    n = int(ntok[0])
    mt, mp = tiny.margins(rec, allowed, n)
    print(f"{name}: {n} tokens in {sec:.2f} s, token-count margin {mt:.3g}, pose-logit margin {mp:.3g}", flush=True)
    save_file({
        "global_root_values": gr[0].contiguous(), "local_root_values": lroot[0].contiguous(),
        "local_poses": lposes[0].contiguous(),
        "has_global_root_values": masks[0][0].float(), "has_local_root_values": masks[1][0].float(),
        "has_local_poses": masks[2][0].float(), "allowed": allowed[0].float(),
        "num_tokens": torch.tensor([float(n)]),
        "num_token_logits": rec["num_token_logits"][0].contiguous(),
        "pred_global_root_values": rec["pred_global_root_values"][0].contiguous(),
        "pose_tokens": rec["pose_tokens"][0].float().contiguous(),
        "recon": rec["recon"][0].contiguous(), "core_motion": rec["core_motion"][0].contiguous(),
        "motion": motion[0].contiguous(),
        "token_margin": torch.tensor([mt]), "pose_margin": torch.tensor([mp]),
    }, os.path.join(d, name + ".safetensors"))
    meta["cases"][name] = dict(rig="soma", tokens=n, seconds=sec, token_margin=mt, pose_margin=mp)
meta["rigs"]["soma"] = dict(folder=os.path.join(snap, "soma"), load_s=load_s)
del graph, pose_net, root_net, vqvae, core

# --- Unitree G1 ------------------------------------------------------------------
t0 = time.time()
rel = CHECKPOINTS["g1"]
graph = tiny.g1m.build_g1(checkpoints.load_sources(checkpoints.checkpoint_root(Path(snap) / "g1", rel), rel))
load_s = time.time() - t0
pose_net, root_net, vqvae = nets(graph, pose_backbone_network, root_backbone_network)
rec = tiny.capture(pose_net, root_net, vqvae)
graph.core.register_forward_hook(lambda m, i, o: rec.update(core_motion=o[0].clone()))
graph.pre.register_forward_hook(lambda m, i, o: rec.update(enc_global_root=o[0], enc_local_root=o[2], enc_local_poses=o[4]))
allowed2, masks = example("g1")
q = torch.zeros(8, 36)
q[:, 2], q[:, 6] = 0.75, 1.0  # standing height, identity quaternion (x, y, z, w)
q[4:, 0] = 1.0  # the targets 1 m ahead
d = os.path.join(out_dir, "g1")
os.makedirs(d, exist_ok=True)
for name, allowed in {"g1_walk_6": allowed2[:1], "g1_walk_16": allowed2[1:],
                      "g1_walk_any": torch.ones(1, 11, dtype=torch.int32)}.items():
    t1 = time.time()
    qpos, ntok, contacts = graph(q[None, :4], q[None, 4:], masks[0][:1], masks[1][:1], masks[2][:1], allowed)
    sec = time.time() - t1
    n = int(ntok[0])
    mt, mp = tiny.margins(rec, allowed, n)
    print(f"{name}: {n} tokens in {sec:.2f} s, token-count margin {mt:.3g}, pose-logit margin {mp:.3g}", flush=True)
    save_file({
        "qpos": q.contiguous(),
        "has_global_root_values": masks[0][0].float(), "has_local_root_values": masks[1][0].float(),
        "has_local_poses": masks[2][0].float(), "allowed": allowed[0].float(),
        "enc_global_root": rec["enc_global_root"][0].contiguous(),
        "enc_local_root": rec["enc_local_root"][0].contiguous(),
        "enc_local_poses": rec["enc_local_poses"][0].contiguous(),
        "num_tokens": torch.tensor([float(n)]),
        "num_token_logits": rec["num_token_logits"][0].contiguous(),
        "pred_global_root_values": rec["pred_global_root_values"][0].contiguous(),
        "pose_tokens": rec["pose_tokens"][0].float().contiguous(),
        "recon": rec["recon"][0].contiguous(), "core_motion": rec["core_motion"][0].contiguous(),
        "pred_qpos": qpos[0].contiguous(), "pred_foot_contacts": contacts[0].contiguous(),
        "token_margin": torch.tensor([mt]), "pose_margin": torch.tensor([mp]),
    }, os.path.join(d, name + ".safetensors"))
    meta["cases"][name] = dict(rig="g1", tokens=n, seconds=sec, token_margin=mt, pose_margin=mp)
meta["rigs"]["g1"] = dict(folder=os.path.join(snap, "g1"), load_s=load_s)

meta.update(torch=torch.__version__)
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w"), indent=1)
print("wrote", out_dir)
