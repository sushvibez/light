"""Tiny-weight reference for MotionBricks (NVlabs/motionbricks).

Usage: python -I ref_motionbricks.py <out dir> <motionbricks checkout> <rig dir>

<rig dir> holds soma_model_rig.npz and g1_model_rig.npz (tools/onnx/assets in
the checkout, Git LFS). Builds the SOMA and Unitree G1 graphs from
MotionBricks' own exporter classes (tools/onnx/models: root predictor, pose
predictor, VQ-VAE decoder, the inference loop and the SOMA / G1 wrappers) with
small random weights (F32, CPU), runs a few in-betweening requests, and saves
for models/motionbricks_test.go, per rig <out>/<rig>/:

  pose.safetensors, root.safetensors, vqvae.safetensors  (checkpoint key names)
  mean.npy, std.npy                                     (motion statistics)
  motionbricks.json                                     (head counts)
  <case>.safetensors                                    (inputs and outputs)

PyTorch's fast transformer path is turned off, as in the ONNX export.
"""
import json
import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

OUT, ROOT, RIGS = sys.argv[1:4]
sys.path.insert(0, os.path.join(ROOT, "tools", "onnx"))
torch.backends.mha.set_fastpath_enabled(False)

from models.representation import GlobalRootGlobalJoints, Stats  # noqa: E402
from models.vqvae import VQVAE  # noqa: E402
from models.g1 import model as g1m  # noqa: E402
from models.g1.inference import motion_inference  # noqa: E402
from models.g1.networks import pose_backbone_network, root_backbone_network  # noqa: E402
from models.soma import model as sm  # noqa: E402
from models.soma.inference import mmm_inference_class  # noqa: E402
from models.soma.layers import DoubleCondDecoder as SomaDecoder  # noqa: E402
from models.soma.networks import pose_mmm_network, root_mmm_network  # noqa: E402


def rig_loader(name):
    path = os.path.join(RIGS, name)
    return types.SimpleNamespace(load=lambda _p, allow_pickle=False: np.load(path, allow_pickle=False))


sm.np = rig_loader("soma_model_rig.npz")
g1m.np = rig_loader("g1_model_rig.npz")

FF = 48  # feed-forward width of the tiny transformers


def small_encoder(d, heads, layers):
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(d, heads, dim_feedforward=FF, batch_first=True), num_layers=layers
    )


def randomize(module):
    for name, p in module.named_parameters():
        if "_position_emb.embed" in name:
            continue  # the fixed sine / cosine table
        with torch.no_grad():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif p.dim() >= 2:
                p.copy_(torch.randn_like(p) / np.sqrt(p[0].numel()))
            else:
                p.copy_(0.1 * torch.randn_like(p))


def build(kind, seed):
    torch.manual_seed(seed)
    J = 30 if kind == "soma" else 34
    D = 9 + (J - 1) * 3 + J * 6 + J * 3 + 4
    mean = (0.3 * torch.randn(D)).double()
    std = (0.4 + 0.8 * torch.rand(D)).double()
    stats = Stats()
    stats.register_from_tensors(mean.float(), std.float())
    rep = GlobalRootGlobalJoints(
        fps=30,
        skeleton=SimpleNamespace(nbjoints=J),
        name=("novaskel30" if kind == "soma" else "g1skel34") + "_dual_root_global_joints",
        stats=stats,
    )
    common = dict(min_tokens=6, max_tokens=16, down_t=2,
                  local_pose_feature="joint_positions_and_rotations_and_hip_height")
    pose_args = dict(common, pose_root_mode="pose", pose_vqvae_motion_rep="local",
                     cond_root_feature="root_without_hip_height", cond_root_feature_is_from_motion_rep="global")
    root_args = dict(common, pose_root_mode="root", local_root_feature="root", global_root_feature="root",
                     use_hard_num_token_emb_for_root_prediction=True)
    heads, cph, cdh = 3, 5, 4
    vq = dict(nb_code=cph ** heads, code_dim=cdh * heads, num_heads=heads, has_codebook=True)
    rvq = dict(nb_code=1024, code_dim=60, num_heads=1)
    pose_net_args = dict(pose_args, pose_token_mlp_num_layers=2, root_feat_width=8, pose_feat_width=16,
                         token_length_feat_width=8, text_emb_dim=16, text_embeddings=None,
                         n_embd=32, n_head=2, n_layers=2, pose_vqvae=vq, root_vqvae=rvq)
    shared, rtok = (2, 1) if kind == "soma" else (1, 2)
    root_net_args = dict(root_args, pose_feat_dim=16, local_root_feat_dim=8, global_root_feat_dim=8,
                         text_emb_dim=16, text_embeddings=None, input_feat_mlp_num_layers=2,
                         n_embd=32, n_head=4, n_layers_shared=shared, n_layers_root_token=rtok,
                         width=32, depth=2, dilation_growth_rate=3, activation="relu", norm="None",
                         pose_vqvae=rvq, root_vqvae=rvq)
    if kind == "soma":
        pose_net = pose_mmm_network(rep, pose_net_args)
        root_net = root_mmm_network(root_net_args, rep)
    else:
        pose_net = pose_backbone_network(rep, pose_net_args)
        root_net = root_backbone_network(root_net_args, rep)
    root_net._shared_transformer_model = small_encoder(32, 4, shared)
    root_net._root_token_transformer_model = small_encoder(32, 4, rtok)
    pose_net._transformer_model = small_encoder(32, 2, 2)
    vqvae = VQVAE(
        **({"decoder_type": SomaDecoder} if kind == "soma" else {}),
        pose_root_mode="pose",
        motion_rep=rep.dual_rep.local_motion_rep,
        feature_mode=["joint_positions_and_rotations_and_hip_height", "pose",
                      "joint_positions_and_rotations_and_hip_height", "root_without_hip_height_without_heading"],
        nb_code=cph ** heads, code_dim=cdh * heads, output_emb_width=cdh * heads, down_t=2, stride_t=2,
        width=32, depth=2, dilation_growth_rate=3, activation="relu", num_heads=heads, norm="None",
        cond_fusion_last_layer=False,
    )
    for m in (pose_net, root_net, vqvae):
        randomize(m)
    with torch.no_grad():
        vqvae.quantizer.vq._codebook.embed.copy_(torch.randn(heads, cph, cdh))
        pose_net.initted.fill_(True)
    for m in (pose_net, root_net, vqvae):
        m.eval()
    if kind == "soma":
        P = sm.Predictor
        models = dict(pose=P(pose_net, rep, pose_args, vqvae), root=P(root_net, rep, root_args))
        graph = sm.BatchedSOMA(mmm_inference_class(models, pose_args, device="cpu")).eval()
        prefix = "mmm_net."
    else:
        P = g1m.Predictor
        models = dict(pose=P(pose_net, rep, pose_args, vqvae), root=P(root_net, rep, root_args))
        graph = g1m.BatchedG1(motion_inference(models, pose_args, device="cpu")).eval()
        prefix = "backbone_net."
    d = os.path.join(OUT, kind)
    os.makedirs(d, exist_ok=True)
    for name, net, pre in (("pose", pose_net, prefix), ("root", root_net, prefix), ("vqvae", vqvae, "pose_net.")):
        sd = {pre + k: v.detach().contiguous().clone() for k, v in net.state_dict().items()}
        if name == "vqvae":  # the encoder is unused at inference
            sd = {k: v for k, v in sd.items() if ".encoder." not in k}
        save_file(sd, os.path.join(d, name + ".safetensors"))
    np.save(os.path.join(d, "mean.npy"), mean.numpy())
    np.save(os.path.join(d, "std.npy"), std.numpy())
    with open(os.path.join(d, "motionbricks.json"), "w") as f:
        json.dump({"rig": kind, "root_heads": 4, "pose_heads": 2, "dilation_growth_rate": 3}, f)
    return graph, pose_net, root_net, vqvae, J, d


def random_rotations(n, g):
    q = torch.randn(n, 4, generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], -1).reshape(n, 3, 3)


def masks(pattern):
    return torch.tensor([pattern], dtype=torch.int32)


def capture(pose_net, root_net, vqvae):
    rec = {}
    root_net.register_forward_hook(lambda m, i, o: rec.update(
        num_token_logits=o["num_token_logits"], pred_global_root_values=o["pred_global_root_values"]))
    pose_net.register_forward_hook(lambda m, i, o: rec.update(pose_logits=o["pose_logits"]))
    orig = vqvae.forward_decoder

    def fd(*a, **k):
        r = orig(*a, **k)
        rec["pose_tokens"] = a[0]
        rec["recon"] = r["recon_state"]
        return r
    vqvae.forward_decoder = fd
    return rec


def margins(rec, allowed, n):
    lg = rec["num_token_logits"][0, :11].clone()
    lg[allowed[0] == 0] = -1e9
    s = lg.sort(descending=True).values
    pl = rec["pose_logits"][0, :n].sort(dim=-1, descending=True).values
    return float(s[0] - s[1]), float((pl[..., 0] - pl[..., 1]).min())


def soma_cases(graph, pose_net, root_net, vqvae, d):
    rec = capture(pose_net, root_net, vqvae)
    J = 30
    core = graph.model
    orig_predict = core.predict

    def pr(*a, **k):
        out = orig_predict(*a, **k)
        rec["core_motion"] = out[0].clone()
        return out
    core.predict = pr
    cases = {
        "soma_full": dict(has=[1] * 8, hl=[1] * 8, hp=[1] * 8, allowed=[1] * 11, seed=11),
        "soma_one_target": dict(has=[1, 1, 1, 1, 1, 0, 0, 0], hl=[1, 1, 1, 1, 1, 0, 0, 0],
                                hp=[1, 1, 1, 1, 1, 0, 0, 0], allowed=[0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0], seed=12),
        "soma_targets_without_body": dict(has=[1, 1, 1, 1, 1, 1, 1, 1], hl=[1, 1, 1, 1, 0, 0, 0, 0],
                               hp=[1, 1, 1, 1, 0, 0, 0, 0], allowed=[1] * 11, seed=13),
        # the first seed from 100 at which the root network's path replaces
        # the decoded root (final_root_pred_mode from_height_constraint_violation)
        "soma_height_fix": dict(has=[1] * 8, hl=[1] * 8, hp=[1] * 8, allowed=[1] * 11, seed=100, root_fix=True),
    }
    stats = graph.model.global_motion_rep.stats
    sd = torch.sqrt(stats.std ** 2 + 1e-5)
    rot0 = 5 + (J - 1) * 3  # first 6D rotation in a motion frame
    for name, c in cases.items():
        for seed in range(c["seed"], c["seed"] + 2000):
            g = torch.Generator().manual_seed(seed)
            ang = torch.rand(8, generator=g) * 6.28 - 3.14
            pos = torch.randn(8, 3, generator=g) * 0.5
            pos[:, 1] = 0.9 + (0.5 if c.get("root_fix") else 0.05) * torch.randn(8, generator=g)
            groot = torch.cat([pos, ang.cos()[:, None], ang.sin()[:, None]], -1)[None]
            lroot = torch.randn(1, 8, 4, generator=g)
            jp = torch.randn(8, (J - 1) * 3, generator=g) * 0.4
            rot = random_rotations(8 * J, g).reshape(8, J, 3, 3)
            six = torch.cat([rot[..., :, 0], rot[..., :, 1]], -1).reshape(8, J * 6)
            lposes = torch.cat([jp, six], -1)[None]
            allowed = torch.tensor([c["allowed"]], dtype=torch.int32)
            with torch.no_grad():
                motion, ntok = graph(groot, masks(c["has"]), lroot, masks(c["hl"]), lposes, masks(c["hp"]), allowed)
            n = int(ntok[0])
            h_root = rec["pred_global_root_values"][0, :4 * n, 1] * sd[1] + stats.mean[1]
            fixed = bool(torch.allclose(h_root, rec["core_motion"][0, :4 * n, 1], atol=1e-5))
            # Random weights can give an output rotation whose two 6D vectors
            # are almost parallel; Gram-Schmidt in the T-pose change then
            # turns float32 rounding of the network into 1e-4 differences.
            six = rec["core_motion"][0, :4 * n, rot0:rot0 + J * 6].reshape(-1, J, 2, 3)
            sine = torch.linalg.cross(six[..., 0, :], six[..., 1, :]).norm(dim=-1) / (
                six[..., 0, :].norm(dim=-1) * six[..., 1, :].norm(dim=-1))
            if (fixed or not c.get("root_fix")) and float(sine.min()) >= 0.04:
                break
        else:
            raise SystemExit(name + ": no seed found")
        mt, mp = margins(rec, allowed, n)
        print(f"{name}: seed {seed}, tokens {n}, root path used {fixed}, "
              f"token-count margin {mt:.3g}, pose-logit margin {mp:.3g}, min 6D sine {float(sine.min()):.3g}")
        save_file({
            "global_root_values": groot[0].contiguous(), "local_root_values": lroot[0].contiguous(),
            "local_poses": lposes[0].contiguous(),
            "has_global_root_values": torch.tensor(c["has"], dtype=torch.float32),
            "has_local_root_values": torch.tensor(c["hl"], dtype=torch.float32),
            "has_local_poses": torch.tensor(c["hp"], dtype=torch.float32),
            "allowed": allowed[0].float(),
            "num_tokens": torch.tensor([float(n)]),
            "num_token_logits": rec["num_token_logits"][0].contiguous(),
            "pred_global_root_values": rec["pred_global_root_values"][0].contiguous(),
            "pose_tokens": rec["pose_tokens"][0].float().contiguous(),
            "recon": rec["recon"][0].contiguous(),
            "core_motion": rec["core_motion"][0].contiguous(),
            "motion": motion[0].contiguous(),
        }, os.path.join(d, name + ".safetensors"))


def g1_cases(graph, pose_net, root_net, vqvae, d):
    rec = capture(pose_net, root_net, vqvae)
    graph.core.register_forward_hook(lambda m, i, o: rec.update(core_motion=o[0].clone()))
    graph.pre.register_forward_hook(lambda m, i, o: rec.update(
        enc_global_root=o[0], enc_local_root=o[2], enc_local_poses=o[4]))
    cases = {
        "g1_full": dict(has=[1] * 8, hl=[1] * 8, hp=[1] * 8, allowed=[1] * 11, seed=21),
        "g1_one_target": dict(has=[1, 1, 1, 1, 1, 0, 0, 0], hl=[1, 1, 1, 1, 1, 0, 0, 0],
                              hp=[1, 1, 1, 1, 1, 0, 0, 0], allowed=[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], seed=22),
    }
    for name, c in cases.items():
        g = torch.Generator().manual_seed(c["seed"])
        q = torch.zeros(8, 36)
        q[:, :2] = torch.randn(8, 2, generator=g) * 0.4
        q[:, 2] = 0.75 + 0.03 * torch.randn(8, generator=g)
        # root rotation as x, y, z, w: mostly a turn about z (up) with a small tilt
        yaw = torch.rand(8, generator=g) * 6.28 - 3.14
        tilt = torch.randn(8, 2, generator=g) * 0.1
        quat = torch.stack([tilt[:, 0], tilt[:, 1], torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
        q[:, 3:7] = quat / quat.norm(dim=-1, keepdim=True)
        q[:, 7:] = (torch.rand(8, 29, generator=g) - 0.5) * 1.2
        allowed = torch.tensor([c["allowed"]], dtype=torch.int32)
        with torch.no_grad():
            qpos, ntok, contacts = graph(q[None, :4], q[None, 4:], masks(c["has"]), masks(c["hl"]),
                                         masks(c["hp"]), allowed)
        n = int(ntok[0])
        mt, mp = margins(rec, allowed, n)
        print(f"{name}: tokens {n}, token-count margin {mt:.3g}, pose-logit margin {mp:.3g}")
        save_file({
            "qpos": q.contiguous(),
            "has_global_root_values": torch.tensor(c["has"], dtype=torch.float32),
            "has_local_root_values": torch.tensor(c["hl"], dtype=torch.float32),
            "has_local_poses": torch.tensor(c["hp"], dtype=torch.float32),
            "allowed": allowed[0].float(),
            "enc_global_root": rec["enc_global_root"][0].contiguous(),
            "enc_local_root": rec["enc_local_root"][0].contiguous(),
            "enc_local_poses": rec["enc_local_poses"][0].contiguous(),
            "num_tokens": torch.tensor([float(n)]),
            "num_token_logits": rec["num_token_logits"][0].contiguous(),
            "pred_global_root_values": rec["pred_global_root_values"][0].contiguous(),
            "pose_tokens": rec["pose_tokens"][0].float().contiguous(),
            "recon": rec["recon"][0].contiguous(),
            "core_motion": rec["core_motion"][0].contiguous(),
            "pred_qpos": qpos[0].contiguous(),
            "pred_foot_contacts": contacts[0].contiguous(),
        }, os.path.join(d, name + ".safetensors"))


if __name__ == "__main__":
    graph, pose_net, root_net, vqvae, _, d = build("soma", 1)
    soma_cases(graph, pose_net, root_net, vqvae, d)
    graph, pose_net, root_net, vqvae, _, d = build("g1", 2)
    g1_cases(graph, pose_net, root_net, vqvae, d)
