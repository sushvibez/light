"""Tiny-weight reference for LoopMap (facebookresearch/loopmap).

Usage: python -I ref_loopmap.py <light testdata dir> <loopmap checkout>

Builds LoopMap from its own classes with a small random config (F32, CPU):
a 2-block DINOv3 encoder, a 5-pair aggregator (register attention at pairs
1 and 3, cached layers 0, 2, 3, 4), a 2-block camera trunk and a narrow
dense head. Three 48 x 64 views go through three refinement passes; per
pass it saves the latent state, the stopping signal, the pose encoding and
the depth. It also saves x_0 (camera, register and patch tokens), the
cameras and world points decoded from the last pass, and the passes chosen
by the adaptive stopping rule at two cutoffs. Output: <testdata>/loopmap-tiny/
(config.json, model.safetensors, ref.safetensors, ref.json).
"""
import json
import math
import os
import sys
import types

import torch
from safetensors.torch import save_file


def load_loopmap(root):
    # A bare package module: loopmap/__init__.py imports the whole inference
    # API (and a generated _version module); the model needs none of it.
    pkg = types.ModuleType("loopmap")
    pkg.__path__ = [os.path.join(root, "loopmap")]
    sys.modules["loopmap"] = pkg
    import importlib
    lm = importlib.import_module("loopmap.models.loopmap")
    vt = importlib.import_module("loopmap.models.layers.vision_transformer")
    dh = importlib.import_module("loopmap.models.heads.dense_head")
    st = importlib.import_module("loopmap.models.adaptive_stopping")
    inf = importlib.import_module("loopmap.inference")
    return lm, vt, dh, st, inf


CONFIG = {
    "patch_size": 16,
    "embed_dim": 64,
    "depth": 5,
    "num_heads": 4,
    "mlp_ratio": 2.0,
    "num_register_tokens": 2,
    "register_attention_block_indices": [1, 3],
    "cached_layer_indices": [0, 2, 3, 4],
}
DENSE = {"features": 16, "out_channels": [8, 16, 24, 32]}
ENCODER_DEPTH = 2
CAMERA_TRUNK = 2


def build(lm, vt, dh):
    torch.manual_seed(0)
    m = lm.LoopMap(**CONFIG)
    C = CONFIG["embed_dim"]
    # The released encoder is a 24-block ViT-L; a 2-block one with the same
    # arguments keeps the fixture small.
    enc = vt.DinoVisionTransformer(
        img_size=224, patch_size=CONFIG["patch_size"], in_chans=3, pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="max", pos_embed_rope_dtype="fp32", embed_dim=C,
        depth=ENCODER_DEPTH, num_heads=16, ffn_ratio=4, qkv_bias=True, drop_path_rate=0.0,
        layerscale_init=1.0e-5, norm_layer="layernormbf16", ffn_layer="mlp", ffn_bias=True,
        proj_bias=True, n_storage_tokens=4, mask_k_bias=True)
    enc.init_weights()
    m.image_encoder.patch_embed = enc
    m.image_encoder.init_weights()  # QKV bias masks to zero, as upstream
    m.dense_head = dh.DenseHead(dim_in=2 * C, patch_size=CONFIG["patch_size"], features=DENSE["features"],
                                out_channels=DENSE["out_channels"],
                                intermediate_layer_idx=CONFIG["cached_layer_indices"])
    m.camera_head.trunk = m.camera_head.trunk[:CAMERA_TRUNK]
    m = m.float().eval()
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("gamma"):
                p.copy_(0.2 + 0.4 * torch.rand_like(p))
            elif name in ("camera_token", "register_token") or name.endswith(("cls_token", "storage_tokens")):
                p.copy_(0.5 * torch.randn_like(p))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif name == "token_fusion.weight":
                p.add_(0.1 * torch.randn_like(p))
            elif p.ndim == 2:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[1]))
        # Field of view in (0, pi): a positive bias, smaller weights.
        last = m.camera_head.camera_branch[2]
        last.weight.mul_(0.3)
        last.bias[7:].fill_(0.9)
        # Depth logits around 1.
        m.dense_head.proj.bias.add_(1.0)
    return m


def main():
    out_dir = os.path.join(sys.argv[1], "loopmap-tiny")
    os.makedirs(out_dir, exist_ok=True)
    lm, vt, dh, st, inf = load_loopmap(sys.argv[2])
    m = build(lm, vt, dh)
    state = {k: v.contiguous() for k, v in m.state_dict().items()}
    save_file(state, os.path.join(out_dir, "model.safetensors"))
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(CONFIG, model_type="loopmap"), f, indent=1)

    torch.manual_seed(2)
    F, H, W = 3, 48, 64
    images = torch.rand(1, F, 3, H, W)
    ref = {"images": images[0].contiguous()}
    meta = {"frames": F, "height": H, "width": W, "passes": 3}
    with torch.no_grad():
        rep = m.initialize_latent_state(images)
        ref["x0"] = rep.original_tokens[0].contiguous()
        latent = None
        signals = []
        for k in range(1, 4):
            outs, pts, new = m.refine_latent_once(images, rep, latent)
            pose, depth = m.decode_refinement(images, outs, pts)
            ref[f"latent{k}"] = new[0].contiguous()
            ref[f"pose{k}"] = pose[0].contiguous()
            ref[f"depth{k}"] = depth[0].contiguous()
            if latent is not None:
                signals.append(float(st.latent_stopping_signal(latent, new, pts)[0]))
            latent = new
        meta["signals"] = signals
        # The loop itself: cutoff 0 runs every pass; a cutoff just above the
        # first signal stops at pass 2.
        full = m(images, st.AdaptiveStoppingConfig(cutoff=0.0, max_steps=3), decode_steps=(1, 2, 3))
        assert full.executed_steps == 3 and full.stop_steps == [3]
        assert torch.allclose(full.pose_enc, ref["pose3"][None], atol=1e-6)
        early = m(images, st.AdaptiveStoppingConfig(cutoff=signals[0] * 1.001, max_steps=3))
        assert early.stop_steps == [2] and early.stopped == [True], (early.stop_steps, signals)
        assert torch.allclose(early.pose_enc, ref["pose2"][None], atol=1e-6)
        meta["early_cutoff"] = signals[0] * 1.001
        meta["early_stop"] = early.stop_steps[0]
        c2w, K, pts3 = inf.decode_cameras_and_points(ref["pose3"][None], ref["depth3"][None])
        ref["camera_to_world"] = c2w[0].contiguous()
        ref["intrinsics"] = K[0].contiguous()
        ref["points"] = pts3[0].contiguous()
    save_file(ref, os.path.join(out_dir, "ref.safetensors"))
    with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print("signals", signals, "pose3", ref["pose3"].tolist())
    print("depth3 range", float(ref["depth3"].min()), float(ref["depth3"].max()))
    print({k: tuple(v.shape) for k, v in ref.items()})


if __name__ == "__main__":
    main()
