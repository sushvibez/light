"""Tiny-weight reference for Steppe-H3-Video (TensorForger/ComfyUI-Steppe).

Usage: python -I ref_steppe_h3.py <light testdata dir> <ComfyUI-Steppe checkout>
       python -I ref_steppe_h3.py <out dir> <ComfyUI-Steppe checkout> --real <steppe file>

With --real it loads a released Steppe-H3-Video file at F32 on CUDA (TF32
off) and upscales random H3-shaped latents (7 x 24 x 42, 2x and 2x frame
rate) for models/steppe_h3_real_test.go: <out dir>/ref.safetensors, ref.json.

Builds the H3 video upscaler from Steppe's own module with random small
weights (F32, CPU), runs its sampler pieces (pad to the window grid, Euler
flow steps, from_residual, crop) for a few cases and saves weights, inputs,
noise and outputs to <testdata>/steppe-h3/.
"""
import importlib.util
import json
import os
import sys
import types

import torch
from safetensors.torch import save_file


def load_steppe(root):
    pkg = types.ModuleType("steppe")
    pkg.__path__ = [os.path.join(root, "steppe")]
    sys.modules["steppe"] = pkg
    mods = {}
    for name in ("wan_transformer", "flux_transformer", "h3_video_transformer", "latent_spaces", "sampling"):
        spec = importlib.util.spec_from_file_location("steppe." + name, os.path.join(root, "steppe", name + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["steppe." + name] = m
        spec.loader.exec_module(m)
        mods[name] = m
    return mods


def build(h3, guided, seed):
    torch.manual_seed(seed)
    cfg = h3.H3VideoConfig(width=64, depth=4, head_dim=16, mlp_ratio=2, condition_dim=32,
                           source_encoder_blocks=1, spatiotemporal_every=4)
    m = h3.H3VideoUpscalerTransformer(cfg, guided=guided).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "temporal.weight" in name or "null_hff" in name:
                p.copy_(torch.randn_like(p) * 0.5)
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
        m.residual_mean.copy_(0.1 * torch.randn_like(m.residual_mean))
        m.residual_std.copy_(0.5 + 0.2 * torch.rand_like(m.residual_std))
    return cfg, m


def run_case(mods, m, src, spatial, temporal, steps, shift, hff, guidance, seed, dev="cpu"):
    s = mods["sampling"]
    h3 = mods["h3_video_transformer"]
    settings = s.UpscaleSettings(spatial=spatial, temporal=temporal, hff=hff, guidance=guidance,
                                 steps=steps, shift=shift, seed=seed,
                                 noise_scale=s.NOISE_SCALE_SPATIAL if spatial else s.NOISE_SCALE_TEMPORAL)
    target = s.target_size_of(tuple(src.shape[2:]), spatial, temporal, True)
    padded = s.pad_to_window_grid(src, spatial)
    padded_target = s.target_size_of(tuple(padded.shape[2:]), spatial, temporal, True)
    g = torch.Generator().manual_seed(seed)
    noise = settings.noise_scale * torch.randn((1, padded.shape[1], *padded_target), generator=g)
    noise, padded = noise.to(dev), padded.to(dev)
    with torch.no_grad():
        # One forward pass at the first sigma, for debugging.
        hffv, mask = s.hff_inputs(hff, padded.device)
        gd = torch.full((1,), float(guidance), device=dev) if m.guided else None
        v0 = m(noise, torch.ones(1, device=dev), padded, hffv, mask, gd).float()
        out = s.upscale_window(m, padded, noise, settings, lambda: None)
    out = out[:, :, : target[0], : target[1], : target[2]].contiguous()
    return noise.cpu().contiguous(), v0.cpu().contiguous(), out.cpu(), list(target)


def real(out_dir, root, path):
    import time
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    mods = load_steppe(root)
    spec = importlib.util.spec_from_file_location("steppe.model", os.path.join(root, "steppe", "model.py"))
    mm = importlib.util.module_from_spec(spec)
    sys.modules["steppe.model"] = mm
    spec.loader.exec_module(mm)
    up = mm.load_upscaler_file(path, dtype=torch.float32)
    m = up.model.cuda()
    torch.manual_seed(5)
    src = torch.randn((1, 24, 7, 24, 42))
    steps = 4 if m.guided else 30
    shift = 1.0 if m.guided else 2.0
    t0 = time.time()
    noise, v0, out, target = run_case(mods, m, src, True, True, steps, shift, -1.0, 1.0, 3, "cuda")
    torch.cuda.synchronize()
    os.makedirs(out_dir, exist_ok=True)
    save_file({"source": src, "noise": noise, "velocity0": v0, "out": out.contiguous()},
              os.path.join(out_dir, "ref.safetensors"))
    meta = {"spatial": True, "temporal": True, "steps": steps, "shift": shift, "hff": -1.0, "guidance": 1.0,
            "target": target, "seconds": time.time() - t0}
    with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print("steppe real", tuple(out.shape), meta)


def main():
    if len(sys.argv) > 4 and sys.argv[3] == "--real":
        return real(sys.argv[1], sys.argv[2], sys.argv[4])
    out_dir = os.path.join(sys.argv[1], "steppe-h3")
    os.makedirs(out_dir, exist_ok=True)
    mods = load_steppe(sys.argv[2])
    h3 = mods["h3_video_transformer"]
    cases = [
        # name, guided, source (T, h, w), spatial, temporal, steps, shift, hff, guidance
        ("multistep_st", True, (7, 8, 8), True, True, 4, 1.0, -1.0, 1.0),
        ("multistep_sp_pad", True, (2, 6, 5), True, False, 2, 1.0, 0.4, 1.5),
        ("flow_t_cfg", False, (7, 8, 8), False, True, 3, 2.0, 0.6, 2.0),
    ]
    meta = {}
    models = {}
    for guided in (True, False):
        cfg, m = build(h3, guided, 100 + int(guided))
        models[guided] = m
        state = {k: v.contiguous() for k, v in m.state_dict().items()}
        arch = "H3VideoMultistepStudentTransformer" if guided else "H3VideoUpscalerTransformer"
        save_file(state, os.path.join(out_dir, ("multistep" if guided else "flow") + "_model.safetensors"), metadata={
            "architecture": arch, "vae": "h3_video", "model_config": json.dumps(cfg.__dict__)})
    for i, (name, guided, size, sp, tp, steps, shift, hff, guidance) in enumerate(cases):
        m = models[guided]
        torch.manual_seed(7 + i)
        src = torch.randn((1, 24, *size))
        noise, v0, out, target = run_case(mods, m, src, sp, tp, steps, shift, hff, guidance, 11 + i)
        save_file({"source": src, "noise": noise, "velocity0": v0, "out": out},
                  os.path.join(out_dir, name + "_ref.safetensors"))
        meta[name] = {"model": "multistep" if guided else "flow", "spatial": sp, "temporal": tp, "steps": steps, "shift": shift, "hff": hff,
                      "guidance": guidance, "target": target}
        print(name, tuple(out.shape), float(out.abs().mean()))
    with open(os.path.join(out_dir, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
