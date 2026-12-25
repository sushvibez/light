"""FLiTo's SDF mesh and its other checkpoints on the real weights, with the release's own classes.

usage: python ref_flito_real_more.py <ml-flito checkout, with third_party/TRELLIS> <folder of the apple/FLiTo .ckpt files>
                                     <TRELLIS-image-large folder> <ref_flito_real.py's out dir> <out dir> [parts]

parts: "mesh", "flito_4step_mfinit", "flito_4step_dmdinit", "flito_teacher_fm" (default: all), comma separated.

Starts from ref_flito_real.py's run (its conditioning image, noise, flito_1step latents and cells), in F32 with TF32
off:

mesh  the demo's SDF mesh (lito.models.sdf_mesh, SdfMeshDecoder.decode without colours) from flito_1step's latents,
      for both cell sources: "original" (the Gaussians' cells) and "finetuned" (the voxel decoder of
      lito_new_ft_voxel.ckpt through TRELLIS's structure decoder, estimate_cells). MeshDecoder_v2 is the tokenizer's
      mesh_decoder_config with sparse_impl "lito" (the sparse head without spconv, PyTorch convs); network_features
      runs without autocast (the demo's bf16 off), extract_mesh on the box (cube2mesh_box), on the GPU.
      Writes mesh_<source>.safetensors: ijk (cells), perceived (the perceiver's output), coords and feats (the
      FlexiCubes inputs at the 256^3 cubes), vertices and faces; for "finetuned" also ss_latent and logits.
<ckpt> the checkpoint's patch encoder on the same conditioning image, then its release sampler from the same seeded
      noise: flito_4step_mfinit 4 mean-flow Euler steps (imf_sampling_with_grad's loop), flito_4step_dmdinit
      4 flow-matching Euler steps without guidance, flito_teacher_fm 25 Heun steps at CFG 3 (flow_matching_sampling:
      the batch doubled, the second half's image tokens dropped, odelibs.ode_solvers.odeint with keep_freq 1 for the
      states between steps); then its voxel decoder and TRELLIS's structure decoder for the cells.
      Writes sampler_<ckpt>.safetensors: cond, noise, states (steps + 1 normalised states, the noise first),
      latents (unnormalised); the cell count goes to ref_more.json.

FLITO_PERTURB=<r> adds r relative RMS of seeded noise to the sampler's starting noise, to measure how much the
release's own samplers amplify a small change (compare the final states with an unperturbed run).

Stand-ins as in ref_flito_real.py (pytorch3d, missing optional modules) and ref_flito_mesh.py (TRELLIS's packages
bypassed: only FlexiCubes, the structure decoder and its modules are imported; kaolin's check_tensor a no-op); the
perceivers' global cross attention in F32.
"""

import json
import os
import sys
import time
import types

import torch
from safetensors.torch import load_file, save_file

src, ckpt_dir, trellis_dir, ref_dir, out = sys.argv[1:6]
parts = sys.argv[6].split(",") if len(sys.argv) > 6 else ["mesh", "flito_4step_mfinit", "flito_4step_dmdinit",
                                                          "flito_teacher_fm"]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, os.path.join(src, "src"))
sys.path.insert(0, os.path.join(src, "libraries", "plibs", "src"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PERTURB = float(os.environ.get("FLITO_PERTURB", "0"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class _Any(types.ModuleType):
    """A stand-in module whose every attribute is a MagicMock."""

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        from unittest.mock import MagicMock

        v = MagicMock(name=f"{self.__name__}.{n}")
        setattr(self, n, v)
        return v


def stub(name, path=None, mock=True, **attrs):
    m = _Any(name) if mock else types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__path__ = [path] if path is not None else []
    sys.modules[name] = m
    return m


p3 = stub("pytorch3d")
p3.ops = stub("pytorch3d.ops")
# TRELLIS without its packages' __init__ files (they import the whole pipeline: rembg, spconv, ...)
tdir = os.path.join(src, "third_party", "TRELLIS", "trellis")
stub("trellis", tdir, mock=False)
stub("trellis.models", os.path.join(tdir, "models"), mock=False)
stub("trellis.modules", os.path.join(tdir, "modules"), mock=False)
stub("trellis.modules.sparse", SparseTensor=object)  # MagicMock attributes (modules/utils.py lists sp.SparseConv3d)
stub("trellis.representations", os.path.join(tdir, "representations"), mock=False)
stub("trellis.representations.mesh", os.path.join(tdir, "representations", "mesh"), mock=False)
stub("kaolin", mock=False)
stub("kaolin.utils", mock=False)
stub("kaolin.utils.testing", mock=False, check_tensor=lambda *a, **k: True)
import lito.integrations  # noqa: E402  (a namespace package)

lito.integrations.trellis = stub("lito.integrations.trellis", os.path.join(src, "src", "lito", "integrations", "trellis"),
                                 mock=False)


def tolerant_import(name):
    """Imports name, standing in empty modules for missing optional dependencies."""
    import importlib

    for _ in range(30):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            print(f"{name}: standing in for missing {e.name}")
            parts_ = e.name.split(".")
            for i in range(1, len(parts_) + 1):
                if ".".join(parts_[:i]) not in sys.modules:
                    stub(".".join(parts_[:i]))
    raise RuntimeError(name)


ppoint = tolerant_import("plibs.ppoint")
PackedPoint = ppoint.PackedPoint


def cross_f32(packed_query_coord, packed_query, packed_kv_coord, packed_key, packed_value, **kw):
    assert len(packed_query_coord.seq_lens) == 1
    q, k, v = (t.unsqueeze(0).permute(0, 2, 1, 3) for t in (packed_query, packed_key, packed_value))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3)[0]


ppoint.cross_softmax_attention_with_packed_qkv_pytorch = cross_f32
point_decoder = tolerant_import("lito.models.point_decoder")
print("TRELLIS sparse head imported:", point_decoder.TRELLIS_IMPORTED, "(the lito head is used)")
sdf_mesh = tolerant_import("lito.models.sdf_mesh")
ssvae = tolerant_import("trellis.models.sparse_structure_vae")

t0 = time.time()
cpu = lambda t: t.detach().float().cpu().contiguous()  # noqa: E731
ref = load_file(os.path.join(ref_dir, "stages.safetensors"))
meta_path = os.path.join(out, "ref_more.json")
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
tk = torch.load(os.path.join(ckpt_dir, "lito_new.ckpt"), map_location="cpu", weights_only=False,
                mmap=True)["config"]["plm_config"]["params"]

base = os.path.join(trellis_dir, "ckpts", "ss_dec_conv3d_16l8_fp16")
args = json.load(open(base + ".json"))["args"]
args["use_fp16"] = False
ssd = ssvae.SparseStructureDecoder(**args)
ssd.load_state_dict({k: v.float() for k, v in load_file(base + ".safetensors").items()}, strict=True)
ssd = ssd.float().to(dev).eval()


def sub(sd, prefix):
    return {k[len(prefix):]: v.float() for k, v in sd.items() if k.startswith(prefix)}


@torch.no_grad()
def cells_of(sd, prefix, lat):
    """LiTo's voxel decoder and TRELLIS's structure decoder: (ss latent, logits, (n, 3) ijk along x, y, z)."""
    vd = point_decoder.SSLatentDecoder(**tk["voxel_decoder_config"]["params"])
    vd.load_state_dict(sub(sd, prefix), strict=True)
    vd = vd.to(dev).eval()
    ss = vd(lat.to(dev))["ss_latent"].float()
    del vd
    logits = ssd(ss)
    ijk = torch.nonzero((logits.sigmoid()[0, 0] >= 0.5).permute(2, 1, 0), as_tuple=False)
    return ss, logits, ijk


def save_meta():
    json.dump(meta, open(meta_path, "w"), indent=1)


if "mesh" in parts:
    sd = torch.load(os.path.join(ckpt_dir, "flito_1step.ckpt"), map_location="cpu", weights_only=False,
                    mmap=True)["state_dict"]
    lat = ref["latents"].to(dev)
    cfg = dict(tk["mesh_decoder_config"]["params"], sparse_impl="lito", conv_backend="torch")
    md = point_decoder.MeshDecoder_v2(**cfg)
    md.load_state_dict(sub(sd, "pretrained_tokenizer.mesh_decoder."), strict=True)
    md = md.to(dev).eval()
    sdf_mesh.drop_dense_grid(md)
    cap = {}
    md.perceiver.register_forward_hook(lambda mod, i, o: cap.__setitem__("perceived", o.detach().clone()))
    G = cfg["grid_size"]
    sources = {"original": ((ref["cells"] + 1) * (G / 2) - 0.5).round().long()}
    ft = torch.load(os.path.join(ckpt_dir, "lito_new_ft_voxel.ckpt"), map_location="cpu", weights_only=False,
                    mmap=True)["state_dict"]
    ss_ft, logits_ft, sources["finetuned"] = cells_of(ft, "voxel_decoder.", lat)
    del ft
    for name, ijk in sources.items():
        t1 = time.time()
        feats = sdf_mesh.network_features(mesh_decoder=md, fpoint_latent=lat, ijk=ijk, attn_backend="pytorch",
                                          autocast_dtype=None)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        tn = time.time() - t1
        mesh = sdf_mesh.extract_mesh(mesh_decoder=md, features=feats, crop=True, device=dev)
        tf = time.time() - t1 - tn
        o = {"ijk": ijk.int().cpu().contiguous(), "perceived": cpu(cap["perceived"].reshape(len(ijk), -1)),
             "coords": feats.coords[:, 1:].int().cpu().contiguous(), "feats": cpu(feats.feats),
             "vertices": cpu(mesh["vertices"]), "faces": mesh["faces"].int().cpu().contiguous()}
        if name == "finetuned":
            o.update(ss_latent=cpu(ss_ft), logits=cpu(logits_ft))
        save_file(o, os.path.join(out, f"mesh_{name}.safetensors"))
        meta[f"mesh_{name}"] = {"cells": len(ijk), "cubes": int(feats.feats.shape[0]),
                                "vertices": int(mesh["vertices"].shape[0]), "faces": int(mesh["faces"].shape[0]),
                                "network_s": round(tn, 2), "flexicubes_s": round(tf, 2)}
        print(name, meta[f"mesh_{name}"], f"at {time.time() - t0:.0f} s", flush=True)
        del feats, mesh
    del md, sd
    save_meta()
    torch.cuda.empty_cache() if dev.type == "cuda" else None

SpatialDinov2 = None
for name in [p for p in parts if p != "mesh"]:
    if SpatialDinov2 is None:
        SpatialDinov2 = tolerant_import("lito.models.dino").SpatialDinov2
        dit = tolerant_import("lito.models.dit")
        dit_imf = tolerant_import("lito.models.dit_imf")
        ode_solvers = tolerant_import("lito.odelibs.ode_solvers")
    t1 = time.time()
    ck = torch.load(os.path.join(ckpt_dir, name + ".ckpt"), map_location="cpu", weights_only=False, mmap=True)
    sd, hp = ck["state_dict"], ck["hyper_parameters"]
    print(name, "release", json.dumps(ck.get("release", {}).get("sampler")), "t_eps", hp["t_eps"], "cfg_scale",
          hp["cfg_scale"], flush=True)
    R = hp["cond_width_px"]
    pe = SpatialDinov2(model_type="dinov2_vitl14_reg", dino_layer_idxs=[4, 11, 17, 23], dino_normalize_tokens=False,
                       dino_normalize_concat_tokens=True, dino_use_cls=True, dino_use_registers=True,
                       learnable_model_type="linear",
                       learnable_model_params=dict(out_channels=1024, input_types=("rgb", "alpha"), add_layer_norm=False),
                       learnable_model_first_transforms_rgb=True, learnable_add_joint_layernorm=False,
                       width_px=R, height_px=R, resize_antialias=False)
    missing, unexpected = pe.load_state_dict(sub(sd, "patch_encoder."), strict=False)
    assert not unexpected and all(k.startswith("dinov2_model.") for k in missing), (missing[:5], unexpected[:5])
    pe = pe.to(dev).eval()
    with torch.no_grad():
        c = ref["cond_rgba"].to(dev)[None, None]
        rgb, al = c[..., :3], c[..., 3:4]
        cond = pe(premultiplied_rgb=(rgb * al).permute(0, 1, 4, 2, 3), xyz_w=None, plucker=None,
                  alpha=al.permute(0, 1, 4, 2, 3), H_c2w=None, intrinsic=None, drop_camera=None)["out_tokens"]
        cond = cond.reshape(1, -1, cond.shape[-1])
    del pe
    x0 = ref["noise"].to(dev)
    if PERTURB > 0:  # the sampler's own sensitivity: the noise moved by PERTURB relative RMS
        x0 = x0 + PERTURB * x0.std() * torch.randn(x0.shape, generator=torch.Generator().manual_seed(1)).to(dev)
    vp = dict(hp["velocity_estimator_config"]["params"], num_latent=hp["num_latent"], dim_latent=32)
    states = [x0]
    with torch.no_grad():
        if name == "flito_4step_mfinit":
            gen = dit_imf.MultiHeadFullSelfDiffusionTransformer(**vp)
            gen.load_state_dict(sub(sd, "velocity_estimator_ema.module."), strict=True)
            gen = gen.to(dev).eval()
            steps = 4
            ts = torch.linspace(hp["t_eps"], 1.0, steps + 1, dtype=torch.float, device=dev)
            one = torch.ones(1, device=dev)
            x = x0
            for i in range(steps):
                u = gen(tokens=x, t_start=ts[i].reshape(1), t_end=ts[i + 1].reshape(1), cfg_scale=one * hp["cfg_scale"],
                        cfg_start_time=one * 0, cfg_end_time=one, cond=cond, cond_drop_mask=None, modality_idxs=[0],
                        attn_backend=None)[0]
                x = x + (ts[i + 1] - ts[i]) * u.float()
                states.append(x)
            smp = dict(engine="imf", method="euler", steps=steps, cfg_scale=1.0)
        else:
            gen = dit.DiffusionTransformer(**vp)
            gen.init_positional_embedding()
            gen.load_state_dict(sub(sd, "velocity_estimator_ema.module."), strict=True)
            gen = gen.to(dev).eval()
            smp = dict(engine="fm", method="heun", steps=25, cfg_scale=3.0) if "teacher" in name else \
                dict(engine="fm", method="euler", steps=4, cfg_scale=1.0)
            use_cfg = smp["cfg_scale"] > 1.0
            xx, cc, drop = x0, cond, None
            if use_cfg:
                xx, cc = torch.cat([x0, x0]), torch.cat([cond, cond])
                drop = torch.tensor([False, True], device=dev)

            def func(t, x):
                t = t.expand(x.shape[0])
                if use_cfg:
                    return gen.forward_with_cfg(tokens=x, t=t, cond=cc, cond_drop_ids=drop, cfg_scale=smp["cfg_scale"])
                return gen(tokens=x, t=t, cond=cc, cond_drop_ids=drop)

            ts = torch.linspace(hp["t_eps"], 1, smp["steps"] + 1, device=dev)
            final, inter = ode_solvers.odeint(func=func, x0=xx, ts=ts, method=smp["method"], keep_freq=1)
            states = [s[:1].to(dev) for s in inter[1:]] if len(inter) > 1 else []
            states = [x0] + states + [final[:1]]
        lat = states[-1] * hp["latent_std"] + hp["latent_mean"]
    del gen
    _, _, ijk = cells_of(sd, "pretrained_tokenizer.voxel_decoder.", lat)
    del sd, ck
    save_file({"cond": cpu(cond), "noise": cpu(x0), "states": cpu(torch.cat(states, 0)), "latents": cpu(lat)},
              os.path.join(out, f"sampler_{name}.safetensors"))
    meta[name] = dict(smp, t_eps=hp["t_eps"], latent_mean=hp["latent_mean"], latent_std=hp["latent_std"],
                      cells=len(ijk), seconds=round(time.time() - t1, 1))
    print(name, meta[name], flush=True)
    save_meta()
    torch.cuda.empty_cache() if dev.type == "cuda" else None

meta.update(device=str(dev), torch=torch.__version__)
save_meta()
print("done", f"{time.time() - t0:.0f} s")
