"""Tiny-weight reference for Vidu S3 Editing Mini (shengshu-ai/Vidu-S3).

Usage: python -I ref_vidu_s3.py <light diffusion/testdata dir> <Vidu-S3 checkout>

Builds Vidu's own classes from <checkout>/engine with small random configs
(F32, CPU) and saves weights, inputs, noise and outputs to
<testdata>/vidu-s3-tiny/:

  backbone/, backbone_int8/   ViduS3DenseBackbone (Mini, editing) checkpoints,
                              BF16-layout and groupwise W8A8 ("quantized")
  refiner/                    ViduS3DenseRefiner (editing, W8A8)
  wan_vae.safetensors         Wan2.2 VAE encoder in the original Wan names
  lightvae.safetensors        LightVAE (pruned decoder), EMA key format
  backbone_ref.safetensors    five chunks with KV eviction (sink 1, window 2)
  refiner_ref.safetensors     two refiner chunks (first, then with an HR reference)
  vae_ref.safetensors         encode, single-image encode, streaming decode
  edit_ref.safetensors        one short edit end to end (9 frames, 2 references)
  cases.json                  the configs

Vidu's kernels are CUDA-only (Triton RoPE / W8A8 / refiner affine, Flash and
Sage attention); this script swaps them for PyTorch versions that follow the
kernels' F32 arithmetic (see the stubs below), runs the models with F32
activations instead of BF16 (torch.bfloat16 is aliased to F32 only while
constructing them), and patches two CUDA-only lines of the refiner's source
(its CUDA device check and the CUDA-graph forward). Everything else is
Vidu's code as released.
"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import types

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(0)
torch.set_grad_enabled(False)
BF16 = torch.bfloat16


def bf16_values(state):
    """Round float weights to BF16 values (the real checkpoints' type) and
    return the copy saved to disk, F32 weights as BF16, to halve the files."""
    out = {}
    for k, v in state.items():
        if v.dtype == torch.float32 and not k.endswith("weight_scale"):
            v.copy_(v.to(BF16).float())
            out[k] = v.to(BF16).contiguous()
        else:
            out[k] = v.contiguous()
    return out

# --- PyTorch stand-ins for Vidu's CUDA kernels --------------------------------


class RotaryPhases(tuple):
    def __new__(cls, cos, sin, widths):
        return super().__new__(cls, (cos, sin, widths))

    cos = property(lambda s: s[0])
    sin = property(lambda s: s[1])
    widths = property(lambda s: s[2])


def _frequency(local, inv_width, mode):
    index = local.to(torch.float32)
    if mode == "exp2":
        return torch.exp2((-16.0 * index) * inv_width)
    if mode == "pow":
        return 1.0 / torch.pow(torch.tensor(256.0), (2.0 * index) * inv_width)
    return torch.exp(((-2.0 * index) * inv_width) * math.log(256))


def video_rotary(grids, start, head_dim, device, *, mode, pinned=False):
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    ts, ys, xs = [], [], []
    frame_start = start
    for frames, height, width in grids:
        n = frames * height * width
        local = torch.arange(n)
        ts.append(torch.zeros(n, dtype=torch.long) if pinned else local // (height * width) + frame_start)
        ys.append((local // width) % height)
        xs.append(local % width)
        frame_start += frames
    pos = [torch.cat(v).to(torch.float32) for v in (ts, ys, xs)]
    cols = []
    for axis, w in enumerate(widths):
        local = torch.arange(w // 2)
        inv = torch.tensor(1.0 / w, dtype=torch.float32)
        cols.append(pos[axis][:, None] * _frequency(local, inv, mode)[None, :])
    angle = torch.cat(cols, dim=1)
    return RotaryPhases(torch.cos(angle), torch.sin(angle), widths)


def temporal_rotary(start, length, dim, device, *, mode, interpolation=1.0, dtype=torch.float32):
    pos = (torch.arange(length) + start).to(torch.float32) * (1.0 / interpolation)
    local = torch.arange(dim // 2)
    inv = torch.tensor(1.0 / dim, dtype=torch.float32)
    angle = pos[:, None] * _frequency(local, inv, mode)[None, :]
    return RotaryPhases(torch.cos(angle).to(dtype), torch.sin(angle).to(dtype), (dim,))


def apply_rotary(x, phases, *, fused=False, low_precision=False, output_dtype=None):
    cos, sin, widths = phases
    rot = sum(widths)
    cols, partner, sign = [], [], []
    start = 0
    for w in widths:
        for l in range(w):
            cols.append(start // 2 + l % (w // 2))
            if l < w // 2:
                partner.append(start + l + w // 2)
                sign.append(-1.0)
            else:
                partner.append(start + l - w // 2)
                sign.append(1.0)
        start += w
    c = cos.float()[:, cols]
    s = sin.float()[:, cols]
    xf = x.float()
    if x.ndim == 3:  # [T, H, D]
        c, s = c[:, None, :], s[:, None, :]
    else:  # [B, H, T, D]
        c, s = c[None, None], s[None, None]
    sign = torch.tensor(sign)
    value = xf[..., :rot] * c + (xf[..., partner] * sign) * s
    out = torch.cat((value, xf[..., rot:]), dim=-1)
    return out.to(output_dtype or x.dtype)


def _quantize(flat, group):
    m, k = flat.shape
    v = flat.float().reshape(m, k // group, group)
    amax = v.abs().amax(dim=-1)
    scale = torch.clamp(amax, min=1.0e-6) * (1.0 / 127.0)
    q = torch.round(v / scale[..., None]).clamp(-127, 127)
    return q, scale


def _int8_matmul(q, scale, weight, weight_scale):
    m, groups, group = q.shape
    n = weight.shape[0]
    w = weight.float().reshape(n, groups, group)
    acc = torch.zeros(m, n)
    for g in range(groups):
        dot = q[:, g] @ w[:, g].T
        acc = acc + dot * (scale[:, g:g + 1] * weight_scale[None, :, g])
    return acc


def int8_linear(x, weight, weight_scale):
    k = x.shape[-1]
    groups = weight_scale.shape[1]
    q, s = _quantize(x.reshape(-1, k), k // groups)
    out = _int8_matmul(q, s, weight, weight_scale)
    return out.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])


def refiner_affine(x, modulation, residual=None, *, selector=None):
    value = x.float()
    inverse = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
    mod = modulation if selector is None else modulation[selector]
    out = (value * inverse * mod).to(x.dtype)
    if residual is not None:
        out = (residual.float() + out.float()).to(x.dtype)
    return out


def refiner_swiglu(x, mlp):
    packed = mlp.linear_fc1(x)
    gate, up = packed.chunk(2, dim=-1)
    gate = gate.float()
    hidden = (gate / (1.0 + torch.exp(-gate)) * up.float()).to(x.dtype)
    fc2 = mlp.linear_fc2
    out = int8_linear(hidden, fc2.weight, fc2.weight_scale)
    return out if fc2.bias is None else out + fc2.bias


def _attention(q, k, v):  # [B, S, H, D]
    out = F.scaled_dot_product_attention(q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2))
    return out.transpose(1, 2).to(q.dtype)


def flash_attn_func(q, k, v, causal=False):
    assert not causal
    return _attention(q, k, v)


def sage(q, k, v, *, tensor_layout="NHD", **_):
    if tensor_layout == "HND":
        return _attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    return _attention(q, k, v)


def install_stubs(root):
    def package(name, path):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m

    package("engine", os.path.join(root, "engine"))
    package("engine.transformer", os.path.join(root, "engine", "transformer"))
    package("engine.transformer.modules", os.path.join(root, "engine", "transformer", "modules"))
    package("engine.transformer.models", os.path.join(root, "engine", "transformer", "models"))
    package("engine.transformer.triton_ops", os.path.join(root, "engine", "transformer", "triton_ops"))
    package("engine.video_vae", os.path.join(root, "engine", "video_vae"))
    package("engine.video_vae.wvae", os.path.join(root, "engine", "video_vae", "wvae"))
    fa = types.ModuleType("flash_attn")
    fa.flash_attn_func = flash_attn_func
    sys.modules["flash_attn"] = fa
    sa = types.ModuleType("sageattention")
    sa.sageattn_qk_int8_pv_fp8_cuda = sage
    sa.sageattn_qk_int8_pv_fp8_cuda_sm90 = sage
    sys.modules["sageattention"] = sa
    rope = types.ModuleType("engine.transformer.triton_ops.rope")
    rope.RotaryPhases, rope.video_rotary, rope.temporal_rotary, rope.apply_rotary = (
        RotaryPhases, video_rotary, temporal_rotary, apply_rotary)
    sys.modules[rope.__name__] = rope
    i8 = types.ModuleType("engine.transformer.triton_ops.int8")
    i8.int8_linear = int8_linear
    sys.modules[i8.__name__] = i8
    ra = types.ModuleType("engine.transformer.triton_ops.refiner_affine")
    ra.refiner_affine = refiner_affine
    sys.modules[ra.__name__] = ra
    rs = types.ModuleType("engine.transformer.triton_ops.refiner_swiglu")
    rs.refiner_swiglu = refiner_swiglu
    sys.modules[rs.__name__] = rs


def load_module(root, name, patches=()):
    path = os.path.join(root, *name.split(".")) + ".py"
    with open(path, encoding="utf-8") as f:
        source = f.read()
    for old, new in patches:
        if old not in source:
            raise RuntimeError(f"{name}: patch target not found: {old!r}")
        source = source.replace(old, new)
    spec = importlib.util.spec_from_loader(name, loader=None, origin=path)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = path
    sys.modules[name] = m
    exec(compile(source, path, "exec"), m.__dict__)
    return m


# --- random weights ------------------------------------------------------------


def fill(state):
    """Random values for a state dict, in place; returns the saved copy."""
    out = {}
    for name, t in state.items():
        if t.dtype == torch.int8:
            v = torch.randint(-127, 128, t.shape, dtype=torch.int8)
        elif name.endswith("weight_scale"):
            k = t.shape[1] * (state[name[:-len("_scale")]].shape[1] // t.shape[1])
            v = (1 + 0.3 * torch.rand(t.shape)) / (73.0 * math.sqrt(k))
        elif "layernorm" in name or name.endswith("patch_embed.1.weight") or name.endswith("gamma") or "norm" in name and name.endswith("weight"):
            v = 1 + 0.2 * torch.randn(t.shape)
        elif name.endswith("bias"):
            v = 0.05 * torch.randn(t.shape)
        elif t.ndim >= 2:
            fan = t[0].numel()
            v = torch.randn(t.shape) / math.sqrt(fan)
        else:
            v = torch.randn(t.shape)
        out[name] = v.to(t.dtype).contiguous()
    return out


class F32:
    """Alias torch.bfloat16 to F32 while Vidu's BF16-only classes are built."""

    def __enter__(self):
        self.saved = torch.bfloat16
        torch.bfloat16 = torch.float32

    def __exit__(self, *a):
        torch.bfloat16 = self.saved


def build(module, cls, cfg, out_dir, **kw):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    save_file({"placeholder": torch.zeros(1)}, os.path.join(out_dir, "model.safetensors"))
    saved = {}

    def load_weights(model, path, **_):
        state = fill(model.state_dict())
        saved.update(bf16_values(state))
        model.load_state_dict(state, strict=True, assign=True)

    module.load_weights = load_weights
    with F32():
        m = cls(path=out_dir, device="cpu", **kw)
    assert m.dtype == torch.float32
    save_file(saved, os.path.join(out_dir, "model.safetensors"))
    return m


# --- VAE helpers -----------------------------------------------------------------


def lightvae_state(decoder, conv2):
    out = {}
    for prefix, module in (("decoder", decoder), ("conv2", conv2)):
        for key, v in module.state_dict().items():
            out["model_ema." + f"ae.student.{prefix}.{key}".replace(".", "")] = v.to(BF16).contiguous()
    return out


def main(testdata, root):
    # transformers first: the flash_attn stub below would confuse its probes.
    from transformers import T5GemmaConfig, T5GemmaEncoderModel
    from transformers.models.t5gemma.configuration_t5gemma import T5GemmaModuleConfig

    out = os.path.join(testdata, "vidu-s3-tiny")
    os.makedirs(out, exist_ok=True)
    install_stubs(root)
    load_module(root, "engine.transformer.base")
    load_module(root, "engine.transformer.parallel")
    load_module(root, "engine.transformer.modules.quantized")
    att = types.ModuleType("engine.transformer.modules.attention")
    att.sage_attention = sage
    sys.modules[att.__name__] = att
    load_module(root, "engine.transformer.modules.layers")
    load_module(root, "engine.transformer.modules.dense")
    load_module(root, "engine.transformer.modules.refiner")
    load_module(root, "engine.transformer.models.weights")
    db = load_module(root, "engine.transformer.models.dense_backbone")
    dr = load_module(root, "engine.transformer.models.dense_refiner", patches=[
        ('if self.device.type != "cuda":', "if False:"),
        ("velocity = self.forward_cuda_graph(state, audio, first=first)",
         "velocity = self.forward_with_positions(state, audio, self.prepare_positions(state, audio))"),
    ])
    load_module(root, "engine.video_vae.wvae.base")
    wan = load_module(root, "engine.video_vae.wvae.wan2_2")
    base = sys.modules["engine.transformer.base"]

    C = 16
    hidden, heads, layers, ffn = 128, 4, 2, 128  # W8A8 groups: 128 (fc1), 64
    text_dim, caption = 32, 24
    bb_cfg = {"hidden_size": hidden, "video_channels": C, "num_attention_heads": heads, "num_layers": layers,
              "ffn_hidden_size": ffn, "gemm_backend": "bf16", "task": "editing", "text_dim": text_dim,
              "caption_length": caption}
    cases = {"channels": C, "backbone": bb_cfg}

    # ---- backbone: five chunks, sink 1 + window 2 (evicts from chunk 4) -----
    h, w, T = 3, 4, 5
    prompt = torch.randn(1, 10, text_dim)
    mask = torch.ones(1, 10, dtype=torch.long)
    mask[0, 8:] = 0
    source = torch.randn(1, C, T, h, w)
    refs = (torch.randn(1, C, 1, 2, 3), torch.randn(1, C, 1, 3, 3))
    seed = 7
    bref = {"source": source, "prompt": prompt, "mask": mask.float(), "ref0": refs[0], "ref1": refs[1]}
    for tag, backend in (("bf16", "bf16"), ("int8", "int8")):
        cfg = dict(bb_cfg, gemm_backend=backend)
        torch.manual_seed(1)
        m = build(db, db.ViduS3DenseBackbone, cfg, os.path.join(out, "backbone" if tag == "bf16" else "backbone_int8"),
                  task="editing", gemm_backend=backend, sink_frame_num=1, kv_cache_max_frames=3)
        g = torch.Generator().manual_seed(seed)
        req = base.ViduS3EditingBackboneRequest(source_latent=source, prompt=prompt, prompt_mask=mask,
                                                reference_latents=refs, seed=seed, mode="prefill")
        for i in range(T):
            noise = torch.randn((h * w, C), generator=g, dtype=torch.float32)
            o = m.infer(req).video_latent
            bref[f"{tag}_out{i}"] = o.contiguous()
            if tag == "bf16":
                bref[f"noise{i}"] = noise.T.reshape(1, C, 1, h, w).contiguous()
            req = base.ViduS3EditingBackboneRequest(source_latent=source, seed=seed, mode="decode")
    save_file(bref, os.path.join(out, "backbone_ref.safetensors"))
    cases["backbone_case"] = {"chunks": T, "sink_frames": 1, "cache_frames": 3, "seed": seed}

    # ---- refiner (W8A8) -----------------------------------------------------
    rf_cfg = {"hidden_size": hidden, "video_channels": C, "num_attention_heads": heads, "num_layers": layers,
              "ffn_hidden_size": ffn, "gemm_backend": "int8", "task": "editing",
              "upscaler_channels": 32, "upscaler_blocks": 1}
    cases["refiner"] = rf_cfg
    torch.manual_seed(2)
    refiner = build(dr, dr.ViduS3DenseRefiner, rf_cfg, os.path.join(out, "refiner"), task="editing", gemm_backend="int8")

    def refiner_noise(seed, index, shape):
        key = f"astra-windowed-refiner-v1:{seed}:{index}".encode("ascii")
        noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
        g = torch.Generator().manual_seed(noise_seed)
        return torch.randn(shape, generator=g, dtype=torch.float32)

    rref = {}
    lr = [torch.randn(1, C, 1, h, w) for _ in range(2)]
    hr_ref = torch.randn(1, C, 1, 2 * h, 2 * w)
    rseed = 5
    for i in range(2):
        reference = None if i == 0 else hr_ref
        req = base.ViduS3EditingRefinerRequest(lr[i], reference, i, rseed)
        rref[f"lr{i}"] = lr[i]
        rref[f"noise{i}"] = refiner_noise(rseed, i, (C, 2 * h, 2 * w)).reshape(1, C, 1, 2 * h, 2 * w)
        rref[f"out{i}"] = refiner.infer(req).video_latent.contiguous()
    rref["hr_ref"] = hr_ref
    # The upscaler alone, on a two-frame window.
    window = torch.cat(lr, dim=2)
    rref["up_in"] = window
    rref["up_out"] = refiner.upscaler(window).contiguous()
    save_file(rref, os.path.join(out, "refiner_ref.safetensors"))
    cases["refiner_case"] = {"seed": rseed}

    # ---- VAE: Wan2.2 encoder + LightVAE decoder ----------------------------
    vdim, ddim, rate = 4, 16, 0.75
    pruned = max(1, int(round(ddim * (1 - rate))))
    torch.manual_seed(3)
    vae = wan.WanVAE_(dim=vdim, dec_dim=pruned, z_dim=C, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                      attn_scales=[], temperal_downsample=[False, True, True]).float().eval()
    for name, p in vae.named_parameters():
        if name.endswith("gamma"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.copy_(0.05 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / math.sqrt(p[0].numel()))
    for p in vae.parameters():
        p.copy_(p.to(BF16).float())
    mean = 0.2 * torch.randn(C)
    std = 0.5 + torch.rand(C)
    scale = [mean, 1.0 / std]
    cases["vae"] = {"dim": vdim, "dec_dim": pruned, "z_dim": C, "mean": mean.tolist(), "std": std.tolist()}
    enc_state = {k: v.to(BF16).contiguous() for k, v in vae.state_dict().items() if not k.startswith(("decoder.", "conv2."))}
    save_file(enc_state, os.path.join(out, "wan_vae.safetensors"))
    save_file(lightvae_state(vae.decoder, vae.conv2), os.path.join(out, "lightvae.safetensors"))

    def encode(x):
        return vae.encode(x, scale)

    stream = {"first": True}

    def decode_init():
        vae.decode_streaming_init(scale)

    def decode_chunk(z):
        return vae.decode_streaming_chunk(z).clamp(-1, 1)

    eh, ew = 2, 3
    H, W = 16 * eh, 16 * ew
    tt = torch.linspace(0, 1, 9)[None, None, :, None, None]
    yy = torch.linspace(-1, 1, H)[None, None, None, :, None]
    xx = torch.linspace(-1, 1, W)[None, None, None, None, :]
    chans = torch.tensor([0.0, 1.0, 2.0])[None, :, None, None, None]
    pixels = torch.sin(3 * xx + 2 * yy + 4 * tt + chans) * 0.8 + 0.1 * torch.randn(1, 3, 9, H, W)
    pixels = pixels.clamp(-1, 1)
    vref = {"pixels": pixels.contiguous()}
    vref["latent"] = encode(pixels).contiguous()
    image = pixels[:, :, :1].contiguous()
    vref["image_latent"] = encode(image).contiguous()
    decode_init()
    z = vref["latent"]
    for i in range(z.shape[2]):
        vref[f"decoded{i}"] = decode_chunk(z[:, :, i:i + 1]).contiguous()
    vae.decode_streaming_finish()
    save_file(vref, os.path.join(out, "vae_ref.safetensors"))

    # ---- one short edit end to end -----------------------------------------
    # validate_transformers.py's Editing flow: encode the source clip and the
    # references, the backbone chunk by chunk (prefill then decode), the
    # refiner one LR frame at a time with the last decoded frame re-encoded
    # as its HR reference, LightVAE streaming decode.
    torch.manual_seed(4)
    eseed = 11
    # Same weights as the backbone test (build seeded again with 1), Vidu's
    # default cache (sink 1, 7 frames).
    torch.manual_seed(1)
    backbone = build(db, db.ViduS3DenseBackbone, bb_cfg, os.path.join(out, "backbone"), task="editing",
                     gemm_backend="bf16")
    ref_images = [torch.rand(1, 3, 1, 32, 48) * 2 - 1, torch.rand(1, 3, 1, 48, 48) * 2 - 1]
    eref = {"image0": ref_images[0], "image1": ref_images[1], "prompt": prompt, "mask": mask.float()}
    source_latent = encode(pixels)
    references = tuple(encode(im) for im in ref_images)
    eref["source_latent"] = source_latent.contiguous()
    g = torch.Generator().manual_seed(eseed)
    req = base.ViduS3EditingBackboneRequest(source_latent=source_latent, prompt=prompt, prompt_mask=mask,
                                            reference_latents=references, seed=eseed, mode="prefill")
    low = []
    for i in range(source_latent.shape[2]):
        noise = torch.randn((eh * ew, C), generator=g, dtype=torch.float32)
        eref[f"bnoise{i}"] = noise.T.reshape(1, C, 1, eh, ew).contiguous()
        low.append(backbone.infer(req).video_latent)
        eref[f"low{i}"] = low[-1].contiguous()
        req = base.ViduS3EditingBackboneRequest(source_latent=source_latent, seed=eseed, mode="decode")
    refiner.reset()
    reference, start, frames = None, 0, []
    decode_init()
    for i, window in enumerate(low):
        eref[f"rnoise{i}"] = refiner_noise(eseed, start, (C, 2 * eh, 2 * ew)).reshape(1, C, 1, 2 * eh, 2 * ew)
        refined = refiner.infer(base.ViduS3EditingRefinerRequest(window, reference, start, eseed)).video_latent
        eref[f"refined{i}"] = refined.contiguous()
        out_frames = decode_chunk(refined)
        frames.append(out_frames)
        if i + 1 < len(low):
            reference = encode(out_frames[:, :, -1:])
            eref[f"feedback{i}"] = reference.contiguous()
        start += window.shape[2]
    vae.decode_streaming_finish()
    eref["frames"] = torch.cat(frames, dim=2).contiguous()
    save_file(eref, os.path.join(out, "edit_ref.safetensors"))
    cases["edit"] = {"seed": eseed}

    # ---- text encoder: T5Gemma's encoder (transformers' own class) ---------
    # Vidu's T5GemmaTextEncoder reads last_hidden_state of the encoder half.
    # A window of 4 on 10 tokens checks the bidirectional sliding mask.
    torch.manual_seed(6)
    mod = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
               num_key_value_heads=1, head_dim=16, query_pre_attn_scalar=16, sliding_window=4,
               attn_logit_softcapping=50.0, final_logit_softcapping=30.0, max_position_embeddings=64,
               layer_types=["sliding_attention", "full_attention"])
    tcfg = T5GemmaConfig(encoder=T5GemmaModuleConfig(**mod), decoder=T5GemmaModuleConfig(**mod),
                         is_encoder_decoder=False)
    tcfg._attn_implementation = "eager"
    enc = T5GemmaEncoderModel(tcfg).float().eval()
    for name, p in enc.named_parameters():
        if "norm" in name:
            p.copy_(0.2 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
    tdir = os.path.join(out, "t5gemma")
    enc.save_pretrained(tdir, safe_serialization=True)
    ids = torch.randint(0, 64, (1, 10))
    hidden = enc(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
    save_file({"ids": ids.to(torch.int64), "hidden": hidden.contiguous()}, os.path.join(out, "t5gemma_ref.safetensors"))
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    total = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(out) for fn in fns)
    print(f"wrote {out}: {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
