"""Tiny-weight reference for SNAC (hubertsiuzdak/snac, MIT).

Usage: python -I ref_snac.py <light testdata dir> <snac checkout>
       python -I ref_snac.py <out dir> <snac checkout> --real <snac_24khz folder>

Builds SNAC from its own modules with small random configs (F32, CPU) and
saves weights (weight-norm parametrizations as the released checkpoints
store them), an input clip, the encoder latent, the codes and the decoded
audio to <testdata>/snac-tiny/<case>/. The decoder's noise blocks draw
from a recorded stream (noise.<i> for decoder block i) so Light can replay
it.

With --real it loads a released checkpoint folder (config.json,
pytorch_model.bin) and does the same on a 1 s chirp for
models/snac_real_test.go: <out dir>/ref.safetensors, ref.json.
"""
import importlib.util
import json
import math
import os
import sys
import types

import torch
from safetensors.torch import save_file


def load_snac(root):
    pkg = types.ModuleType("snac")
    pkg.__path__ = [os.path.join(root, "snac")]
    sys.modules["snac"] = pkg
    mods = {}
    for name in ("attention", "layers", "vq", "snac"):
        spec = importlib.util.spec_from_file_location("snac." + name, os.path.join(root, "snac", name + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["snac." + name] = m
        spec.loader.exec_module(m)
        mods[name] = m
    return mods


class NoiseRecorder:
    """Replaces NoiseBlock.forward: draws from a seeded generator and keeps
    each block's noise in call order."""

    def __init__(self, layers, seed):
        self.g = torch.Generator().manual_seed(seed)
        self.noise = []
        rec = self

        def forward(blk, x):
            B, C, T = x.shape
            n = torch.randn((B, 1, T), generator=rec.g)
            rec.noise.append(n[0, 0].clone())
            return x + n * blk.linear(x)

        layers.NoiseBlock.forward = forward


def randomize(m, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("alpha"):
                p.copy_(0.5 + torch.rand_like(p))
            elif name.endswith("original0"):  # weight-norm g
                p.copy_(0.2 + 0.2 * torch.rand_like(p))
            elif "codebook" in name:
                p.copy_(torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))


def run(mods, m, audio, seed):
    rec = NoiseRecorder(mods["layers"], seed)
    with torch.no_grad():
        x = m.preprocess(audio)
        z = m.encoder(x)
        _, codes = m.quantizer(z)
        out = m.decode(codes)
    t = {"audio": audio[0, 0].contiguous(), "latent": z[0].contiguous(), "out": out[0, 0].contiguous()}
    for i, c in enumerate(codes):
        t["codes.%d" % i] = c[0].to(torch.int64).contiguous()
    for i, n in enumerate(rec.noise):
        t["noise.%d" % i] = n.contiguous()
    return t


def save_model(m, cfg, d):
    os.makedirs(d, exist_ok=True)
    state = {k: v.contiguous() for k, v in m.state_dict().items()}
    save_file(state, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)


def real(out_dir, root, folder):
    mods = load_snac(root)
    m = mods["snac"].SNAC.from_pretrained(folder).float().eval()
    sr = m.sampling_rate
    t = torch.arange(sr) / sr
    audio = (0.5 * torch.sin(2 * math.pi * (200 + 600 * t) * t))[None, None]
    ref = run(mods, m, audio, 3)
    os.makedirs(out_dir, exist_ok=True)
    save_file(ref, os.path.join(out_dir, "ref.safetensors"))
    with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
        json.dump({"sampling_rate": sr, "samples": int(audio.shape[-1])}, f)
    print("snac real", tuple(ref["out"].shape), [tuple(ref["codes.%d" % i].shape) for i in range(m.n_codebooks)])


def main():
    if len(sys.argv) > 4 and sys.argv[3] == "--real":
        return real(sys.argv[1], sys.argv[2], sys.argv[4])
    root = os.path.join(sys.argv[1], "snac-tiny")
    mods = load_snac(sys.argv[2])
    cases = {
        # The released 24 kHz layout: depthwise, noise, no attention.
        "dw": dict(sampling_rate=24000, encoder_dim=4, encoder_rates=[2, 3, 2], decoder_dim=32,
                   decoder_rates=[2, 3, 2], attn_window_size=None, codebook_size=32, codebook_dim=8,
                   vq_strides=[4, 2, 1], noise=True, depthwise=True),
        # 32 / 44 kHz features: local windowed attention (two heads in the
        # decoder); plain convolutions here to cover that path too.
        "attn": dict(sampling_rate=24000, encoder_dim=16, encoder_rates=[2, 2], decoder_dim=128,
                     decoder_rates=[2, 2], attn_window_size=4, codebook_size=32, codebook_dim=4,
                     vq_strides=[2, 1], noise=True, depthwise=False),
    }
    for i, (name, cfg) in enumerate(cases.items()):
        m = mods["snac"].SNAC(**cfg).float().eval()
        randomize(m, 10 + i)
        d = os.path.join(root, name)
        save_model(m, cfg, d)
        torch.manual_seed(20 + i)
        audio = 0.5 * torch.randn((1, 1, 150))
        ref = run(mods, m, audio, 30 + i)
        save_file(ref, os.path.join(d, "ref.safetensors"))
        print(name, tuple(ref["latent"].shape), [tuple(ref["codes.%d" % j].shape) for j in range(m.n_codebooks)],
              tuple(ref["out"].shape), float(ref["out"].abs().mean()))


if __name__ == "__main__":
    main()
