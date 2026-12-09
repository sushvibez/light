"""Tiny-weight reference for Vocos (gemelo-ai/vocos, MIT).

Usage: python -I ref_vocos.py <light testdata dir> <vocos checkout>
       python -I ref_vocos.py <out dir> <vocos checkout> --real <vocos-mel-24khz folder>

Builds Vocos's VocosBackbone (ConvNeXt blocks) and ISTFTHead from its own
modules with small random weights (F32, CPU) and saves them with a random
mel input and the audio to <testdata>/vocos-tiny/<case>/ for the "center"
padding (vocos-mel-24khz, torch.istft) and the "same" padding (Vocos's own
overlap-add ISTFT).

The mel feature extractor is torchaudio's MelSpectrogram (center=True,
reflect padding, periodic Hann window, power 1, the checkpoint's stored
filterbank) followed by log(clip(x, 1e-5)). torchaudio is not installed
here, so it is written out with torch.stft (what torchaudio's Spectrogram
calls) and the filterbank buffer; the reference saves the mel of a clip
too.

With --real it loads charactr/vocos-mel-24khz (pytorch_model.bin) and runs
the mel of a 1 s chirp through the vocoder, and a random mel, for
models/vocos_test.go: <out dir>/ref.safetensors.
"""
import importlib.util
import json
import math
import os
import sys
import types

import torch
from safetensors.torch import save_file


def load_vocos(root):
    # heads.py imports two torchaudio helpers for its IMDCT heads; the
    # ISTFT head does not use them.
    ta = types.ModuleType("torchaudio")
    taf = types.ModuleType("torchaudio.functional")
    tafs = types.ModuleType("torchaudio.functional.functional")
    tafs._hz_to_mel = tafs._mel_to_hz = None
    ta.functional, taf.functional = taf, tafs
    sys.modules.update({"torchaudio": ta, "torchaudio.functional": taf, "torchaudio.functional.functional": tafs})
    # spectral_ops.py imports scipy.signal for the MDCT window only.
    sp = types.ModuleType("scipy")
    sp.signal = types.ModuleType("scipy.signal")
    sys.modules.update({"scipy": sp, "scipy.signal": sp.signal})
    pkg = types.ModuleType("vocos")
    pkg.__path__ = [os.path.join(root, "vocos")]
    sys.modules["vocos"] = pkg
    mods = {}
    for name in ("modules", "spectral_ops", "models", "heads"):
        spec = importlib.util.spec_from_file_location("vocos." + name, os.path.join(root, "vocos", name + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["vocos." + name] = m
        spec.loader.exec_module(m)
        mods[name] = m
    return mods


def mel(audio, fb, n_fft, hop):
    """torchaudio MelSpectrogram(power=1, center=True, pad_mode=reflect) + log clip."""
    win = torch.hann_window(n_fft)
    spec = torch.stft(audio, n_fft, hop, n_fft, win, center=True, pad_mode="reflect", normalized=False,
                      onesided=True, return_complex=True).abs()
    m = torch.matmul(spec.transpose(-1, -2), fb).transpose(-1, -2)
    return torch.log(torch.clip(m, min=1e-5))


def build(mods, cfg, seed):
    torch.manual_seed(seed)
    bb = mods["models"].VocosBackbone(input_channels=cfg["n_mels"], dim=cfg["dim"], intermediate_dim=cfg["intermediate_dim"],
                                      num_layers=cfg["num_layers"])
    head = mods["heads"].ISTFTHead(dim=cfg["dim"], n_fft=cfg["n_fft"], hop_length=cfg["hop_length"], padding=cfg["padding"])
    with torch.no_grad():
        for name, p in list(bb.named_parameters()) + list(head.named_parameters()):
            if name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif "norm" in name:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif "gamma" in name:
                p.copy_(0.5 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p[0].numel()))
    return bb.eval(), head.eval()


def run(bb, head, x):
    with torch.no_grad():
        return head(bb(x))


def real(out_dir, root, folder):
    import yaml
    mods = load_vocos(root)
    with open(os.path.join(folder, "config.yaml"), encoding="utf-8") as f:
        c = yaml.safe_load(f)
    fe, b, h = c["feature_extractor"]["init_args"], c["backbone"]["init_args"], c["head"]["init_args"]
    bb = mods["models"].VocosBackbone(**b).eval()
    head = mods["heads"].ISTFTHead(**h).eval()
    sd = torch.load(os.path.join(folder, "pytorch_model.bin"), map_location="cpu")
    bb.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("backbone.")})
    head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")})
    fb = sd["feature_extractor.mel_spec.mel_scale.fb"]
    sr = fe["sample_rate"]
    t = torch.arange(sr) / sr
    audio = (0.5 * torch.sin(2 * math.pi * (200 + 600 * t) * t))[None]
    m = mel(audio, fb, fe["n_fft"], fe["hop_length"])
    torch.manual_seed(3)
    rnd = torch.randn((1, b["input_channels"], 40)) - 3
    ref = {"audio": audio[0], "mel": m[0].contiguous(), "out": run(bb, head, m)[0].contiguous(),
           "random_mel": rnd[0], "random_out": run(bb, head, rnd)[0].contiguous()}
    os.makedirs(out_dir, exist_ok=True)
    save_file(ref, os.path.join(out_dir, "ref.safetensors"))
    print("vocos real", tuple(ref["mel"].shape), tuple(ref["out"].shape))


def main():
    if len(sys.argv) > 4 and sys.argv[3] == "--real":
        return real(sys.argv[1], sys.argv[2], sys.argv[4])
    mods = load_vocos(sys.argv[2])
    root = os.path.join(sys.argv[1], "vocos-tiny")
    for i, padding in enumerate(("center", "same")):
        cfg = dict(sample_rate=1600, n_mels=8, dim=16, intermediate_dim=32, num_layers=2, n_fft=16, hop_length=4,
                   padding=padding)
        bb, head = build(mods, cfg, 10 + i)
        d = os.path.join(root, padding)
        os.makedirs(d, exist_ok=True)
        torch.manual_seed(20 + i)
        fb = torch.rand((cfg["n_fft"] // 2 + 1, cfg["n_mels"])) * 0.3
        state = {"backbone." + k: v.contiguous() for k, v in bb.state_dict().items()}
        state.update({"head." + k: v.contiguous() for k, v in head.state_dict().items()})
        state["feature_extractor.mel_spec.mel_scale.fb"] = fb
        save_file(state, os.path.join(d, "model.safetensors"))
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1)
        audio = 0.5 * torch.randn((1, 150))
        m = mel(audio, fb, cfg["n_fft"], cfg["hop_length"])
        x = torch.randn((1, cfg["n_mels"], 30))
        ref = {"audio": audio[0], "mel": m[0].contiguous(), "random_mel": x[0], "random_out": run(bb, head, x)[0].contiguous(),
               "out": run(bb, head, m)[0].contiguous()}
        save_file(ref, os.path.join(d, "ref.safetensors"))
        print(padding, tuple(m.shape), tuple(ref["out"].shape), float(ref["random_out"].abs().mean()))


if __name__ == "__main__":
    main()
