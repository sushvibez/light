#!/usr/bin/env python3
"""DeFormer tiny references (torch, CPU, F32) for models/deformer_test.go.

    python -I scripts/verify/ref_deformer_tiny.py <DeFormer checkout> models/testdata/deformer-tiny

<DeFormer checkout> is github.com/facebookresearch/DeFormer (4799017); its
deformer/ package is imported as it is (only deformer.model and
deformer.inference are used; no torchaudio or soundfile needed).

Writes a seeded tiny release checkpoint in the release format
(deformer_tiny.pt: {"format_version", "config", "model"}, written by the
release's own export_checkpoint and read back with load_model): 12 slots,
nfft 64, hop 16, 400-sample windows, three levels (dims 4, 8, 16, 24), one
De-Mix layer of width 128 (two heads). The zero-initialised residual
branches get random weights so every path carries signal. Then ref.safetensors:

  mix                   one window (1, 2, 400)
  spec                  the model's STFT of the padded window (1, 4, 33, 28)
  latent                the encoder output (1, 24, Fr, 28)
  skip<i>               encoder level i's skip
  slots                 De-Mix output (1, 12, Fr, 28, 24)
  stems_spec            decoder output (12, 4, 33, 28)
  stems                 the model's stems (1, 12, 2, 400)
  song<j> / sep<j>      Separator.separate_tensor runs (see ref.json):
                        song (2, n) and stems (12, 2, n)
"""
import json, os, sys

import torch
from safetensors.torch import save_file

src, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
from deformer.inference import Separator, export_checkpoint, load_model  # noqa: E402
from deformer.model import DeFormer, DeFormerConfig  # noqa: E402

os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
cfg = DeFormerConfig(sample_rate=8000, segment_samples=400, dims=[4, 8, 16, 24], nfft=64, hop_size=16,
                     slot_width=128, n_demix_layers=1, mlp_ratio=1.0)
model = DeFormer(cfg)
with torch.no_grad():
    for name, p in model.named_parameters():
        p.add_(torch.randn_like(p) * 0.05)
ckpt = os.path.join(out, "deformer_tiny.pt")
export_checkpoint(model, ckpt)
model = load_model(ckpt)

refs = {}
mix = torch.randn(1, 2, cfg.segment_samples) * 0.3
with torch.no_grad():
    spec = model._stft(torch.nn.functional.pad(mix, (0, cfg.stft_padding())))
    latent, levels = model._encode(spec)
    slots = model.bottleneck(latent)
    stems_spec = model._decode(slots.permute(0, 1, 4, 2, 3).flatten(0, 1), levels, model.n_slots)
    stems = model(mix)
refs.update(mix=mix, spec=spec, latent=latent, slots=slots, stems_spec=stems_spec, stems=stems)
for i, (skip, _, _) in enumerate(levels):
    refs[f"skip{i}"] = skip

runs = [dict(n=1500, overlap=0.5, batch_size=1), dict(n=1234, overlap=0.25, batch_size=3),
        dict(n=300, overlap=0.5, batch_size=1)]
for j, r in enumerate(runs):
    song = torch.randn(2, r["n"]) * 0.3
    sep = Separator(model, overlap=r["overlap"], batch_size=r["batch_size"])
    r["starts"] = sep._window_starts(max(r["n"], cfg.segment_samples))
    refs[f"song{j}"] = song
    refs[f"sep{j}"] = sep.separate_tensor(song)

save_file({k: v.contiguous().float() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
with open(os.path.join(out, "ref.json"), "w") as f:
    json.dump({"runs": runs, "sources": cfg.sources}, f, indent=1)
for k, v in refs.items():
    print(k, tuple(v.shape), f"{v.abs().max().item():.4g}")
