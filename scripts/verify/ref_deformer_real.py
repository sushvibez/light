#!/usr/bin/env python3
"""DeFormer real-weight references (torch, F32) for models/deformer_real_test.go.

    python -I scripts/verify/ref_deformer_real.py <DeFormer checkout> <checkpoint.pt> <song.wav> <out dir> [seconds]

<DeFormer checkout> is github.com/facebookresearch/DeFormer (4799017);
<checkpoint.pt> a release checkpoint (deformer_paper.pt, deformer_paper_adv.pt,
...); <song.wav> a 16-bit PCM WAV at 44.1 kHz (stereo, or mono duplicated).
The first `seconds` (default 10) of the song are separated in float32 on the
CPU (no autocast) with the release's Separator (overlap 0.5). Writes
ref.safetensors in <out dir>:

  song                  the excerpt (2, n)
  w0.spec/latent/slots  the first window's STFT, encoder output, De-Mix output
  w0.stems              the first window's stems (12, 2, 176400)
  sep                   Separator.separate_tensor(song) (12, 2, n)
"""
import os, sys, wave

import numpy as np
import torch
from safetensors.torch import save_file

src, ckpt, wav_path, out = sys.argv[1:5]
seconds = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
sys.path.insert(0, src)
from deformer.inference import Separator, load_model  # noqa: E402

torch.set_grad_enabled(False)
model = load_model(ckpt)
cfg = model.cfg
with wave.open(wav_path) as w:
    assert w.getsampwidth() == 2 and w.getframerate() == cfg.sample_rate, (w.getsampwidth(), w.getframerate())
    ch = w.getnchannels()
    x = np.frombuffer(w.readframes(int(seconds * cfg.sample_rate)), dtype="<i2").astype(np.float32) / 32768
song = torch.from_numpy(x.reshape(-1, ch).T.copy())
if song.shape[0] == 1:
    song = song.repeat(2, 1)

seg = cfg.segment_samples
mix = song[None, :, :seg]
spec = model._stft(torch.nn.functional.pad(mix, (0, cfg.stft_padding())))
latent, levels = model._encode(spec)
slots = model.bottleneck(latent)
stems = model(mix)[0]
sep = Separator(model, overlap=0.5).separate_tensor(song)

os.makedirs(out, exist_ok=True)
refs = {"song": song, "w0.spec": spec, "w0.latent": latent, "w0.slots": slots, "w0.stems": stems, "sep": sep}
save_file({k: v.contiguous().float() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
for k, v in refs.items():
    print(k, tuple(v.shape), f"{v.abs().max().item():.4g}")
