"""Tiny-weight reference for Light's ACE Music audio decoder.

Builds EAR_VAE2's SpecDecoder from the ACE Music V1 Flash code (Apache-2.0)
with a small width and random weights, saves it in the release's folded
layout, and records what the release's own loader and streaming decoder
produce: one chunk's left and right spectra and a whole multi-chunk decode.

Usage: python -I ref_ace_music_decoder.py <ace-music-code-dir> <out-dir>

<ace-music-code-dir> is a checkout of github.com/ACE-Music/ACE-Music-V1-Flash
(the directory that holds the acemusic package).
"""

import json
import os
import sys
from pathlib import Path

os.environ["ACEMUSIC_COMPILE"] = "0"
os.environ["ACEMUSIC_DECODER_HALF"] = "0"

import numpy as np
import torch
from safetensors.torch import save_file

code, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(code))
from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder  # noqa: E402
from acemusic.backend.pytorch.audio_decoder_model import (  # noqa: E402
    SnakeBeta1d,
    SnakeBeta2d,
    SpecDecoder,
)

torch.manual_seed(0)
WIDTH = 4
model = SpecDecoder(C0=WIDTH)
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith(("alpha", "beta")):
            p.copy_(torch.randn_like(p) * 0.3)
        elif name.endswith("bias"):
            p.copy_(torch.randn_like(p) * 0.05)
        elif name.endswith("original0"):  # weight-norm magnitude
            p.copy_(torch.rand_like(p) * 0.5 + 0.5)
        else:
            p.copy_(torch.randn_like(p))

# The release's folded layout (audio_decoder._load_folded undoes it).
state = {}
for name, module in model.named_modules():
    if isinstance(module, (SnakeBeta1d, SnakeBeta2d)):
        state[name + ".alpha"] = torch.exp(module.alpha.detach())
        state[name + ".inverse_beta"] = 1.0 / (torch.exp(module.beta.detach()) + 1e-9)
    elif isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
        w = module.weight.detach()
        if isinstance(module, torch.nn.ConvTranspose2d):
            w = w.permute(1, 2, 3, 0)
        elif w.shape[2:].numel() == 1:
            w = w.reshape(w.shape[0], w.shape[1])
        else:
            w = w.permute(0, 2, 3, 1)
        state[name + ".weight"] = w.contiguous().float()
        state[name + ".bias"] = module.bias.detach().float()

dec = out / "decoder"
dec.mkdir(parents=True, exist_ok=True)
save_file(state, str(dec / "weights.safetensors"))
config = {
    "width": WIDTH,
    "latent_channels": 128,
    "fft_size": 4096,
    "hop_size": 480,
    "samples_per_latent": 1920,
    "chunk_frames": 8,
    "chunk_overlap": 4,
}
(dec / "config.json").write_text(json.dumps(config))

release = AceMusicFlashAudioDecoder(dec, "cpu")
gen = torch.Generator().manual_seed(1)
latent = torch.randn(21, 128, generator=gen)
with torch.inference_mode():
    left, right = release.model(latent[:6].T.unsqueeze(0))
    pcm = release.decode(latent)
np.save(out / "latent.npy", latent.numpy())
np.save(out / "spec_left.npy", left.float().numpy())
np.save(out / "spec_right.npy", right.float().numpy())
np.save(out / "pcm.npy", pcm.float().numpy())
print("spectra", tuple(left.shape), "pcm", tuple(pcm.shape), "rms", float(pcm.pow(2).mean().sqrt()))
