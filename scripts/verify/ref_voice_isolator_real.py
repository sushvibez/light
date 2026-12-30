# Reference for Inworld's voice isolator (inworld/voice-isolator-v1.5 and
# inworld/voice-isolator, offline denoiser.safetensors) with the release's own
# package, inworld-voice-isolation, at F32 on CPU with its default scan.
#
# usage: python -I ref_voice_isolator_real.py OUT_DIR SPEECH.wav [SPEECH2.wav ...]
#
# The speech clips are resampled to 48 kHz and laid end to end with pauses;
# deterministic noise (pink noise, a synthetic chord progression and clicks)
# is mixed in at 0 dB. Writes OUT_DIR/<case>/:
#   input.npy   the 48 kHz mono mix the model sees
#   clean.npy   the speech alone (for the SI-SDR of both outputs)
#   voice.npy   the isolated voice (enhance: 8 s windows overlapping by 2 s)
#   raw.npy     (bins, frames, 4) decoder output of the first window
#   meta.json   checkpoint, policy, timings
# and for case "short" also stft_re/stft_im.npy, encode.npy and
# block<i>.npy (bands, frames, width) after every block.
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import hf_hub_download
from inworld.voice_isolation import isolator as iso

out = sys.argv[1]
speech_paths = sys.argv[2:]
os.makedirs(out, exist_ok=True)
torch.set_num_threads(int(os.environ.get("REF_THREADS", "2")))
SR = 48000


def load48(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))
    return torchaudio.functional.resample(x, sr, SR)


def noise(n, seed):
    g = torch.Generator().manual_seed(seed)
    white = torch.randn(n, generator=g)
    f = torch.fft.rfft(white)
    k = torch.arange(f.shape[0]).clamp(min=1).float()
    pink = torch.fft.irfft(f / k.sqrt(), n)
    pink = pink / pink.std()
    t = torch.arange(n) / SR
    chords = [(220.0, 277.2, 329.6), (196.0, 246.9, 293.7), (174.6, 220.0, 261.6), (196.0, 246.9, 311.1)]
    music = torch.zeros(n)
    beat = SR // 2
    for i in range(0, n, beat * 2):
        seg = slice(i, min(n, i + beat * 2))
        tt = t[seg] - t[i]
        env = torch.exp(-1.5 * tt)
        for f0 in chords[(i // (beat * 2)) % len(chords)]:
            for h in range(1, 5):
                music[seg] += env * torch.sin(2 * torch.pi * f0 * h * t[seg]) / h
    clicks = torch.zeros(n)
    for i in range(beat // 2, n, beat):
        m = min(n - i, 2400)
        clicks[i:i + m] += torch.randn(m, generator=g) * torch.exp(-torch.arange(m) / 300.0)
    music = music / music.std()
    clicks = clicks / clicks.std()
    return 0.6 * pink + 0.6 * music + 0.3 * clicks


speech = [load48(p) for p in speech_paths]
gap = torch.zeros(SR // 4)
long_clean = torch.cat([gap] + [torch.cat([s, gap]) for s in speech] + [speech[0], gap])
short_clean = torch.cat([gap, speech[0], gap])


def mix(clean, seed):
    nz = noise(len(clean), seed)
    nz = nz * clean.norm() / nz.norm()  # 0 dB
    x = clean + nz
    peak = x.abs().max()
    return (x / peak * 0.9).float(), (clean / peak * 0.9).float()


def si_sdr(ref, est):
    ref, est = ref.double(), est.double()
    a = (est @ ref) / (ref @ ref)
    t = a * ref
    return float(10 * torch.log10((t @ t) / ((est - t) @ (est - t))))


cases = [
    ("short", "voice-isolator-v1.5", "foreground", short_clean, 1),
    ("long_fg", "voice-isolator-v1.5", "foreground", long_clean, 2),
    ("long_both", "voice-isolator-v1.5", "both", long_clean, 2),
    ("long_v1", "voice-isolator", None, long_clean, 2),
]
nets = {}
for name, repo, policy, clean, seed in cases:
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    if repo not in nets:
        path = hf_hub_download("inworld/" + repo, "denoiser.safetensors")
        nets[repo] = iso.load_model(path, torch.device("cpu")).float().eval()
    net = nets[repo]
    if policy is not None:
        net.set_policy(policy)
    x, c = mix(clean, seed)
    np.save(os.path.join(d, "input.npy"), x.numpy())
    np.save(os.path.join(d, "clean.npy"), c.numpy())
    sf.write(os.path.join(d, "input.wav"), x.numpy(), SR)
    with torch.inference_mode():
        chunk = int(net.config.chunk_seconds * SR)
        first = x[None, :chunk]
        spec = net.stft(first)
        if name == "short":
            np.save(os.path.join(d, "stft_re.npy"), spec.real[0].numpy())
            np.save(os.path.join(d, "stft_im.npy"), spec.imag[0].numpy())
            feats = net.encode(spec)
            np.save(os.path.join(d, "encode.npy"), feats[0].numpy())
            for i, block in enumerate(net.blocks):
                feats = block(feats, False)
                np.save(os.path.join(d, f"block{i}.npy"), feats[0].numpy())
        raw = net.denoise_decoder(net.features(spec))
        np.save(os.path.join(d, "raw.npy"), raw[0].numpy())
        t0 = time.time()
        voice = net.enhance(x)
        dt = time.time() - t0
    np.save(os.path.join(d, "voice.npy"), voice.numpy())
    sf.write(os.path.join(d, "voice.wav"), voice.numpy(), SR)
    meta = {"repo": "inworld/" + repo, "policy": policy, "samples": len(x), "seconds": len(x) / SR,
            "enhance_s": dt, "threads": torch.get_num_threads(),
            "si_sdr_input": si_sdr(c, x), "si_sdr_voice": si_sdr(c, voice)}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    print(name, json.dumps(meta), flush=True)
print("REF DONE")
