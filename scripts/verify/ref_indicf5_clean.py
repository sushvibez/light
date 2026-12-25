"""Reference for IndicF5's audio clean-up around the model (audio/pydub.go,
audio/sinc_resample.go, models/indicf5.go's F5 helpers).

Runs the release's own code on synthetic audio and writes
audio/testdata/indicf5-clean.json:
  - pydub 0.25.1's silence functions (detect_silence, detect_nonsilent,
    split_on_silence, detect_leading_silence) on integer noise with
    silences, every boundary and a SHA-256 of every cut;
  - IndicF5's f5_tts/infer/utils_infer.py functions remove_silence_edges
    and preprocess_ref_audio_text (their source taken from the file and
    run as they are, pydub doing the work);
  - INF5Model.forward's output clean-up (model.py on the Hub repo: the
    soundfile write, split_on_silence and the -20 dBFS gain), copied below;
  - infer_batch_process's cross-fade (copied below);
  - soundfile.write's float to 16-bit conversion;
  - torchaudio's sinc resampler (_get_sinc_resample_kernel and
    _apply_sinc_resample_kernel taken from torchaudio's
    functional/functional.py and run on torch, as transforms.Resample does).

Usage:
  python -I ref_indicf5_clean.py <utils_infer.py> <torchaudio functional.py> <out.json> [site dir]
The site dir holds pydub (0.25.1), soundfile and cffi when they are not
installed. No ffmpeg is needed: pydub reads and writes WAV itself.
"""

import ast
import base64
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import warnings
import wave
from typing import Optional

warnings.filterwarnings("ignore")
if len(sys.argv) > 4:
    sys.path.insert(0, sys.argv[4])

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from pydub import AudioSegment, silence  # noqa: E402

UTILS_INFER, TA_FUNCTIONAL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]


def functions_from(path, names, env):
    """Runs the named top-level functions' source from path in env."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), path, "exec"), env)
    missing = [n for n in names if n not in env]
    if missing:
        raise SystemExit(f"{path}: {missing} not found")
    return env


f5 = functions_from(
    UTILS_INFER,
    ["remove_silence_edges", "preprocess_ref_audio_text"],
    {"AudioSegment": AudioSegment, "silence": silence, "tempfile": tempfile, "hashlib": hashlib,
     "device": "cpu", "_ref_audio_cache": {}, "transcribe": None},
)
ta = functions_from(
    TA_FUNCTIONAL,
    ["_get_sinc_resample_kernel", "_apply_sinc_resample_kernel"],
    {"torch": torch, "math": math, "warnings": warnings, "Optional": Optional,
     "Tensor": torch.Tensor, "_CPU": torch.device("cpu")},
)


# The shared generator (audio/pydub_test.go has the same): a 64-bit LCG,
# each sample (state >> 33) % (2a+1) - a for a piece of amplitude a.
def generate(seed, pieces, channels):
    state = seed
    out = []
    for frames, amp in pieces:
        for _ in range(frames * channels):
            state = (state * 6364136223846793005 + 1442695040888963407) & (2**64 - 1)
            out.append((state >> 33) % (2 * amp + 1) - amp)
    return np.array(out, dtype=np.int16)


def b64(a, dtype):
    """An array as base64 of its little-endian bytes."""
    return base64.b64encode(np.asarray(a).astype(dtype).tobytes()).decode()


def seg_of(samples, rate, channels):
    return AudioSegment(samples.tobytes(), frame_rate=rate, sample_width=2, channels=channels)


def digest(seg):
    return [int(seg.frame_count()), seg.frame_rate, seg.channels, hashlib.sha256(seg.raw_data).hexdigest()]


def wav_digest(path):
    with wave.open(path, "rb") as w:
        data = w.readframes(w.getnframes())
        return [w.getnframes(), w.getframerate(), w.getnchannels(), hashlib.sha256(data).hexdigest()]


def ms(rate, n):
    return rate * n // 1000


def burst(rate, n_ms, amp=8000):
    return [ms(rate, n_ms) + 7, amp]


CASES = [
    # 24 kHz: speech-like bursts, a long silence, short pauses, quiet noise
    # near -50 and -42 dBFS: preprocess clips at the 1 s silence.
    dict(name="mono24k", rate=24000, channels=1, seed=1, pieces=[
        [ms(24000, 37), 0], [ms(24000, 120), 300], burst(24000, 4000), [ms(24000, 1200), 150],
        burst(24000, 3100, 12000), [ms(24000, 300), 60], burst(24000, 2500), [ms(24000, 1500), 0],
        burst(24000, 4200, 5000), [ms(24000, 80), 0], burst(24000, 5100), [ms(24000, 400), 449],
        [ms(24000, 260), 180], [3, 0]]),
    # 22.05 kHz without a 1 s silence: preprocess falls back to the short
    # (100 ms, -40 dBFS) silences.
    dict(name="mono22k", rate=22050, channels=1, seed=2, pieces=[
        burst(22050, 3000), [ms(22050, 150), 100], burst(22050, 2600, 9000), [ms(22050, 600), 500],
        burst(22050, 4100), [ms(22050, 110), 40], burst(22050, 3900), [ms(22050, 300), 0],
        burst(22050, 4300), [ms(22050, 250), 560], [17, 0]]),
    # 16 kHz: 17 s with no silence at all: the hard cut at 15 s.
    dict(name="mono16k", rate=16000, channels=1, seed=3, pieces=[
        [ms(16000, 17000) + 3, 6000]]),
    # 44.1 kHz: short, quiet edges around -42 dBFS (remove_silence_edges).
    dict(name="mono44k", rate=44100, channels=1, seed=4, pieces=[
        [ms(44100, 233), 440], [ms(44100, 61), 460], burst(44100, 1500), [ms(44100, 1010), 0],
        burst(44100, 900, 3000), [ms(44100, 77), 455], [ms(44100, 140), 300], [5, 0]]),
    # 8 kHz: below pydub's 11025 Hz silent() rate, so joins resample it
    # (audioop.ratecv).
    dict(name="mono8k", rate=8000, channels=1, seed=5, pieces=[
        [ms(8000, 300), 0], burst(8000, 5000), [ms(8000, 1300), 20], burst(8000, 7000),
        [ms(8000, 1100), 0], burst(8000, 6000), [ms(8000, 500), 30]]),
    # Stereo at 48 kHz.
    dict(name="stereo48k", rate=48000, channels=2, seed=6, pieces=[
        [ms(48000, 50), 0], burst(48000, 2000), [ms(48000, 1100), 90], burst(48000, 1700, 20000),
        [ms(48000, 140), 0], burst(48000, 900), [ms(48000, 30), 0]]),
]

SIL = [[1000, -50, 10], [100, -40, 10], [1000, -50, 1], [300, -45, 7]]
SPLIT = [[1000, -50, 1000, 10], [100, -40, 1000, 10], [1000, -50, 500, 10], [300, -45, 120, 7]]

cases = []
for c in CASES:
    x = generate(c["seed"], c["pieces"], c["channels"])
    seg = seg_of(x, c["rate"], c["channels"])
    r = dict(c, len_ms=len(seg), rms=seg.rms, dbfs=seg.dBFS, silence=[], nonsilent=[], split=[])
    for m, t, s in SIL:
        r["silence"].append(silence.detect_silence(seg, min_silence_len=m, silence_thresh=t, seek_step=s))
        r["nonsilent"].append(silence.detect_nonsilent(seg, min_silence_len=m, silence_thresh=t, seek_step=s))
    for m, t, k, s in SPLIT:
        parts = silence.split_on_silence(seg, min_silence_len=m, silence_thresh=t, keep_silence=k, seek_step=s)
        r["split"].append([digest(p) for p in parts])
    r["leading"] = [silence.detect_leading_silence(seg, silence_threshold=-42), silence.detect_leading_silence(seg, silence_threshold=-50.0)]
    r["edges"] = digest(f5["remove_silence_edges"](seg))
    path = os.path.join(tempfile.mkdtemp(), "ref.wav")
    seg.export(path, format="wav")
    out, text = f5["preprocess_ref_audio_text"](path, "ref text", show_info=lambda *a: None)
    r["preprocess"] = wav_digest(out)
    r["ref_text"] = text
    cases.append(r)
    print(c["name"], len(seg), "ms ->", r["preprocess"][:3], "split", [len(s) for s in r["split"]])


# INF5Model.forward after infer_process (model.py), as written there.
def inf5_clean(audio):
    buffer = io.BytesIO()
    sf.write(buffer, audio, samplerate=24000, format="WAV")
    buffer.seek(0)
    audio_segment = AudioSegment.from_file(buffer, format="wav")
    non_silent_segs = silence.split_on_silence(
        audio_segment,
        min_silence_len=1000,
        silence_thresh=-50,
        keep_silence=500,
        seek_step=10,
    )
    non_silent_wave = sum(non_silent_segs, AudioSegment.silent(duration=0))
    audio_segment = non_silent_wave
    target_dBFS = -20.0
    change_in_dBFS = target_dBFS - audio_segment.dBFS
    audio_segment = audio_segment.apply_gain(change_in_dBFS)
    return np.array(audio_segment.get_array_of_samples())


post = []
base = generate(1, CASES[0]["pieces"], 1).astype(np.float64) / 32768
for gain, dtype in [(1.0, np.float32), (0.05, np.float32), (1.7, np.float32), (0.9, np.float64)]:
    a = (base * gain).astype(dtype)
    y = inf5_clean(a)
    post.append(dict(gain=gain, double=dtype == np.float64, frames=len(y),
                     sha=hashlib.sha256(y.astype("<i2").tobytes()).hexdigest()))
    print("post", gain, len(a), "->", len(y))

# soundfile.write's conversion on chosen and random values.
rng = np.random.default_rng(7)
q32 = np.concatenate([
    np.array([0, 0.5 / 32767, 1.5 / 32767, -0.5 / 32767, -1.5 / 32767, 1, -1, 1.2, -1.2, 0.99999,
              -0.99999, 2.5 / 32768, -2.5 / 32768, 3.5 / 32768, 1e-9, -1e-9, 2**-16, -(2**-16), 3 * 2**-16]),
    rng.uniform(-1.1, 1.1, 300), rng.normal(0, 1e-3, 100),
    (rng.integers(-32768, 32768, 200) + 0.5) / 32768,
])
quant = []
for dtype in [np.float32, np.float64]:
    a = q32.astype(dtype)
    b = io.BytesIO()
    sf.write(b, a, 24000, format="WAV")
    b.seek(0)
    y, _ = sf.read(b, dtype="int16")
    quant.append(dict(double=dtype == np.float64, x=b64(a, a.dtype.newbyteorder("<")), y=b64(y, "<i2")))


# infer_batch_process's cross-fade, as written there.
def crossfade(generated_waves, cross_fade_duration=0.15, target_sample_rate=24000):
    final_wave = generated_waves[0]
    for i in range(1, len(generated_waves)):
        prev_wave = final_wave
        next_wave = generated_waves[i]
        cross_fade_samples = int(cross_fade_duration * target_sample_rate)
        cross_fade_samples = min(cross_fade_samples, len(prev_wave), len(next_wave))
        if cross_fade_samples <= 0:
            final_wave = np.concatenate([prev_wave, next_wave])
            continue
        prev_overlap = prev_wave[-cross_fade_samples:]
        next_overlap = next_wave[:cross_fade_samples]
        fade_out = np.linspace(1, 0, cross_fade_samples)
        fade_in = np.linspace(0, 1, cross_fade_samples)
        cross_faded_overlap = prev_overlap * fade_out + next_overlap * fade_in
        new_wave = np.concatenate(
            [prev_wave[:-cross_fade_samples], cross_faded_overlap, next_wave[cross_fade_samples:]]
        )
        final_wave = new_wave
    return final_wave


xf = []
for lens in [[5000], [5000, 4100, 3600], [2000, 1], [100, 7000, 3599]]:
    waves = [(generate(10 + i, [[n, 20000]], 1).astype(np.float32) / 32768) for i, n in enumerate(lens)]
    y = crossfade(waves)
    xf.append(dict(lens=lens, double=y.dtype == np.float64, frames=len(y),
                   sha=hashlib.sha256(y.astype(y.dtype.newbyteorder("<")).tobytes()).hexdigest()))

# torchaudio's resampler as transforms.Resample(orig, new) runs it.
res = []
for orig, new in [(44100, 24000), (22050, 24000), (16000, 24000), (48000, 24000), (8000, 24000),
                  (32000, 24000), (11025, 24000), (24000, 16000)]:
    g = math.gcd(orig, new)
    kernel, width = ta["_get_sinc_resample_kernel"](orig, new, g, 6, 0.99, "sinc_interp_hann", None, dtype=None)
    x = torch.from_numpy(generate(20, [[701, 20000]], 1).astype(np.float32) / 32768)[None]
    y = ta["_apply_sinc_resample_kernel"](x, orig, new, g, kernel, width)[0]
    kb = kernel.numpy().astype("<f4").tobytes()
    res.append(dict(orig=orig, new=new, width=width, kernel_shape=list(kernel.shape),
                    kernel_sha=hashlib.sha256(kb).hexdigest(),
                    kernel=b64(kernel.flatten().numpy(), "<f4") if kernel.numel() <= 400 else None,
                    y=b64(y.numpy(), "<f4")))
    print("resample", orig, new, "width", width, "kernel", tuple(kernel.shape), "out", y.shape[0])

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(dict(cases=cases, sil=SIL, split=SPLIT, post=post, quant=quant, crossfade=xf, resample=res), f)
print("wrote", OUT, os.path.getsize(OUT), "bytes")
