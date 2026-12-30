#!/usr/bin/env python3
"""Stem Fission real-weight references for models/stemfission_real_test.go.

    python -I scripts/verify/ref_stemfission_real.py <stem-fission checkout> <weights dir> <model> <song> <out dir> [seconds] [device]

<stem-fission checkout> is github.com/facebookresearch/stem-fission;
<weights dir> holds the release's checkpoints (facebook/stem-fission);
<model> is v1-Large, v1-Small or dereverb-v1-Large. The first `seconds`
(default 10) of <song> are separated in float32 (TF32 off) on <device>
(default cuda when present) at the model's default quality, with the
release's StemSeparator. Writes ref.safetensors in <out dir>:

  song, rate            the excerpt (2, n) at its own rate, and the rate
  chunk0                the first chunk the pipeline separates (2, m) at 44.1 kHz
  c0.mel, c0.features   its encoder log-mel (frames, 128; on the CPU) and features (frames, layers, 1024)
  c0.s<i>.tokens        separator i's spectral encoder output on the first pass
  c0.s<i>.masks         separator i's first-pass masks (channels, 801, 1025)
  c0.s<i>.pass<j>       separator i's estimates of pass j (before the sum correction)
  c0.est                the chunk's stems (stems, 2, m)
  stems                 StemSeparator.separate(song) (stems, 2, n), in the model's order

and timing.json: seconds and peak GPU memory of separate() in float32 and
in bfloat16 (the release's default on CUDA).
"""
import json, os, sys, time

import torch
from safetensors.torch import save_file

src, wdir, model, song_path, out = sys.argv[1:6]
seconds = float(sys.argv[6]) if len(sys.argv) > 6 else 10.0
dev = sys.argv[7] if len(sys.argv) > 7 else ("cuda" if torch.cuda.is_available() else "cpu")
sys.path.insert(0, src)
from stem_fission import encoder as E  # noqa: E402
from stem_fission.audio import load_audio  # noqa: E402
from stem_fission.models import MODELS  # noqa: E402
from stem_fission.pipeline import StemSeparator  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_grad_enabled(False)

wave, rate = load_audio(song_path)
wave = wave[:, : int(seconds * rate)].float()
if wave.shape[0] == 1:
    wave = wave.repeat(2, 1)
refs = {"song": wave, "rate": torch.tensor([float(rate)])}

sep = StemSeparator.from_pretrained(model, device=dev, dtype=torch.float32, weights_dir=wdir)
traces = {}
first = []
orig_chunk = sep._separate_chunk


def keep(trace, x):
    """Records x on the host (traces on the GPU would not fit beside v1-Large) and passes it on."""
    trace.append(x.cpu())
    return x


def chunk_hook(chunk):
    if not first:
        first.append(chunk.cpu().clone())
        for i, s in enumerate(sep.separators.values()):
            t = traces.setdefault(i, {"tokens": [], "masks": [], "passes": []})
            enc_f, dec_f, est_f = s.encoder.forward, s.decoder.forward, s._estimate
            s.encoder.forward = lambda x, t=t, f=enc_f: keep(t["tokens"], f(x))
            s.decoder.forward = lambda x, t=t, f=dec_f: keep(t["masks"], f(x))
            s._estimate = lambda *a, t=t, f=est_f: keep(t["passes"], f(*a))
            t["restore"] = (s, enc_f, dec_f, est_f)
        r = orig_chunk(chunk)
        for t in traces.values():
            s, enc_f, dec_f, est_f = t.pop("restore")
            s.encoder.forward, s.decoder.forward, s._estimate = enc_f, dec_f, est_f
        refs["c0.est"] = r.cpu()
        return r
    return orig_chunk(chunk)


sep._separate_chunk = chunk_hook
if dev.startswith("cuda"):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
t0 = time.time()
stems = sep.separate(wave, rate)
if dev.startswith("cuda"):
    torch.cuda.synchronize()
timing = {"f32_seconds": time.time() - t0, "audio_seconds": wave.shape[1] / rate, "device": dev,
          "passes": sep.passes, "overlap": sep.overlap}
if dev.startswith("cuda"):
    timing["f32_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    timing["gpu"] = torch.cuda.get_device_name()
refs["stems"] = torch.stack([stems[n] for n in MODELS[model].stems])

chunk = first[0]
refs["chunk0"] = chunk
x = chunk[None].to(dev)
# The log-mel on the CPU: cuFFT's float32 rounding, amplified by the log of
# near-silent bins, would hide the port's own error.
mono = E.resample(sep.encoder._downmix(chunk[None]), 44100, E.SAMPLE_RATE)
mono = torch.nn.functional.pad(mono, (0, max(0, E.STEP_LENGTH - mono.shape[-1])))
refs["c0.mel"] = E.log_mel_spectrogram(mono)[0]
refs["c0.features"] = sep.encoder(x)[0]
for i, t in traces.items():
    refs[f"c0.s{i}.tokens"] = t["tokens"][0][0]
    refs[f"c0.s{i}.masks"] = t["masks"][0][0]
    for j, p in enumerate(t["passes"]):
        refs[f"c0.s{i}.pass{j}"] = p[0]
os.makedirs(out, exist_ok=True)
save_file({k: v.detach().cpu().contiguous().float() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
for k, v in refs.items():
    print(k, tuple(v.shape), f"{v.abs().max().item():.4g}")

json.dump(timing, open(os.path.join(out, "timing.json"), "w"), indent=1)
if dev.startswith("cuda"):
    del sep
    torch.cuda.empty_cache()
    sep = StemSeparator.from_pretrained(model, device=dev, weights_dir=wdir)  # bfloat16
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        sep.separate(wave, rate)
        torch.cuda.synchronize()
        timing["bf16_seconds"] = time.time() - t0
        timing["bf16_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    except torch.OutOfMemoryError as e:  # cards without fast bfloat16 attention
        timing["bf16_error"] = str(e).split(".")[0]
    json.dump(timing, open(os.path.join(out, "timing.json"), "w"), indent=1)
print(json.dumps(timing))
