"""Real-weight reference for Light's Caramel-2 best-of-N candidate scoring.

Runs the release's caramel.py (MLX; the Linux CPU build works) on the
naklecha/caramel-2 weights with mx.bfloat16 mapped to float32: the batched
draw generate() uses (_patches_batch, best_of 4), the vocoder on each
candidate and _score_candidates, with each candidate's score and its parts
recorded. Writes to <out_dir>:
  best.json        text, voice, seed, steps, schedule, best_of, cap, the
                   chosen index, each candidate's patches, stopped flag and
                   score parts, and scipy's sos for the scorer's two bands
  noise.npy        the flow noise of each candidate (b, cap, 4, 64)
  cand<k>_lat.npy  candidate k's latent frames (frames, 64)
  cand<k>_wav.npy  candidate k's raw samples

Usage: python -I ref_caramel_best_real.py <caramel.py> <weights_dir> <out_dir> [text]
"""

import importlib.util
import inspect
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy import signal

mx.bfloat16 = mx.float32  # compare in F32

spec = importlib.util.spec_from_file_location("caramel", sys.argv[1])
caramel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(caramel)
weights, out = Path(sys.argv[2]), Path(sys.argv[3])
text = sys.argv[4] if len(sys.argv) > 4 else "Well, um, I think we should probably leave a little early, just in case the traffic is bad."
out.mkdir(parents=True, exist_ok=True)

# _score_candidates with each candidate's parts recorded (same code).
src = inspect.getsource(caramel._score_candidates)
src = src.replace("        if score > best_score:",
                  "        _PARTS[idx] = dict(total=score, hnr=hnr, fry=fry_frac, bleed=bleed_pen, sim=sim,\n"
                  "                           dur_dev=dur_dev, stop_pen=stop_pen)\n"
                  "        if score > best_score:")
assert "_PARTS[idx]" in src
caramel._PARTS = {}
exec(compile(src, "score", "exec"), caramel.__dict__)

eng = caramel.CaramelEngine(weights)
mx.set_memory_limit(48 * 1024**3)
voice, seed, steps, schedule, b = "caramel-2-female", 697, 16, "cosine125_180", 4
_, _, _, _, _, cap, _ = eng._prepare_prefix(text, voice, "normal", schedule)
noises = []
for k in range(b):
    mx.random.seed(seed + k)
    noises.append(np.array(mx.random.normal((cap, 1, eng.patch_size, eng.feat_dim), dtype=mx.float32))[:, 0])
np.save(out / "noise.npy", np.stack(noises))

t0 = time.perf_counter()
raw = eng._patches_batch(text, voice, seed, steps, "normal", schedule, b)
gen = time.perf_counter() - t0
decoded = []
for k, (pm, stopped) in enumerate(raw):
    wav = eng.vocoder.decode(pm)
    lat = np.array(pm.astype(mx.float32), dtype=np.float32)
    decoded.append((lat, wav, stopped))
    np.save(out / f"cand{k}_lat.npy", lat.reshape(-1, eng.feat_dim))
    np.save(out / f"cand{k}_wav.npy", wav)
t1 = time.perf_counter()
best = caramel._score_candidates(decoded, eng.voices[voice]["vec"], caramel.SAMPLE_RATE)
score_s = time.perf_counter() - t1
sr = caramel.SAMPLE_RATE
sos = {name: signal.butter(3, band, btype="bandpass", fs=sr, output="sos").tolist()
       for name, band in (("voice", [80.0, 3400.0]), ("mid", [150.0, 3400.0]))}
cands = [dict(patches=int(d[0].shape[1]) // eng.patch_size, stopped=bool(d[2]), samples=int(len(d[1])),
              score=caramel._PARTS.get(k)) for k, d in enumerate(decoded)]
(out / "best.json").write_text(json.dumps({
    "text": text, "voice": voice, "seed": seed, "steps": steps, "schedule": schedule, "best_of": b, "cap": cap,
    "best": int(best), "candidates": cands, "sos": sos, "vec_shape": list(eng.voices[voice]["vec"].shape),
    "seconds_generate": gen, "seconds_score": score_s}, indent=1))
for k, c in enumerate(cands):
    print(k, c)
print(f"best {best}; {gen:.1f} s to draw {b} candidates, {score_s:.2f} s to score")
