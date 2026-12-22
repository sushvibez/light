"""Real-weight reference for Light's Caramel-2 port.

Runs the release's caramel.py (MLX; the Linux CPU build works) on the
naklecha/caramel-2 weights with mx.bfloat16 mapped to float32, for one
sentence, and writes to <out_dir>:
  case.json   text, voice, seed, steps, schedule, the tokenizer's ids, cap,
              the number of patches and the reference's time per patch
  prefix.npy  lm_h and res_h after the prefill (2, 2048)
  noise.npy   the flow noise _patches drew (cap, 1, 4, 64)
  steps.npy   the first patch after each flow step
  preds.npy   every generated patch (n, 4, 64)
  wav.npy     the vocoder's raw samples (before mastering)

Usage: python -I ref_caramel_real.py <caramel.py> <weights_dir> <out_dir> [text]
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.bfloat16 = mx.float32  # compare in F32

spec = importlib.util.spec_from_file_location("caramel", sys.argv[1])
caramel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(caramel)
weights, out = Path(sys.argv[2]), Path(sys.argv[3])
text = sys.argv[4] if len(sys.argv) > 4 else "Hello! This is Caramel two, speaking from a port that runs anywhere."
out.mkdir(parents=True, exist_ok=True)

eng = caramel.CaramelEngine(weights)
mx.set_memory_limit(48 * 1024**3)
voice, seed, steps, schedule = "caramel-2-female", 697, 16, "cosine125_180"
ids = eng.tokenizer.encode(text)
lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = eng._prepare_prefix(text, voice, "normal", schedule)
np.save(out / "prefix.npy", np.concatenate([np.array(lm_h), np.array(res_h)], axis=0))
mx.random.seed(seed)
noise = mx.random.normal((cap, 1, eng.patch_size, eng.feat_dim), dtype=mx.float32)
np.save(out / "noise.npy", np.array(noise))

dts, ws, t_embs, zero = eng._get_schedule(steps, schedule)
m = eng.model
mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
cp = m.estimator.cond_proj(prefix_cond)
both_cond = mx.concatenate([cp, cp], axis=0)
x, trace, flow = noise[0], [], eng._get_flow_step(1)
for j in range(zero, steps):
    x = flow(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
    trace.append(np.array(x)[0])
np.save(out / "steps.npy", np.stack(trace))

t0 = time.perf_counter()
preds = []
for p in eng._patches(text, voice, seed, steps, "normal", schedule):
    preds.append(np.array(p)[0])
    print(f"patch {len(preds)} at {time.perf_counter() - t0:.1f} s", flush=True)
per = (time.perf_counter() - t0) / len(preds)
np.save(out / "preds.npy", np.stack(preds))
wav = eng.vocoder.decode(mx.array(np.stack(preds).reshape(1, -1, eng.feat_dim)))
np.save(out / "wav.npy", wav)
(out / "case.json").write_text(json.dumps({"text": text, "voice": voice, "seed": seed, "steps": steps,
                                           "schedule": schedule, "ids": ids, "cap": cap, "patches": len(preds),
                                           "seconds_per_patch": per}, indent=1))
print(f"{len(ids)} ids, {len(preds)} patches of cap {cap}, {len(wav) / 48000:.2f} s audio, {per:.2f} s a patch")
