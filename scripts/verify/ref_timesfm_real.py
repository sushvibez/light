"""Real-weight check of TimesFM 2.5 and 2.0: the official 2.5 code
(google-research/timesfm src/) and transformers' TimesFmModelForPrediction
(2.0), F32 on the CPU, vs `light forecast -json -quantiles`.

usage: python -I scripts/verify/ref_timesfm_real.py <timesfm checkout> <light binary> <out dir> <device ...>

Prints CHECK lines: point and quantile relative error (max |a - b| / max |b|);
pass when both are within 1e-3.
"""
import json, os, subprocess, sys

import numpy as np
import torch

src, light, out = sys.argv[1:4]
devs = sys.argv[4:] or ["cpu"]
os.makedirs(out, exist_ok=True)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False

rng = np.random.default_rng(11)
t = np.arange(512, dtype=np.float64)
pos = (20 + 6 * np.sin(2 * np.pi * t / 24) + 3 * np.sin(2 * np.pi * t / 168) + 0.01 * t + rng.standard_normal(512)).astype(np.float32)
signed = (2 * np.cos(2 * np.pi * t / 12) - 0.5 + 0.004 * t + 0.4 * rng.standard_normal(512)).astype(np.float32)
SERIES = {"pos": pos, "signed": signed}
H = 128
path = os.path.join(out, "series.json")
json.dump({k: v.tolist() for k, v in SERIES.items()}, open(path, "w"))


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def light_run(model, extra, d):
    cmd = [light, "forecast", "-model", model, "-horizon", str(H), "-quantiles", "-json", "-device", d] + extra + [path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    if r.returncode != 0:
        raise RuntimeError(f"light exit {r.returncode}: {r.stderr[-500:]}")
    print("  light:", r.stderr.strip().splitlines()[-1], flush=True)
    return {e["name"]: e for e in json.loads(r.stdout)}


def check(tag, ref_point, ref_q, model, extra):
    for d in devs:
        try:
            got = light_run(model, extra, d)
        except Exception as e:
            print(f"CHECK {tag} {d} FAIL {e}", flush=True)
            continue
        for name in SERIES:
            g = got[name]
            gp = np.array(g["point"])
            gq = np.stack([np.array(g["quantiles"][k]) for k in sorted(g["quantiles"], key=float)], 1)
            rp, rq = rel(gp, ref_point[name]), rel(gq, ref_q[name])
            ok = rp <= 1e-3 and rq <= 1e-3
            print(f"CHECK {tag}/{name} {d} point_rel={rp:.2e} quant_rel={rq:.2e} {'PASS' if ok else 'FAIL'}", flush=True)


# --- 2.5: the official code.
try:
    sys.path.insert(0, os.path.join(src, "src"))
    import timesfm
    from timesfm import configs
    try:
        m25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=False)
    except TypeError:
        m25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m25.model.float().eval()
    m25.compile(configs.ForecastConfig(max_context=512, max_horizon=H, normalize_inputs=True, use_continuous_quantile_head=True,
                                       force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True))
    p25, q25 = {}, {}
    for name, s in SERIES.items():
        point, quant = m25.forecast(H, [s])
        p25[name], q25[name] = np.asarray(point[0]), np.asarray(quant[0])[:, 1:]
        print("  2.5 ref", name, p25[name][:4], flush=True)
    del m25
    check("timesfm-2.5", p25, q25, "google/timesfm-2.5-200m-pytorch", ["-context", "512"])
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"CHECK timesfm-2.5 - FAIL reference error {type(e).__name__}: {e}", flush=True)

# --- 2.0: transformers, one output patch of 128 (forward()).
try:
    from transformers import TimesFmModelForPrediction
    m20 = TimesFmModelForPrediction.from_pretrained("google/timesfm-2.0-500m-pytorch", dtype=torch.float32).eval()
    p20, q20 = {}, {}
    for name, s in SERIES.items():
        o = m20(past_values=[torch.tensor(s)], freq=[0], return_dict=True)
        p20[name] = o.mean_predictions[0, :H].numpy()
        q20[name] = o.full_predictions[0, :H, 1:].numpy()
        print("  2.0 ref", name, p20[name][:4], tuple(o.full_predictions.shape), flush=True)
    del m20
    check("timesfm-2.0", p20, q20, "google/timesfm-2.0-500m-pytorch", ["-freq", "0", "-no-positive"])
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"CHECK timesfm-2.0 - FAIL reference error {type(e).__name__}: {e}", flush=True)
print("timesfm done", flush=True)
