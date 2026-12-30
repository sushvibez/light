#!/usr/bin/env python3
"""duplex-v0 reference for models/duplex_test.go and models/duplex_real_test.go:
the release's own code (RightNowAI/duplex-v0: duplex/streaming.py,
controller/encoder/student.py, controller/model/model.py) on CPU in float32.

    python -I scripts/verify/ref_duplex.py tiny <release_dir> <fixture_dir>
    python -I scripts/verify/ref_duplex.py real <release_dir> <out_dir> [extra_caller.wav]

<release_dir> is a snapshot of the Hub repo (code; for real also
checkpoints/ and samples/).

tiny: a random tiny StudentEncoder and Controller (the release's classes,
small sizes, windows shorter than the clip) saved in the release's published
form (<name>.safetensors + <name>.json), a 14-frame two-channel clip, and
ref.safetensors with the log-mel, the encoder features, the offline logits
and the frame-by-frame logits.

real: the released checkpoints on scenes built from the release's own
recordings (samples/*.wav, 24 kHz, resampled to 16 kHz with scipy's
resample_poly as serving/server.py does) and an optional extra caller clip:
  listen   the caller speaks, the agent is silent
  bargein  the agent speaks, the caller cuts in two seconds into it
  long     40 s: caller and agent take turns (past both attention windows)
For each scene <out_dir>/<scene>.safetensors holds caller and own (the exact
16 kHz inputs), mel_caller, feat_caller, feat_own, logits (offline) and
step_logits (frame by frame, as controller/runtime.py runs it); meta.json
the scene lengths, the argmax labels and CPU seconds (1 and 2 threads).
"""
import json
import os
import sys
import time

import numpy as np


def setup(release):
    sys.path.insert(0, os.path.abspath(release))
    import torch
    torch.set_grad_enabled(False)
    return torch


def save_st(path, d):
    from safetensors.numpy import save_file
    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in d.items()}, path)


def run_scene(torch, enc, ctl, caller, own):
    from duplex.spec import FRAME
    c = torch.from_numpy(caller)[None]
    o = torch.from_numpy(own)[None]
    mel, _ = enc.mel(c)
    fc, fo = enc(c), enc(o)
    logits = ctl(fc, fo)
    st_e = enc.init_state(2, "cpu")
    st_c = ctl.init_state()
    steps = []
    t0 = time.perf_counter()
    for i in range(len(caller) // FRAME):
        wav = torch.from_numpy(np.stack([caller[i * FRAME:(i + 1) * FRAME], own[i * FRAME:(i + 1) * FRAME]]))
        f, st_e = enc.step(wav, st_e)
        lg, st_c = ctl.step(f[0:1], f[1:2], st_c)
        steps.append(lg[0, -1].numpy())
    sec = time.perf_counter() - t0
    return dict(caller=caller, own=own, mel_caller=mel[0].numpy(), feat_caller=fc[0].numpy(),
                feat_own=fo[0].numpy(), logits=logits[0].numpy(), step_logits=np.stack(steps)), sec


def tiny(release, out):
    torch = setup(release)
    from controller.encoder.student import StudentEncoder
    from controller.model.model import Controller
    from duplex.spec import FRAME
    torch.manual_seed(0)
    fb = torch.rand(128, 201) * 0.01
    enc = StudentEncoder(dim=32, layers=2, heads=2, window=6, out_dim=24, fb=fb).eval()
    ctl = Controller(feat_dim=24, dim=32, layers=2, heads=4, window=5).eval()
    for m in (enc, ctl):   # biases and norms away from their init values
        for n, p in m.named_parameters():
            if n.endswith("bias") or ".ln" in n or n.startswith("ln"):
                p.add_(torch.randn_like(p) * 0.1)
    os.makedirs(out, exist_ok=True)
    from safetensors.torch import save_file
    for name, m in (("encoder", enc), ("controller", ctl)):
        save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(out, name + ".safetensors"))
        json.dump({"cfg": m.cfg}, open(os.path.join(out, name + ".json"), "w"))
    rng = np.random.default_rng(1)
    n = 14 * FRAME
    t = np.arange(n) / 16000
    caller = (0.3 * np.sin(2 * np.pi * 220 * t) * (t < 0.5) + 0.05 * rng.standard_normal(n)).astype(np.float32)
    own = (0.2 * np.sin(2 * np.pi * 330 * t) * (t > 0.4) + 0.02 * rng.standard_normal(n)).astype(np.float32)
    d, _ = run_scene(torch, enc, ctl, caller, own)
    save_st(os.path.join(out, "ref.safetensors"), d)
    err = np.abs(d["logits"] - d["step_logits"]).max()
    print("tiny fixture written; offline vs step logits max diff", err)


def load16(path):
    from math import gcd
    from scipy.signal import resample_poly
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x.astype(np.float32)


def place(n, clip, at):
    out = np.zeros(n, np.float32)
    k = min(len(clip), n - at)
    out[at:at + k] = clip[:k]
    return out


def frames(sec):
    from duplex.spec import FRAME
    return int(round(sec * 16000 / FRAME)) * FRAME


def real(release, out, extra=None):
    torch = setup(release)
    from controller.runtime import DuplexController
    from duplex.spec import FRAME, LABELS
    rel = os.path.abspath(release)
    t0 = time.perf_counter()
    rt = DuplexController(os.path.join(rel, "checkpoints/encoder.safetensors"), os.path.join(rel, "checkpoints/controller.safetensors"), "cpu")
    print(f"loaded in {time.perf_counter() - t0:.1f}s")
    enc, ctl = rt.encoder, rt.ctl
    s = {k: load16(os.path.join(rel, "samples", k + ".wav")) for k in ("formal_fallacies", "navigate", "object_counting", "web_of_lies")}
    q = load16(extra) if extra else s["object_counting"][: 3 * 16000]
    scenes = {}
    a = s["web_of_lies"][: 8 * 16000]
    n = frames(len(a) / 16000 + 2.0)
    scenes["listen"] = (place(n, a, 0), np.zeros(n, np.float32))
    r = s["navigate"][: 10 * 16000]
    n = frames(len(r) / 16000 + 1.0)
    scenes["bargein"] = (place(n, q, 2 * 16000), place(n, r, 0))
    n = frames(40.0)
    cl, ow = np.zeros(n, np.float32), np.zeros(n, np.float32)
    cl += place(n, s["web_of_lies"][: 7 * 16000], 0)
    ow += place(n, s["formal_fallacies"][: 12 * 16000], 8 * 16000)
    cl += place(n, q[: 1 * 16000], 12 * 16000)          # an mm-hm sized burst inside the reply
    cl += place(n, s["object_counting"][: 8 * 16000], 21 * 16000)
    ow += place(n, s["navigate"][: 10 * 16000], 30 * 16000)
    scenes["long"] = (np.clip(cl, -1, 1), np.clip(ow, -1, 1))
    os.makedirs(out, exist_ok=True)
    meta = {"scenes": {}}
    for name, (c, o) in scenes.items():
        assert len(c) % FRAME == 0 and len(c) == len(o)
        torch.set_num_threads(1)
        d, sec1 = run_scene(torch, enc, ctl, c, o)
        torch.set_num_threads(2)
        t1 = time.perf_counter()
        fc, fo = enc(torch.from_numpy(c)[None]), enc(torch.from_numpy(o)[None])
        ctl(fc, fo)
        off2 = time.perf_counter() - t1
        _, sec2 = run_scene(torch, enc, ctl, c, o)
        save_st(os.path.join(out, name + ".safetensors"), d)
        lab = [LABELS[i] for i in d["logits"].argmax(-1)]
        nf = len(c) // FRAME
        diff = float(np.abs(d["logits"] - d["step_logits"]).max())
        meta["scenes"][name] = {"frames": nf, "seconds": len(c) / 16000, "labels": lab,
                                "step_ms_1thread": 1000 * sec1 / nf, "step_ms_2threads": 1000 * sec2 / nf,
                                "offline_s_2threads": off2, "offline_vs_step_max": diff}
        runs = []
        for l in lab:
            if runs and runs[-1][0] == l:
                runs[-1][1] += 1
            else:
                runs.append([l, 1])
        print(f"{name}: {nf} frames, step {1000 * sec1 / nf:.1f} ms (1 thread) {1000 * sec2 / nf:.1f} ms (2), offline {off2:.2f}s, "
              f"offline vs step {diff:.2e}; runs {runs}")
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "tiny":
        tiny(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "real":
        real(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        sys.exit(__doc__)
