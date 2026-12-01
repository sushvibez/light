#!/usr/bin/env python3
"""Real hexgrad/Kokoro-82M reference for models/kokoro_real_test.go and the
misaki G2P goldens of g2p/en_test.go (kokoro 0.9.4, misaki 0.9.4 with
spaCy en_core_web_sm, no espeak fallback; CPU, F32).

Writes <out_dir>/ref.json (phonemes, durations, F0 / energy curves) and
audio.npy, har.npy (the generator's source spectrogram), with the source's
Gaussian noise replaced by the hash sequence Go reproduces. With --g2p it
writes <out_dir>/g2p.json instead: misaki's phonemes for the sentences in
g2p/testdata/sentences.txt (copied to g2p/testdata/misaki.json); with --g2p
--gb British English's (lang_code "b": misaki's gb dictionaries and rules)
into g2p_gb.json (g2p/testdata/misaki_gb.json).

    python scripts/verify/ref_kokoro_real.py <out_dir> ["text"] [--g2p [--gb]]
"""
import json, os, sys, types

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")


def stub_espeak():
    w = types.ModuleType("phonemizer.backend.espeak.wrapper")
    w.EspeakWrapper = type("EspeakWrapper", (), {"set_library": staticmethod(lambda *a: None),
                                                  "set_data_path": staticmethod(lambda *a: None)})
    for name in ("phonemizer", "phonemizer.backend", "phonemizer.backend.espeak"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["phonemizer.backend.espeak.wrapper"] = w
    el = types.ModuleType("espeakng_loader")
    el.get_library_path = el.get_data_path = lambda: ""
    sys.modules["espeakng_loader"] = el


stub_espeak()
from kokoro import KModel, KPipeline  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out_dir = args[0]
text = args[1] if len(args) > 1 else "Hello! This is Light, a small engine written in pure Go, speaking to you."
gb = "--gb" in sys.argv
pipe = KPipeline(lang_code="b" if gb else "a", repo_id="hexgrad/Kokoro-82M", model=False)

if "--g2p" in sys.argv:
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "..", "g2p", "testdata", "sentences.txt")
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line:
            ps = [r.phonemes for r in pipe(line)]
            out.append({"text": line, "phonemes": ps})
    name = "g2p_gb.json" if gb else "g2p.json"
    json.dump(out, open(os.path.join(out_dir, name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", len(out), "sentences")
    sys.exit(0)

results = list(pipe(text))
assert len(results) == 1, len(results)
ps = results[0].phonemes
print("phonemes:", ps)
model = KModel(repo_id="hexgrad/Kokoro-82M").eval()
pack = pipe.load_voice("af_heart")
ref_s = pack[len(ps) - 1]


def hash_noise(n):
    i = torch.arange(n, dtype=torch.int64)
    return (((i * 1103515245 + 12345) % 2**31).double() / 2**31 * 2 - 1) * 1.7


cap = {}
model.decoder.generator.noise_convs[0].register_forward_pre_hook(lambda mod, a: cap.__setitem__("har", a[0]))
f0n = model.predictor.F0Ntrain
def f0n_hook(x, s):
    F0, N = f0n(x, s)
    cap["f0"], cap["n"] = F0, N
    return F0, N
model.predictor.F0Ntrain = f0n_hook

orig = torch.randn_like
torch.randn_like = lambda t, **kw: hash_noise(t.numel()).float().reshape(t.shape)
try:
    with torch.no_grad():
        out = model(ps, ref_s, 1.0, return_output=True)
finally:
    torch.randn_like = orig

os.makedirs(out_dir, exist_ok=True)
audio = out.audio.numpy().astype(np.float32)
np.save(os.path.join(out_dir, "audio.npy"), audio)
np.save(os.path.join(out_dir, "har.npy"), cap["har"][0].numpy())
r = lambda t: [float("%.7g" % v) for v in t.detach().flatten().tolist()]
json.dump({"text": text, "phonemes": ps, "dur": out.pred_dur.tolist(), "f0": r(cap["f0"]), "n": r(cap["n"])},
          open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("samples", audio.size, "rms %.5f" % float(np.sqrt((audio ** 2).mean())), "max %.5f" % float(np.abs(audio).max()))
