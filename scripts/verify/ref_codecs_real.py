#!/usr/bin/env python3
"""Real-weight SNAC 32 / 44 kHz and EnCodec 48 kHz references for
models/codec_real_test.go (the 24 kHz ones are in models/testdata):
snac's own modules (pip install snac, or SNAC_CODE=<a checkout>) and
transformers' EncodecModel, F32 on the CPU, through ref_snac.py's and
ref_encodec.py's run().

    python -I scripts/verify/ref_codecs_real.py <out_dir> [snac_32khz snac_44khz encodec_48khz]

Inputs are chirps: 2 s for SNAC (mono), 2.5 s of stereo for EnCodec 48
kHz (a different chirp per channel, so its normalised 1 s chunks overlap
twice and the channels differ) at 6 kbps. Writes
<out_dir>/<name>/ref.safetensors (audio, latent or embeddings, codes,
decoded audio, SNAC's decoder noise) and ref.json (repo, kind, sampling
rate, bandwidth, padding). Downloads: 218 MB per SNAC checkpoint, 76 MB
for EnCodec 48 kHz.
"""
import json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

REPOS = {"snac_32khz": "hubertsiuzdak/snac_32khz", "snac_44khz": "hubertsiuzdak/snac_44khz",
         "encodec_48khz": "facebook/encodec_48khz"}


def chirp(sr, seconds, f0=200.0, f1=800.0):
    t = torch.arange(int(sr * seconds)) / sr
    return 0.5 * torch.sin(2 * math.pi * (f0 + (f1 - f0) / (2 * seconds) * t) * t)


def write(d, ref, meta):
    os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(d, "ref.safetensors"))
    json.dump(meta, open(os.path.join(d, "ref.json"), "w"), indent=1)


_snac_mods = None


def snac_modules():
    # ref_snac.load_snac replaces sys.modules["snac"] with a bare package
    # (no __file__), so find the installed snac and load it only once.
    global _snac_mods
    if _snac_mods is None:
        import ref_snac
        root = os.environ.get("SNAC_CODE")
        if not root:
            import snac as pkg
            root = os.path.dirname(os.path.dirname(os.path.abspath(pkg.__file__)))
        _snac_mods = ref_snac.load_snac(root)
    return _snac_mods


def snac(name, out):
    import ref_snac
    mods = snac_modules()
    m = mods["snac"].SNAC.from_pretrained(REPOS[name]).float().eval()
    sr = m.sampling_rate
    audio = chirp(sr, 2.0)[None, None]
    ref = ref_snac.run(mods, m, audio, 3)
    write(out, ref, dict(repo=REPOS[name], kind="snac", sampling_rate=sr, samples=int(audio.shape[-1])))
    print(name, sr, tuple(ref["out"].shape), [tuple(ref["codes.%d" % i].shape) for i in range(m.n_codebooks)])


def encodec(name, out):
    import ref_encodec
    from transformers import EncodecModel
    m = EncodecModel.from_pretrained(REPOS[name]).float().eval()
    sr = m.config.sampling_rate
    audio = torch.stack([chirp(sr, 2.5), chirp(sr, 2.5, 300.0, 1200.0) * 0.7])[None]
    ref, pad = ref_encodec.run(m, audio, 6.0)
    write(out, ref, dict(repo=REPOS[name], kind="encodec", sampling_rate=sr, bandwidth=6.0, pad=pad,
                         samples=int(audio.shape[-1])))
    print(name, sr, tuple(ref["codes"].shape), tuple(ref["out"].shape), "pad", pad)


out_dir = sys.argv[1]
torch.set_grad_enabled(False)
for name in sys.argv[2:] or list(REPOS):
    (snac if name.startswith("snac") else encodec)(name, os.path.join(out_dir, name))
