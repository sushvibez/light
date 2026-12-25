"""Tiny-weight reference for IndicF5 (ai4bharat/IndicF5: F5-TTS's DiT, MIT).

Usage: python -I ref_indicf5.py <light testdata dir> <IndicF5 checkout> <vocos checkout> [--site DIR]
       python -I ref_indicf5.py <out dir> <IndicF5 checkout> <vocos checkout> --text <vocab.txt> [--site DIR]

<IndicF5 checkout> is github.com/AI4Bharat/IndicF5 (or the Hub repo's own
f5_tts/ folder: the same code); <vocos checkout> a folder holding the vocos
package (gemelo-ai/vocos or its wheel unpacked). The F5 code also imports
x_transformers, torchdiffeq, jieba and pypinyin (pure Python: --site names
a folder they are unpacked in when they are not installed). torchaudio,
librosa, pydub and matplotlib are not needed: torchaudio's MelSpectrogram
(the mel F5-TTS conditions on, the same as Vocos's) is written out below
with torch.stft and torchaudio's HTK filterbank; the rest is not used.

The tiny reference builds CFM + DiT (F5-TTS's backbone; IndicF5 is
dim 1024, depth 22, heads 16, ff_mult 2, text_dim 512, conv_layers 4) with
small random weights and a tiny Vocos (VocosBackbone + ISTFTHead) and runs
the official infer_batch_process on a reference clip with its transcript
and a text to speak: the text through convert_char_to_pinyin and the
released IndicF5 vocab.txt (character tokens), the duration from the byte
lengths, the ODE with torchdiffeq's Euler, sway sampling and CFG, the
vocoder and the RMS rescale. The y0 noise is recorded. Saved to
<testdata>/indicf5-tiny/: model.safetensors (keys as in the released
model.safetensors: ema_model._orig_mod.transformer.* and the vocoder under
vocoder._orig_mod.*), vocab.txt, ref.json (sizes, texts, settings) and
ref.safetensors (ref audio, text ids, noise, every ODE state, the first
step's conditional and unconditional velocities, the generated mel and
the audio).

With --text it runs convert_char_to_pinyin + list_str_to_idx on a few
texts with the given vocab.txt into <out dir>/text.json.
"""
import importlib.util
import json
import math
import os
import shutil
import sys
import types

import torch
from safetensors.torch import save_file

SR, NFFT, HOP, MELS = 4000, 64, 16, 10
NFE, CFG, SWAY = 4, 2.0, -1.0


def hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate):
    """torchaudio.functional.melscale_fbanks with norm=None, mel_scale="htk"."""
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_pts = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    f_pts = 700.0 * (10 ** (m_pts / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.max(torch.zeros(1), torch.min(down, up))


class MelSpectrogram(torch.nn.Module):
    """torchaudio.transforms.MelSpectrogram as F5-TTS and Vocos call it:
    center=True, reflect padding, periodic Hann window, power 1, HTK mels."""

    def __init__(self, sample_rate=16000, n_fft=400, win_length=None, hop_length=None, n_mels=128, power=2.0,
                 center=True, normalized=False, norm=None, **kw):
        super().__init__()
        assert power == 1 and center and not normalized and norm is None
        self.n_fft, self.hop = n_fft, hop_length
        self.fb = melscale_fbanks(n_fft // 2 + 1, 0.0, float(sample_rate // 2), n_mels, sample_rate)

    def forward(self, wav):
        spec = torch.stft(wav, self.n_fft, self.hop, self.n_fft, torch.hann_window(self.n_fft, device=wav.device), center=True,
                          pad_mode="reflect", normalized=False, onesided=True, return_complex=True).abs()
        return torch.matmul(spec.transpose(-1, -2), self.fb.to(wav.device)).transpose(-1, -2)


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def setup(f5_root, vocos_root, site):
    if site:
        sys.path.insert(0, site)
    # torchaudio: MelSpectrogram (above) and the two helpers vocos.heads imports.
    ta = stub("torchaudio")
    ta.transforms = stub("torchaudio.transforms", MelSpectrogram=MelSpectrogram)
    ta.functional = stub("torchaudio.functional")
    ta.functional.functional = stub("torchaudio.functional.functional", _hz_to_mel=None, _mel_to_hz=None)
    lib = stub("librosa")
    lib.filters = stub("librosa.filters", mel=None)  # BigVGAN's mel only
    mpl = stub("matplotlib", use=lambda *a, **k: None)
    mpl.pylab = stub("matplotlib.pylab")
    stub("pydub", AudioSegment=None, silence=None)
    stub("transformers", pipeline=None)  # Whisper for missing transcripts only
    sp = stub("scipy")
    sp.signal = stub("scipy.signal")
    sp.integrate = stub("scipy.integrate", solve_ivp=None)  # torchdiffeq's scipy solver only
    stub("einx")
    import logging
    stub("loguru", logger=logging.getLogger("x_transformers"))
    # x_transformers without its __init__ (which pulls in every wrapper).
    import importlib.util as iu
    xt_dir = os.path.dirname(iu.find_spec("x_transformers").origin)
    xt = types.ModuleType("x_transformers")
    xt.__path__ = [xt_dir]
    sys.modules["x_transformers"] = xt
    __import__("x_transformers.x_transformers")
    # vocos: the modules, without vocos.pretrained (EnCodec features).
    vp = types.ModuleType("vocos")
    vp.__path__ = [os.path.join(vocos_root, "vocos")]
    vp.Vocos = None
    sys.modules["vocos"] = vp
    vm = {n: load_file("vocos." + n, os.path.join(vocos_root, "vocos", n + ".py"))
          for n in ("modules", "spectral_ops", "models", "heads")}
    # f5_tts as a package of files (its __init__ imports the trainer).
    root = os.path.join(f5_root, "f5_tts")
    for pkg, sub in (("f5_tts", ""), ("f5_tts.model", "model"), ("f5_tts.model.backbones", "model/backbones"),
                     ("f5_tts.infer", "infer")):
        p = types.ModuleType(pkg)
        p.__path__ = [os.path.join(root, sub)]
        sys.modules[pkg] = p
    f5 = {}
    f5["utils"] = load_file("f5_tts.model.utils", os.path.join(root, "model", "utils.py"))
    f5["modules"] = load_file("f5_tts.model.modules", os.path.join(root, "model", "modules.py"))
    f5["dit"] = load_file("f5_tts.model.backbones.dit", os.path.join(root, "model", "backbones", "dit.py"))
    f5["cfm"] = load_file("f5_tts.model.cfm", os.path.join(root, "model", "cfm.py"))
    sys.modules["f5_tts.model"].CFM = f5["cfm"].CFM
    sys.modules["f5_tts.model"].DiT = f5["dit"].DiT
    f5["infer"] = load_file("f5_tts.infer.utils_infer", os.path.join(root, "infer", "utils_infer.py"))
    return f5, vm


def randomize(module, seed, skip=()):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if any(s in name for s in skip):
                continue
            if name.endswith("bias") or name.endswith("beta"):
                p.copy_(0.1 * torch.randn_like(p))
            elif name.endswith("grn.gamma"):
                p.copy_(0.5 * torch.randn_like(p))
            elif "norm" in name or name.endswith("gamma"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif p.dim() == 1:
                p.copy_(torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p[0].numel()))


TEXTS = [
    "नमस्ते! संगीत की तरह जीवन भी खूबसूरत होता है, बस इसे सही ताल में जीना आना चाहिए.",
    "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।",
    "Hello world, this is IndicF5. It costs 3.5 rupees; isn’t it “cheap”?",
    "मैं तो पूरा presentation prepare कर चुका हूं! कल रात को ही मैंने पूरा code base चेक किया।",
    "আমি বাংলায় কথা বলি। நான் தமிழ் பேசுகிறேன்: ok:yes 'quoted' AB12cd e-mail x_y 50% ...",
    "C++ and AT&T; v1.2.3 is 3.5% (a.b) hello.World\r\nನಮಸ್ಕಾರનમસ્તેOk",
]
CHUNK_TEXT = ("पहला वाक्य यहाँ है. दूसरा वाक्य, थोड़ा लंबा है! क्या तीसरा भी है? हाँ;  चौथा: अंत। "
              "Fifth one here.Sixth stays. 第七句。第八句！end")


def text_ref(f5, out_dir, vocab):
    u = f5["utils"]
    vmap, _ = u.get_tokenizer(vocab, "custom")
    out = []
    for t in TEXTS:
        chars = u.convert_char_to_pinyin([t])[0]
        ids = u.list_str_to_idx([chars], vmap)[0].tolist()
        out.append({"text": t, "chars": chars, "ids": ids})
    chunks = {str(n): f5["infer"].chunk_text(CHUNK_TEXT, max_chars=n) for n in (20, 60, 135)}
    t = torch.linspace(0, 1, 33)
    times = (t + -1.0 * (torch.cos(torch.pi / 2 * t) - 1 + t)).tolist()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "text.json"), "w", encoding="utf-8") as f:
        json.dump({"texts": out, "chunk_text": CHUNK_TEXT, "chunks": chunks, "times32": times}, f, ensure_ascii=False,
                  indent=1)
    for o in out:
        print(len(o["ids"]), ascii("".join(o["chars"])[:60]))


def main():
    args = sys.argv[1:]
    site = None
    if "--site" in args:
        i = args.index("--site")
        site = args[i + 1]
        del args[i:i + 2]
    f5, vm = setup(args[1], args[2], site)
    if len(args) > 4 and args[3] == "--text":
        return text_ref(f5, args[0], args[4])
    d = os.path.join(args[0], "indicf5-tiny")
    os.makedirs(d, exist_ok=True)
    vocab = os.path.join(d, "vocab.txt")
    if not os.path.exists(vocab):
        raise SystemExit("copy IndicF5's checkpoints/vocab.txt to " + vocab)
    infer = f5["infer"]
    vmap, vsize = f5["utils"].get_tokenizer(vocab, "custom")
    cfg = dict(dim=32, depth=2, heads=2, dim_head=16, ff_mult=2, text_dim=16, conv_layers=2)
    dit = f5["dit"].DiT(**cfg, text_num_embeds=vsize, mel_dim=MELS)
    randomize(dit, 1)
    model = f5["cfm"].CFM(transformer=dit, mel_spec_kwargs=dict(n_fft=NFFT, hop_length=HOP, win_length=NFFT,
                                                                n_mel_channels=MELS, target_sample_rate=SR,
                                                                mel_spec_type="vocos"),
                          odeint_kwargs=dict(method="euler"), vocab_char_map=vmap).eval()
    bb = vm["models"].VocosBackbone(input_channels=MELS, dim=16, intermediate_dim=32, num_layers=2)
    head = vm["heads"].ISTFTHead(dim=16, n_fft=NFFT, hop_length=HOP, padding="center")
    randomize(bb, 2)
    randomize(head, 3)
    bb.eval(), head.eval()

    class Vocoder:
        def decode(self, mel):
            return head(bb(mel))

    # The constants infer_batch_process reads from its module.
    infer.target_sample_rate, infer.hop_length = SR, HOP

    g = torch.Generator().manual_seed(4)
    n = int(0.3 * SR)
    t = torch.arange(n) / SR
    audio = (0.03 * torch.sin(2 * math.pi * 330 * t) + 0.02 * torch.randn(n, generator=g))[None].float()
    ref_text = "नमस्ते दुनिया. "  # as preprocess_ref_audio_text leaves it
    gen_text = "आज मौसम अच्छा है, चलो!"

    rec = {}
    orig_randn = torch.randn

    def randn(*a, **k):
        x = orig_randn(*a, **k)
        rec.setdefault("noise", x.clone())
        return x

    orig_sample = model.sample

    def sample(*a, **k):
        out, traj = orig_sample(*a, **k)
        rec["out"], rec["traj"] = out.clone(), traj.clone()
        rec["duration"] = k["duration"]
        rec["text"] = k["text"]
        return out, traj

    calls = []
    orig_fwd = dit.forward

    def fwd(*a, **k):
        y = orig_fwd(*a, **k)
        if len(calls) < 2:
            calls.append(y.clone())
        return y

    dit.forward = fwd
    model.sample = sample
    torch.manual_seed(7)
    torch.randn = randn
    try:
        with torch.no_grad():
            wave, sr, spec = infer.infer_batch_process((audio, SR), ref_text, [gen_text], model, Vocoder(),
                                                       mel_spec_type="vocos", progress=None, target_rms=0.1,
                                                       cross_fade_duration=0.15, nfe_step=NFE, cfg_strength=CFG,
                                                       sway_sampling_coef=SWAY, speed=1, fix_duration=None, device="cpu")
    finally:
        torch.randn = orig_randn
    rms = float(torch.sqrt(torch.mean(torch.square(audio))))
    with torch.no_grad():
        cond = model.mel_spec(audio * 0.1 / rms)[0]  # (mels, frames)
    text_ids = f5["utils"].list_str_to_idx(rec["text"], vmap)[0]

    sd = {"ema_model._orig_mod." + k: v.contiguous() for k, v in model.state_dict().items()
          if not k.startswith("mel_spec.")}
    sd.update({"vocoder._orig_mod.backbone." + k: v.contiguous() for k, v in bb.state_dict().items()})
    sd.update({"vocoder._orig_mod.head." + k: v.contiguous() for k, v in head.state_dict().items()})
    sd["vocoder._orig_mod.feature_extractor.mel_spec.mel_scale.fb"] = melscale_fbanks(NFFT // 2 + 1, 0.0, float(SR // 2), MELS, SR)
    save_file(sd, os.path.join(d, "model.safetensors"))
    ref = {"audio": audio[0], "cond_mel": cond.contiguous(), "text_ids": text_ids.to(torch.int64),
           "noise": rec["noise"].contiguous(), "trajectory": rec["traj"][:, 0].contiguous(),
           "pred0": calls[0][0].contiguous(), "null0": calls[1][0].contiguous(),
           "out": rec["out"][0].contiguous(), "mel": torch.from_numpy(spec).contiguous(),
           "wave": torch.from_numpy(wave).float().contiguous()}
    save_file(ref, os.path.join(d, "ref.safetensors"))
    meta = dict(f5=cfg, mel_dim=MELS, vocab_size=vsize, vocos=dict(sample_rate=SR, n_fft=NFFT, hop_length=HOP, n_mels=MELS,
                dim=16, intermediate_dim=32, num_layers=2, padding="center"),
                ref_text=ref_text, gen_text=gen_text, nfe=NFE, cfg=CFG, sway=SWAY, target_rms=0.1,
                duration=int(rec["duration"]), ref_rms=rms, chars=rec["text"][0])
    with open(os.path.join(d, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("duration", rec["duration"], "trajectory", tuple(rec["traj"].shape), "wave", wave.shape, float(abs(wave).max()))


if __name__ == "__main__":
    main()
