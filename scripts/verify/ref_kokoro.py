#!/usr/bin/env python3
"""Tiny random-weight Kokoro reference for models/kokoro_test.go, built from
the `kokoro` package's own modules (kokoro 0.9.4: CustomAlbert,
ProsodyPredictor, TextEncoder, Decoder / Generator) and run through
KModel.forward_with_tokens on CPU, F32.

The decoder hard-codes its widths (1024, 512, 64); TinyDecoder only makes
them arguments, reusing AdainResBlk1d and Generator unchanged. The source's
Gaussian noise is replaced by a hash sequence Go reproduces (kokoroHashNoise).
The generator's input spectrogram is saved too (har.npy): its phase is
ill-conditioned wherever the magnitude is tiny, and the F0 curve's float32
rounding integrates into the sine phase, so the Go test checks the decoder
on this exact input and the spectrogram on its own.

    python scripts/verify/ref_kokoro.py models/testdata/kokoro-tiny models/testdata/kokoro-tiny.json
"""
import collections, json, os, sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
from transformers import AlbertConfig


def stub_espeak():
    """kokoro imports misaki.espeak (espeak-ng through phonemizer) at import
    time; nothing here uses it, so stand-ins keep it from being installed."""
    import types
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
from kokoro.istftnet import AdainResBlk1d, Decoder, Generator
from kokoro.model import KModel
from kokoro.modules import CustomAlbert, ProsodyPredictor, TextEncoder

out_dir, out_json = sys.argv[1], sys.argv[2]
torch.manual_seed(7)

from huggingface_hub import hf_hub_download
vocab = json.load(open(hf_hub_download("hexgrad/Kokoro-82M", "config.json"), encoding="utf-8"))["vocab"]
cfg = {
    "istftnet": {"upsample_kernel_sizes": [20, 12], "upsample_rates": [10, 6], "gen_istft_hop_size": 5,
                 "gen_istft_n_fft": 20, "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                 "resblock_kernel_sizes": [3, 7, 11], "upsample_initial_channel": 16},
    "dim_in": 64, "dropout": 0.2, "hidden_dim": 24, "max_conv_dim": 512, "max_dur": 4, "multispeaker": True,
    "n_layer": 2, "n_mels": 80, "n_token": 178, "style_dim": 128, "text_encoder_kernel_size": 5,
    "plbert": {"hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 48, "max_position_embeddings": 64,
               "num_hidden_layers": 3, "dropout": 0.1, "embedding_size": 16},
    "vocab": vocab,
}
DEC_HID, DEC_ASR = 40, 6
F0_BIAS, F0_GAIN = float(os.environ.get("F0_BIAS", 30)), float(os.environ.get("F0_GAIN", 60))


class TinyDecoder(Decoder):
    def __init__(self, dim_in, style_dim, resblock_kernel_sizes, upsample_rates, upsample_initial_channel,
                 resblock_dilation_sizes, upsample_kernel_sizes, gen_istft_n_fft, gen_istft_hop_size):
        nn.Module.__init__(self)
        self.encode = AdainResBlk1d(dim_in + 2, DEC_HID, style_dim)
        self.decode = nn.ModuleList()
        for _ in range(3):
            self.decode.append(AdainResBlk1d(DEC_HID + 2 + DEC_ASR, DEC_HID, style_dim))
        self.decode.append(AdainResBlk1d(DEC_HID + 2 + DEC_ASR, upsample_initial_channel, style_dim, upsample=True))
        self.F0_conv = weight_norm(nn.Conv1d(1, 1, kernel_size=3, stride=2, groups=1, padding=1))
        self.N_conv = weight_norm(nn.Conv1d(1, 1, kernel_size=3, stride=2, groups=1, padding=1))
        self.asr_res = nn.Sequential(weight_norm(nn.Conv1d(dim_in, DEC_ASR, kernel_size=1)))
        self.generator = Generator(style_dim, resblock_kernel_sizes, upsample_rates, upsample_initial_channel,
                                   resblock_dilation_sizes, upsample_kernel_sizes, gen_istft_n_fft, gen_istft_hop_size)


m = KModel.__new__(KModel)
nn.Module.__init__(m)
m.vocab = vocab
m.bert = CustomAlbert(AlbertConfig(vocab_size=cfg["n_token"], **cfg["plbert"]))
m.bert_encoder = nn.Linear(m.bert.config.hidden_size, cfg["hidden_dim"])
m.context_length = m.bert.config.max_position_embeddings
m.predictor = ProsodyPredictor(style_dim=cfg["style_dim"], d_hid=cfg["hidden_dim"], nlayers=cfg["n_layer"],
                               max_dur=cfg["max_dur"], dropout=cfg["dropout"])
m.text_encoder = TextEncoder(channels=cfg["hidden_dim"], kernel_size=cfg["text_encoder_kernel_size"],
                             depth=cfg["n_layer"], n_symbols=cfg["n_token"])
m.decoder = TinyDecoder(dim_in=cfg["hidden_dim"], style_dim=cfg["style_dim"], **cfg["istftnet"])
m.eval()

with torch.no_grad():
    for n, p in m.named_parameters():
        if "alpha" in n:
            p.uniform_(0.6, 1.4)
        elif n.endswith("weight_g"):
            p.uniform_(0.5, 1.5)
        elif ("norm" in n.lower() or n.endswith("gamma")) and n.endswith(("weight", "gamma")) and p.dim() == 1:
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif "lstm" in n or "shared" in n:
            p.uniform_(-0.3, 0.3)
        else:
            p.normal_(0, 0.2)
    # A voiced / unvoiced mix: F0 around the 10 Hz voicing threshold's far side.
    m.predictor.F0_proj.bias.fill_(F0_BIAS)
    m.predictor.F0_proj.weight.mul_(F0_GAIN)
    m.predictor.duration_proj.linear_layer.weight.mul_(6.0)  # durations 1 to 4, not all 2
    # Keep exp(conv_post) near 1 so the audio stays at speech-like levels.
    m.decoder.generator.conv_post.weight_g.fill_(0.05)

os.makedirs(os.path.join(out_dir, "voices"), exist_ok=True)
sd = {k: collections.OrderedDict(("module." + n, t.detach().clone()) for n, t in getattr(m, k).state_dict().items())
      for k in ("bert", "bert_encoder", "predictor", "text_encoder", "decoder")}
torch.save(sd, os.path.join(out_dir, "kokoro-tiny.pth"))
with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=1)
pack = 0.5 * torch.randn(16, 1, 2 * cfg["style_dim"])
torch.save(pack, os.path.join(out_dir, "voices", "tiny.pt"))

phonemes = "hˈɛlO wˈɜɹld!"
ids = [vocab[c] for c in phonemes if c in vocab]
ref_s = pack[len(phonemes) - 1]
input_ids = torch.LongTensor([[0, *ids, 0]])


def hash_noise(n):
    i = torch.arange(n, dtype=torch.int64)
    return (((i * 1103515245 + 12345) % 2**31).double() / 2**31 * 2 - 1) * 1.7


cap = {}
m.bert.register_forward_hook(lambda mod, a, o: cap.__setitem__("bert", o))
m.predictor.text_encoder.register_forward_hook(lambda mod, a, o: cap.__setitem__("d", o))
m.text_encoder.register_forward_hook(lambda mod, a, o: cap.__setitem__("t_en", o))
# The source spectrogram (harmonics' STFT magnitude and phase) entering the generator.
m.decoder.generator.noise_convs[0].register_forward_pre_hook(lambda mod, a: cap.__setitem__("har", a[0]))
f0n = m.predictor.F0Ntrain
def f0n_hook(x, s):
    F0, N = f0n(x, s)
    cap["f0"], cap["n"] = F0, N
    return F0, N
m.predictor.F0Ntrain = f0n_hook

orig_randn_like = torch.randn_like
torch.randn_like = lambda t, **kw: hash_noise(t.numel()).float().reshape(t.shape)
try:
    with torch.no_grad():
        audio, dur = m.forward_with_tokens(input_ids, ref_s, 1.0)
        first = dict(cap)
        audio_fast, dur_fast = m.forward_with_tokens(input_ids, ref_s, 1.3)
finally:
    torch.randn_like = orig_randn_like

r = lambda t: [float("%.7g" % v) for v in t.detach().flatten().tolist()]
f0 = first["f0"].flatten()
print("ids", len(ids) + 2, "frames", int(dur.sum()), "audio", audio.numel(),
      "voiced %.2f" % float((f0 > 10).float().mean()), "f0 %.1f..%.1f" % (float(f0.min()), float(f0.max())), "rms %.4f" % float(audio.pow(2).mean().sqrt()))
np.save(os.path.join(out_dir, "har.npy"), first["har"][0].numpy())
json.dump({
    "phonemes": phonemes, "ids": input_ids.flatten().tolist(), "ref_s": r(ref_s),
    "bert": r(first["bert"]), "d": r(first["d"]), "dur": dur.tolist(), "f0": r(first["f0"]), "n": r(first["n"]),
    "t_en": r(first["t_en"].transpose(1, 2)), "audio": r(audio),
    "dur_fast": dur_fast.tolist(), "audio_fast_len": audio_fast.numel(),
}, open(out_json, "w"))
