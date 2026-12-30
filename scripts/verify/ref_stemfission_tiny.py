#!/usr/bin/env python3
"""Tiny seeded Stem Fission models and the release's outputs, for
models/stemfission_test.go.

    python -I scripts/verify/ref_stemfission_tiny.py <stem-fission checkout> <out dir>

<stem-fission checkout> is github.com/facebookresearch/stem-fission. Two
models share one encoder (dim 128, depth 1, 2 heads):

  a  a v1-Small-like separator (2 stems, strides 1 2 4 2 1, gated convs,
     value gain), song a: 8.2 s of stereo noise and tones at 4 kHz
     (resampled to 44.1 kHz and back; 4 overlapping chunks), quality medium
  b  a v1-Large / dereverb-like separator (1 stem plus the rest, 2
     refinement embeddings run for 3 passes, band bias, loudest channel,
     no edge extension), song b: 1 s at 44.1 kHz

Writes encoder.pt, sep_a.pt, sep_b.pt (float16 state dicts, as the
release's checkpoints; the references use the same rounded weights) and ref.safetensors: the songs and outputs, and for song b's
only chunk the encoder's log-mel and features, the spectral encoder
tokens and the masks of the first pass (frame slices), and each pass's
estimates.
"""
import os, sys

import torch
from safetensors.torch import save_file

src, out = sys.argv[1:3]
sys.path.insert(0, src)
from stem_fission import encoder as E  # noqa: E402
from stem_fission import separator as S  # noqa: E402
from stem_fission.pipeline import StemSeparator  # noqa: E402

torch.manual_seed(0)
torch.set_grad_enabled(False)


def randomize(m):
    for name, p in m.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        if p.ndim >= 2 and leaf == "weight":
            fan = p[0].numel()
            p.copy_(torch.randn_like(p) / fan**0.5)
        elif leaf == "weight":  # norms
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif leaf == "bias" and p.ndim == 1:
            p.copy_(0.05 * torch.randn_like(p))
        else:  # queries, attention biases, layer weights, pass embeddings, value gains
            p.copy_(0.5 * torch.randn_like(p))
        p.copy_(p.half().float())  # stored in float16
    return m.eval()


enc_cfg = E.EncoderConfig(dim=128, depth=1, heads=2)
encoder = randomize(E.AudioEncoder(enc_cfg))
enc_b = E.AudioEncoder(E.EncoderConfig(dim=128, depth=1, heads=2, loudest_channel=True)).eval()
enc_b.load_state_dict(encoder.state_dict())
cfg_a = S.SeparatorConfig(stems=2, dim=16, heads=2, bands=8, spectral_dim=8, spectral_heads=2, feature_layers=2,
                          strides=(1, 2, 4, 2, 1), conv_kernel=3, value_gain=True)
cfg_b = S.SeparatorConfig(stems=1, dim=16, heads=1, bands=8, spectral_dim=8, spectral_heads=2, feature_layers=2,
                          refinement_passes=2, band_bias=True)
sep_a = randomize(S.Separator(cfg_a))
sep_b = randomize(S.Separator(cfg_b))
os.makedirs(out, exist_ok=True)
for name, m in (("encoder", encoder), ("sep_a", sep_a), ("sep_b", sep_b)):
    torch.save({k: v.half().contiguous() for k, v in m.state_dict().items()}, os.path.join(out, name + ".pt"))


def tones(rate, seconds, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(rate * seconds)) / rate
    x = 0.1 * torch.randn(2, len(t), generator=g)
    x[0] += 0.3 * torch.sin(2 * torch.pi * 220 * t) + 0.2 * torch.sin(2 * torch.pi * 1250 * t)
    x[1] += 0.25 * torch.sin(2 * torch.pi * 330 * t + 1)
    return x.float()


refs = {}
song_a = tones(4000, 8.2, 1)
pipe_a = StemSeparator(encoder, {("s0", "s1"): sep_a}, ("s0", "s1"), residual=None, extend_edges=True, passes=1, overlap=2)
sa = pipe_a.separate(song_a, 4000)
refs["a.song"] = song_a
refs["a.stems"] = torch.stack([sa["s0"], sa["s1"]])

song_b = tones(44100, 1.0, 2)
song_b[1] *= 1.5  # the right channel is louder
pipe_b = StemSeparator(enc_b, {("v",): sep_b}, ("v", "rest"), residual="rest", extend_edges=False, passes=3, overlap=4)
sb = pipe_b.separate(song_b, 44100)
refs["b.song"] = song_b
refs["b.stems"] = torch.stack([sb["v"], sb["rest"]])

# Stages of song b's only chunk.
chunk = song_b[None]
mono = enc_b._downmix(chunk)
mono = E.resample(mono, S.SAMPLE_RATE, E.SAMPLE_RATE)
mel = E.log_mel_spectrogram(mono)
refs["b.mel"] = mel[0]
feats = enc_b(chunk)
refs["b.features"] = feats[0, :12]
padded = torch.nn.functional.pad(chunk, (0, S.SAMPLE_RATE * 8 - chunk.shape[-1]))
tokens, masks, passes = [], [], []
orig_encoder_forward = sep_b.encoder.forward
orig_decoder_forward = sep_b.decoder.forward
sep_b.encoder.forward = lambda x: tokens.append(orig_encoder_forward(x)) or tokens[-1]
sep_b.decoder.forward = lambda x: masks.append(orig_decoder_forward(x)) or masks[-1]
orig_estimate = sep_b._estimate
sep_b._estimate = lambda *a: passes.append(orig_estimate(*a)) or passes[-1]
est = sep_b(padded, feats, 3)
refs["b.enc_tokens"] = tokens[0][0, :12]
refs["b.masks"] = masks[0][0, :, :12, :64]
for i, p in enumerate(passes):
    refs[f"b.pass{i}"] = p[0, ..., :4000]  # before the sum correction
save_file({k: v.contiguous().float() for k, v in refs.items()}, os.path.join(out, "ref.safetensors"))
for k, v in refs.items():
    print(k, tuple(v.shape), f"{v.abs().max().item():.4g}")
