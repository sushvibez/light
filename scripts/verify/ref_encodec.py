"""Tiny-weight reference for EnCodec (transformers' EncodecModel).

Usage: python -I ref_encodec.py <light testdata dir>
       python -I ref_encodec.py <out dir> --real <encodec_24khz folder>

Builds EncodecModel from transformers with small random configs (F32, CPU)
and saves it (save_pretrained) with an input clip, the first chunk's
encoder output, the codes, scales and the decoded audio to
<testdata>/encodec-tiny/<case>/:

  causal: the 24 kHz layout (mono, causal convolutions, weight norm).
  chunked: the 48 kHz layout (stereo, normalized chunks with overlap-add,
           non-causal convolutions, time group norm, two dilated residual
           layers per stage).

With --real it runs a released checkpoint on a 1 s chirp at 6 kbps for
models/encodec_test.go: <out dir>/ref.safetensors, ref.json.
"""
import json
import math
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import EncodecConfig, EncodecModel


def randomize(m, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("original0") or name.endswith("weight_g"):
                p.copy_(0.3 + 0.3 * torch.rand_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
        for name, b in m.named_buffers():
            if name.endswith("codebook.embed"):
                b.copy_(torch.randn_like(b) * 0.5)


def run(m, audio, bandwidth):
    with torch.no_grad():
        enc = m.encode(audio, bandwidth=bandwidth)
        codes, scales, pad = enc.audio_codes, enc.audio_scales, enc.last_frame_pad_length
        out = m.decode(codes, scales, last_frame_pad_length=pad)[0]
        first = audio[..., : (m.config.chunk_length or audio.shape[-1])]
        if m.config.normalize:
            mono = first.sum(1, keepdim=True) / first.shape[1]
            first = first / (mono.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8)
        emb = m.encoder(first)
    t = {"audio": audio[0].contiguous(), "embeddings": emb[0].contiguous(), "out": out[0].contiguous(),
         "codes": codes[:, 0].to(torch.int64).contiguous()}  # (frames, n_q, T)
    if scales[0] is not None:
        t["scales"] = torch.stack([s.view(-1)[0] for s in scales]).contiguous()
    return t, pad


def real(out_dir, folder):
    m = EncodecModel.from_pretrained(folder).float().eval()
    sr = m.config.sampling_rate
    t = torch.arange(sr) / sr
    audio = (0.5 * torch.sin(2 * math.pi * (200 + 600 * t) * t))[None, None].repeat(1, m.config.audio_channels, 1)
    ref, pad = run(m, audio, 6.0)
    os.makedirs(out_dir, exist_ok=True)
    save_file(ref, os.path.join(out_dir, "ref.safetensors"))
    with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
        json.dump({"bandwidth": 6.0, "pad": pad}, f)
    print("encodec real", tuple(ref["codes"].shape), tuple(ref["out"].shape))


def main():
    if len(sys.argv) > 3 and sys.argv[2] == "--real":
        return real(sys.argv[1], sys.argv[3])
    root = os.path.join(sys.argv[1], "encodec-tiny")
    cases = {
        "causal": (dict(sampling_rate=600, audio_channels=1, num_filters=4, upsampling_ratios=[3, 2], hidden_size=16,
                        codebook_size=32, target_bandwidths=[0.5, 2.0], num_lstm_layers=2, use_causal_conv=True,
                        norm_type="weight_norm", pad_mode="reflect"), 2.0, 1, 150),
        "chunked": (dict(sampling_rate=600, audio_channels=2, num_filters=4, upsampling_ratios=[3, 2], hidden_size=16,
                         codebook_size=32, target_bandwidths=[1.0, 2.0], num_lstm_layers=1, use_causal_conv=False,
                         norm_type="time_group_norm", pad_mode="reflect", normalize=True, chunk_length_s=0.1,
                         overlap=0.1, num_residual_layers=2), 1.0, 2, 150),
    }
    for i, (name, (cfg, bw, ch, n)) in enumerate(cases.items()):
        m = EncodecModel(EncodecConfig(**cfg)).float().eval()
        randomize(m, 10 + i)
        d = os.path.join(root, name)
        m.save_pretrained(d)
        torch.manual_seed(20 + i)
        audio = 0.3 * torch.randn((1, ch, n))
        ref, pad = run(m, audio, bw)
        save_file(ref, os.path.join(d, "ref.safetensors"))
        with open(os.path.join(d, "ref.json"), "w", encoding="utf-8") as f:
            json.dump({"bandwidth": bw, "pad": pad}, f)
        print(name, tuple(ref["codes"].shape), tuple(ref["out"].shape), pad, float(ref["out"].abs().mean()))


if __name__ == "__main__":
    main()
