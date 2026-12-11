#!/usr/bin/env python3
"""Real-weight Parakeet reference for models/parakeet_real_test.go:
transformers' ParakeetForTDT (or -RNNT / -CTC) on nvidia/parakeet-tdt-0.6b-v3
(CC BY 4.0; 2.5 GB of F32 safetensors), greedy, F32.

    python -I scripts/verify/ref_parakeet_real.py <out_dir> [repo] [clip.wav ...]

Clips default to testdata/whisper/front_center_16k.wav; give 16 kHz mono
WAVs (16-bit PCM). The features are ParakeetFeatureExtractor's code with
transformers' slaney filterbank (the class itself wants librosa).
Environment: DEVICE cuda (default when present) or cpu.

Writes <out_dir>/ref.safetensors, per clip i: audio.<i>, mel.<i>
(n_mels, valid frames), enc.<i> (encoder output, valid rows), and
ref.json: repo, model_type, per clip the ids (blank removed), the decoded
text, the frame counts and the seconds for features-to-ids (timed on a
second pass, after a warm-up pass over the clips).
"""
import json
import os
import sys
import time
import wave

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer, ParakeetForCTC, ParakeetForRNNT, ParakeetForTDT
from transformers.audio_utils import mel_filter_bank

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "nvidia/parakeet-tdt-0.6b-v3"
clips = sys.argv[3:] or [os.path.join(os.path.dirname(__file__), "..", "..", "testdata", "whisper",
                                      "front_center_16k.wav")]
dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(out_dir, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2, f"{path}: want 16 kHz 16-bit PCM"
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
    return x


def features(wave_, n_mels):
    fb = mel_filter_bank(num_frequency_bins=257, num_mel_filters=n_mels, min_frequency=0.0, max_frequency=8000,
                         sampling_rate=16000, norm="slaney", mel_scale="slaney")
    fb = torch.from_numpy(fb.T.astype(np.float32))
    x = torch.from_numpy(wave_)[None]
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], dim=1)
    stft = torch.stft(x, 512, hop_length=160, win_length=400, window=torch.hann_window(400, periodic=False),
                      return_complex=True, pad_mode="constant")
    mag = torch.view_as_real(stft)
    mag = torch.sqrt(mag.pow(2).sum(-1)).pow(2)
    mel = torch.log(fb @ mag + 2 ** -24).permute(0, 2, 1)
    length = torch.tensor([len(wave_) // 160])
    mask = torch.arange(mel.shape[1])[None, :] < length[:, None]
    m = mask.unsqueeze(-1)
    xm = mel * m
    mean = (xm.sum(dim=1) / length.unsqueeze(-1)).unsqueeze(1)
    var = ((xm - mean) ** 2 * m).sum(dim=1) / (length - 1).unsqueeze(-1)
    mel = (mel - mean) / (torch.sqrt(var).unsqueeze(1) + 1e-5) * m
    return mel, mask.long(), int(length[0])


cfg = AutoConfig.from_pretrained(repo)
cls = {"parakeet_tdt": ParakeetForTDT, "parakeet_rnnt": ParakeetForRNNT, "parakeet_ctc": ParakeetForCTC}[cfg.model_type]
model = cls.from_pretrained(repo, dtype=torch.float32).to(dev).eval()
tok = AutoTokenizer.from_pretrained(repo)
n_mels = cfg.encoder_config.num_mel_bins
V = cfg.vocab_size
blank = getattr(cfg, "blank_token_id", None)
if blank is None:
    blank = cfg.pad_token_id
tensors, runs = {}, []
for i, clip in enumerate(clips * 2):
    # The clips run twice; the first pass warms up, the second is timed and kept.
    warm = i < len(clips)
    i %= len(clips)
    audio = read_wav(clip)
    mel, mask, valid = features(audio, n_mels)
    mel, mask = mel.to(dev), mask.to(dev)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        if cfg.model_type == "parakeet_ctc":
            enc = model.encoder(input_features=mel, attention_mask=mask)
            seq = model.generate(input_features=mel, attention_mask=mask)[0].tolist()
            n_enc = int(enc.attention_mask.sum())
            ids, prev = [], -1
            for k in seq[:n_enc]:
                if k != prev and k != blank:
                    ids.append(k)
                prev = k
            hidden = enc.last_hidden_state
        else:
            out = model.get_audio_features(input_features=mel, attention_mask=mask)
            n_enc = int(out.attention_mask.sum())
            kw = {}
            if cfg.model_type == "parakeet_tdt":
                kw["suppress_tokens"] = list(range(V, V + len(cfg.durations)))
            gen = model.generate(input_features=mel, attention_mask=mask, decoder_start_token_id=blank,
                                 pad_token_id=blank, eos_token_id=None, **kw)
            ids = [int(x) for x in gen.sequences[0, 1:] if int(x) != blank]
            hidden = out.last_hidden_state
    if dev == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    if warm:
        continue
    text = tok.decode(ids, skip_special_tokens=True)
    print(f"{clip}: {text!r} ({len(ids)} tokens; {secs * 1000:.0f} ms for {len(audio) / 16000:.1f} s of audio)")
    tensors[f"audio.{i}"] = torch.from_numpy(audio)
    tensors[f"mel.{i}"] = mel[0, :valid].T.float().cpu().contiguous()
    tensors[f"enc.{i}"] = hidden[0, :n_enc].float().cpu().contiguous()
    runs.append(dict(clip=os.path.basename(clip), ids=ids, text=text, valid_frames=valid, encoder_frames=n_enc,
                     seconds=secs))
save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
import transformers  # noqa: E402

with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(dict(repo=repo, model_type=cfg.model_type, device=dev, transformers=transformers.__version__,
                   torch=torch.__version__, runs=runs), f, ensure_ascii=False, indent=1)
print("wrote", out_dir)
