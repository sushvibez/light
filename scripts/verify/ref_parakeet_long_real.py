#!/usr/bin/env python3
"""Long-audio Parakeet reference for models/parakeet_real_test.go: NeMo
itself (nemo_toolkit's ASRModel) on nvidia/parakeet-tdt-0.6b-v3's .nemo
checkpoint, F32, with the model card's long-audio recipe:

    asr_model.change_attention_model(self_attention_model="rel_pos_local_attn", att_context_size=[256, 256])

    python -I scripts/verify/ref_parakeet_long_real.py <out_dir> <clip.wav ...>

Clips: 16 kHz mono 16-bit WAVs over 40 s (Light's full-attention limit).
Per clip the preprocessor's log-mel (dither 0 and no padding, as
transcribe() sets them), the encoder with full attention first (its
greedy text kept for comparison), then with local attention: the encoder
output and the greedy TDT ids and text of NeMo's decoding. Environment:
DEVICE cuda (default when present) or cpu.

Writes <out_dir>/ref.safetensors (per clip i: audio.<i>, mel.<i>
(n_mels x valid frames), enc.<i> (frames x d_model, local attention)) and
ref.json in ref_parakeet_real.py's layout, with att_context 256, the
full-attention text per clip and the seconds of each encoder pass.
"""
import json
import os
import sys
import time
import wave

import numpy as np
import torch
from safetensors.torch import save_file

from nemo.collections.asr.models import ASRModel

out_dir, clips = sys.argv[1], sys.argv[2:]
REPO, W = "nvidia/parakeet-tdt-0.6b-v3", 256
dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(out_dir, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


model = ASRModel.from_pretrained(REPO, map_location=dev).float().eval()
fz = model.preprocessor.featurizer
fz.dither, fz.pad_to = 0.0, 0  # as transcribe() runs it


def hyp_of(out):
    h = out[0] if isinstance(out, (list, tuple)) else out
    while isinstance(h, (list, tuple)):
        h = h[0]
    ids = h.y_sequence.tolist() if torch.is_tensor(h.y_sequence) else list(h.y_sequence)
    return [int(i) for i in ids], h.text


def encode(mel, n):
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    enc, enc_len = model.encoder(audio_signal=mel, length=n)
    if dev == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    hyps = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=enc_len,
                                                          return_hypotheses=True)
    return enc, int(enc_len[0]), hyp_of(hyps), secs


tensors, runs, full = {}, [], []
with torch.no_grad():
    mels = []
    for i, clip in enumerate(clips):
        audio = read_wav(clip)
        x = torch.from_numpy(audio)[None].to(dev)
        mel, n = model.preprocessor(input_signal=x, length=torch.tensor([len(audio)], device=dev))
        valid = int(n[0])
        mel = mel[:, :, :valid]
        mels.append((mel, n))
        _, _, (ids, text), secs = encode(mel, n)
        full.append(dict(text=text, ids=ids, encode_s=secs))
        print(f"{clip}: {len(audio) / 16000:.1f} s; full attention ({secs:.2f} s): {text[:200]!r}", flush=True)
        tensors[f"audio.{i}"] = torch.from_numpy(audio)
        tensors[f"mel.{i}"] = mel[0].float().cpu().contiguous()
    model.change_attention_model(self_attention_model="rel_pos_local_attn", att_context_size=[W, W])
    model.eval()
    print("attention:", type(model.encoder.layers[0].self_attn).__name__, model.encoder.att_context_size, flush=True)
    for i, clip in enumerate(clips):
        mel, n = mels[i]
        encode(mel, n)  # warm-up
        enc, n_enc, (ids, text), secs = encode(mel, n)
        print(f"{clip}: local attention ({secs:.2f} s): {len(ids)} tokens: {text[:200]!r}", flush=True)
        same = sum(a == b for a, b in zip(ids, full[i]["ids"]))
        print(f"  {same} of {len(ids)} ids as with full attention ({len(full[i]['ids'])})", flush=True)
        tensors[f"enc.{i}"] = enc[0, :, :n_enc].T.float().cpu().contiguous()
        runs.append(dict(clip=os.path.basename(clip), ids=ids, text=text, valid_frames=int(n[0]),
                         encoder_frames=n_enc, seconds=secs, full_attention=full[i]))
save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
import nemo  # noqa: E402

with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(dict(repo=REPO, model_type="parakeet_tdt", device=dev, att_context=W, nemo=nemo.__version__,
                   torch=torch.__version__, runs=runs), f, ensure_ascii=False, indent=1)
print("wrote", out_dir)
