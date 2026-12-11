#!/usr/bin/env python3
"""Real-weight Canary-Qwen reference for models/canary_qwen_real_test.go:
NeMo's SALM on nvidia/canary-qwen-2.5b (CC BY 4.0; 5.1 GB of BF16
safetensors, Qwen/Qwen3-1.7B's config and tokenizer), greedy.

    python -I scripts/verify/ref_canary_qwen_real.py <out_dir> [clip.wav ...]

Needs NeMo from its main branch (the model card's install line, with
PyTorch 2.6+). Clips default to testdata/whisper/front_center_16k.wav; give
16 kHz mono 16-bit WAVs of at most 40 s (the training maximum; Light cuts
longer audio into 40 s chunks). Environment: DEVICE cuda (default when
present) or cpu; DTYPE float32 (default: the run Light's F32 test replays)
or bfloat16 (the checkpoint's own precision); MAX_NEW_TOKENS (256).
NeMo's encoder on CUDA differs from its own CPU run by about 6e-4 relative
even with TF32 off; Light (CUDA or CPU) is within 4e-6 of the CPU run, so
DEVICE=cpu gives the tight encoder comparison.

Per clip the script runs SALM's own pieces: perception.preprocessor
(features), perception.encoder, perception.proj, then SALM.generate with
the model card's prompt "Transcribe the following: <|audioplaceholder|>".

Writes <out_dir>/ref.safetensors, per clip i: audio.<i>, mel.<i> (128 x
valid frames), enc.<i> (encoder output, valid rows), emb.<i> (projected
rows), and the featurizer's window / fb as NeMo holds them after loading;
ref.json: repo, dtype, the prompt ids, per clip the answer ids (EOS
removed), the text, the frame counts and the seconds SALM.generate takes
from audio to ids (timed on a second pass, after a warm-up pass over the
clips).
"""
import json
import os
import sys
import time
import wave

import numpy as np
import torch
from safetensors.torch import save_file

from nemo.collections.speechlm2.models import SALM

out_dir = sys.argv[1]
clips = sys.argv[2:] or [os.path.join(os.path.dirname(__file__), "..", "..", "testdata", "whisper",
                                      "front_center_16k.wav")]
repo = "nvidia/canary-qwen-2.5b"
dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
dtype = getattr(torch, os.environ.get("DTYPE", "float32"))
max_new = int(os.environ.get("MAX_NEW_TOKENS", "256"))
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


model = SALM.from_pretrained(repo).to(dev).eval()
model = model.to(dtype)
feat = model.perception.preprocessor.featurizer
prompt_text = f"Transcribe the following: {model.audio_locator_tag}"
tensors = {"window": feat.window.float().cpu().contiguous(), "fb": feat.fb.float().cpu().contiguous()}
runs = []
prompt_ids = None
for i, clip in enumerate(clips * 2):
    # The clips run twice; the first pass warms up, the second is timed and kept.
    warm = i < len(clips)
    i %= len(clips)
    audio = read_wav(clip)
    sig = torch.from_numpy(audio)[None].to(dev)
    sig_len = torch.tensor([len(audio)], device=dev)
    with torch.no_grad():
        mel, mel_len = model.perception.preprocessor(input_signal=sig.float(), length=sig_len)
        enc, enc_len = model.perception.encoder(audio_signal=mel.to(dtype), length=mel_len)
        emb = model.perception.proj(enc.transpose(1, 2))
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ids = model.generate(prompts=[[{"role": "user", "content": prompt_text}]], audios=sig.to(dtype),
                             audio_lens=sig_len, max_new_tokens=max_new)[0].tolist()
        if dev == "cuda":
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
    if warm:
        continue
    if model.text_eos_id in ids:
        ids = ids[:ids.index(model.text_eos_id)]
    text = model.tokenizer.ids_to_text(ids)
    if prompt_ids is None:
        from nemo.collections.common.prompts import PromptFormatter
        fmt = PromptFormatter.resolve(model.cfg.prompt_format)(model.tokenizer)
        prompt_ids = fmt.encode_dialog(turns=[{"role": "user", "content": prompt_text}])["input_ids"].tolist()
    valid, n_enc = int(mel_len[0]), int(enc_len[0])
    print(f"{clip}: {text!r} ({len(ids)} tokens, {valid} frames, {n_enc} encoder rows; "
          f"{secs * 1000:.0f} ms for {len(audio) / 16000:.1f} s of audio)")
    tensors[f"audio.{i}"] = torch.from_numpy(audio)
    tensors[f"mel.{i}"] = mel[0, :, :valid].float().cpu().contiguous()
    tensors[f"enc.{i}"] = enc[0, :, :n_enc].T.float().cpu().contiguous()
    tensors[f"emb.{i}"] = emb[0, :n_enc].float().cpu().contiguous()
    runs.append(dict(clip=os.path.basename(clip), ids=ids, text=text, valid_frames=valid, encoder_frames=n_enc,
                     seconds=secs))
save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(dict(repo=repo, dtype=str(dtype).replace("torch.", ""), device=dev, torch=torch.__version__,
                   prompt=prompt_text, prompt_ids=prompt_ids, audio_tag_id=model.audio_locator_tag_id,
                   eos=model.text_eos_id, max_new_tokens=max_new, runs=runs), f, ensure_ascii=False, indent=1)
print("wrote", out_dir)
