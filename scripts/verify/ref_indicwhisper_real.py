#!/usr/bin/env python3
"""Real-weight IndicWhisper reference for models/indicwhisper_real_test.go:
transformers' WhisperForConditionalGeneration on an AI4Bharat IndicWhisper
model folder (Vistaar, MIT), greedy, F32.

    python -I scripts/verify/ref_indicwhisper_real.py <out_dir> <model_dir> <lang> [clip.wav ...]

model_dir is one folder of a Vistaar zip, e.g. hindi_models/
whisper-medium-hi_alldata_multigpu from
https://indicwhisper.objectstore.e2enetworks.net/hindi_models.zip (4.3 GB:
a medium and a large model), or a Hub mirror's snapshot. lang is the
Whisper code (hi, ta, bn, ...) or "or" for Odia, which has no language
token (the Vistaar README decodes it with language=None). Clips: 16 kHz
mono 16-bit WAVs of at most 30 s; default testdata/whisper/
front_center_16k.wav. Environment: DEVICE cuda (default when present) or
cpu; MAX_NEW_TOKENS (224).

Decoding is the loop Light runs: prompt <|sot|> [<|lang|>] <|transcribe|>
<|notimestamps|>, greedy, suppress_tokens on every step and
begin_suppress_tokens on the first (from generation_config.json, else
config.json), stop at EOS. transformers' own generate is not used: the
whisper-large folders ship a generation_config.json without lang_to_id,
which it needs.

Writes <out_dir>/ref.safetensors, per clip i: audio.<i>, mel.<i> (80 x
3000), enc.<i> (1500 x d_model); ref.json: model, lang, the prompt, per
clip the generated ids, the text (WhisperTokenizer from vocab.json and
merges.txt, special tokens skipped) and the seconds from audio to ids
(timed on a second pass, after a warm-up pass over the clips).
"""
import json
import os
import sys
import time
import wave

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

out_dir, model_dir, lang = sys.argv[1], sys.argv[2], sys.argv[3]
clips = sys.argv[4:] or [os.path.join(os.path.dirname(__file__), "..", "..", "testdata", "whisper",
                                      "front_center_16k.wav")]
dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
max_new = int(os.environ.get("MAX_NEW_TOKENS", "224"))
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


def load_json(name):
    p = os.path.join(model_dir, name)
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


model = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).to(dev).eval()
fe = WhisperFeatureExtractor.from_pretrained(model_dir)
tok = WhisperTokenizer.from_pretrained(model_dir)
cfg, gen = load_json("config.json"), load_json("generation_config.json")
added = load_json("added_tokens.json") or {t: tok.convert_tokens_to_ids(t) for t in tok.additional_special_tokens}
sot, eot = cfg["decoder_start_token_id"], cfg["eos_token_id"]
prompt = [sot]
if f"<|{lang}|>" in added:
    prompt.append(added[f"<|{lang}|>"])
elif lang != "or":
    sys.exit(f"{lang}: no <|{lang}|> token (only Odia, 'or', is decoded without one)")
prompt += [added["<|transcribe|>"], added["<|notimestamps|>"]]
suppress = gen.get("suppress_tokens", cfg.get("suppress_tokens")) or []
begin = gen.get("begin_suppress_tokens", cfg.get("begin_suppress_tokens")) or []
tensors, runs = {}, []
for i, clip in enumerate(clips * 2):
    # The clips run twice; the first pass warms up, the second is timed and kept.
    warm = i < len(clips)
    i %= len(clips)
    audio = read_wav(clip)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    mel = fe(audio, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
    with torch.no_grad():
        enc = model.model.encoder(mel).last_hidden_state
        ids, past, x, new = list(prompt), None, torch.tensor([prompt], device=dev), []
        for step in range(max_new):
            o = model(encoder_outputs=(enc,), decoder_input_ids=x, past_key_values=past, use_cache=True)
            past = o.past_key_values
            logits = o.logits[0, -1].float()
            logits[suppress] = -float("inf")
            if step == 0:
                logits[begin] = -float("inf")
            k = int(logits.argmax())
            if k == eot:
                break
            new.append(k)
            x = torch.tensor([[k]], device=dev)
    if dev == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    if warm:
        continue
    text = tok.decode(new, skip_special_tokens=True)
    print(f"{clip}: {text!r} ({len(new)} tokens; {secs * 1000:.0f} ms for {len(audio) / 16000:.1f} s of audio)")
    tensors[f"audio.{i}"] = torch.from_numpy(audio)
    tensors[f"mel.{i}"] = mel[0].float().cpu().contiguous()
    tensors[f"enc.{i}"] = enc[0].float().cpu().contiguous()
    runs.append(dict(clip=os.path.basename(clip), ids=new, text=text, seconds=secs))
save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(dict(model=os.path.abspath(model_dir), lang=lang, prompt=prompt, max_new_tokens=max_new, device=dev,
                   torch=torch.__version__, runs=runs), f, ensure_ascii=False, indent=1)
print("wrote", out_dir)
