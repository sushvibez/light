#!/usr/bin/env python3
"""Real-weight IndicConformer reference for models/parakeet_real_test.go
(TestIndicConformerRealMatchesReference): the official model_onnx.py
pipeline of ai4bharat/indic-conformer-600m-multilingual (MIT; gated: accept
its terms on the Hub once; about 2.5 GB) on onnxruntime, CPU, F32.

    python -I scripts/verify/ref_indicconformer_real.py <out_dir> [snapshot] [clip.wav ...]

snapshot is a local copy of the repo (default: snapshot_download of
ai4bharat/indic-conformer-600m-multilingual). Needs onnxruntime and onnx
(the README pins 1.20.1) besides torch and transformers. Clips default to
testdata/whisper/front_center_16k.wav; give 16 kHz mono 16-bit WAVs.
LANGS (default hi,ta,bn) picks the languages decoded.

For each clip: preprocessor.ts features, the ONNX encoder output, and per
language the ids of model_onnx.py's _ctc_decode (language columns of the
CTC logits, argmax, unique_consecutive, blank dropped) and _rnnt_decode
(SOS from config.json, language-local ids fed back, RNNT_MAX_SYMBOLS per
frame), with the texts; the texts are checked against IndicASRModel itself.

Writes <out_dir>/ref.safetensors (audio.<i>, mel.<i> (80, frames),
enc.<i> (frames', 1024)) and ref.json.
"""
import importlib.util
import json
import os
import sys
import wave

import numpy as np
import torch
from safetensors.torch import save_file

out_dir = sys.argv[1]
snap = sys.argv[2] if len(sys.argv) > 2 else None
clips = sys.argv[3:] or [os.path.join(os.path.dirname(__file__), "..", "..", "testdata", "whisper",
                                      "front_center_16k.wav")]
langs = os.environ.get("LANGS", "hi,ta,bn").split(",")
os.makedirs(out_dir, exist_ok=True)
if snap is None:
    from huggingface_hub import snapshot_download
    snap = snapshot_download("ai4bharat/indic-conformer-600m-multilingual")

import onnxruntime as ort  # noqa: E402

A = os.path.join(snap, "assets")
cfg = json.load(open(os.path.join(snap, "config.json")))
BLANK, SOS, MAXSYM = cfg["BLANK_ID"], cfg["SOS"], cfg["RNNT_MAX_SYMBOLS"]
L, H = cfg["PRED_RNN_LAYERS"], cfg["PRED_RNN_HIDDEN_DIM"]
vocab = json.load(open(os.path.join(A, "vocab.json"), encoding="utf-8"))
masks = json.load(open(os.path.join(A, "language_masks.json")))
pre = torch.jit.load(os.path.join(A, "preprocessor.ts"), map_location="cpu")
sess = {n: ort.InferenceSession(os.path.join(A, n + ".onnx"), providers=["CPUExecutionProvider"])
        for n in ["encoder", "ctc_decoder", "rnnt_decoder", "joint_enc", "joint_pred", "joint_pre_net"]
        + [f"joint_post_net_{z}" for z in langs]}

spec = importlib.util.spec_from_file_location("indic_model_onnx", os.path.join(snap, "model_onnx.py"))
mo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mo)
official = mo.IndicASRModel(mo.IndicASRConfig(ts_folder=snap, **{k: v for k, v in cfg.items() if k != "auto_map"}))


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2, f"{path}: want 16 kHz 16-bit PCM"
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
    return x


def text(ids, lang):
    return "".join(vocab[lang][x] for x in ids).replace("▁", " ").strip()


def ctc_ids(enc, lang):
    logprobs = sess["ctc_decoder"].run(["logprobs"], {"encoder_output": enc})[0]
    lp = torch.from_numpy(logprobs[:, :, masks[lang]]).log_softmax(dim=-1)
    coll = torch.unique_consecutive(torch.argmax(lp[0], dim=-1), dim=-1)
    return [int(x) for x in coll if int(x) != BLANK]


def rnnt_ids(enc, lang):
    joint_enc = torch.from_numpy(sess["joint_enc"].run(["output"], {"input": enc.transpose(0, 2, 1)})[0])
    hyp = [SOS]
    state = (np.zeros((L, 1, H), dtype=np.float32), np.zeros((L, 1, H), dtype=np.float32))
    for t in range(joint_enc.size(1)):
        f = joint_enc[:, t, :].unsqueeze(1)
        not_blank, symbols = True, 0
        while not_blank and symbols < MAXSYM:
            g, _, s0, s1 = sess["rnnt_decoder"].run(
                ["outputs", "prednet_lengths", "states", "162"],
                {"targets": np.array([[hyp[-1]]], dtype=np.int32), "target_length": np.array([1], dtype=np.int32),
                 "states.1": state[0], "onnx::Slice_3": state[1]})
            g = sess["joint_pred"].run(["output"], {"input": g.transpose(0, 2, 1)})[0]
            j = sess["joint_pre_net"].run(["output"], {"input": (f + g).numpy()})[0]
            logits = sess[f"joint_post_net_{lang}"].run(["output"], {"input": j})[0]
            k = int(torch.from_numpy(logits).log_softmax(dim=-1).argmax(dim=-1).item())
            if k == BLANK:
                not_blank = False
            else:
                hyp.append(k)
                state = (s0, s1)
            symbols += 1
    return [x for x in hyp if x != SOS]


tensors, runs = {}, []
for i, clip in enumerate(clips):
    audio = read_wav(clip)
    wav = torch.from_numpy(audio)[None]
    with torch.no_grad():
        feats, length = pre(input_signal=wav, length=torch.tensor([wav.shape[-1]]))
    enc, enc_len = sess["encoder"].run(["outputs", "encoded_lengths"],
                                       {"audio_signal": feats.numpy(), "length": length.numpy()})
    run = dict(clip=os.path.basename(clip), frames=int(length[0]), encoder_frames=int(enc_len[0]), langs=[])
    for lang in langs:
        c, r = ctc_ids(enc, lang), rnnt_ids(enc, lang)
        ct, rt = text(c, lang), text(r, lang)
        assert ct == official(wav, lang, "ctc"), f"{lang} ctc text differs from IndicASRModel"
        assert rt == official(wav, lang, "rnnt"), f"{lang} rnnt text differs from IndicASRModel"
        print(f"{clip} {lang}: ctc {ct!r} | rnnt {rt!r}")
        run["langs"].append(dict(lang=lang, ctc_ids=c, ctc_text=ct, rnnt_ids=r, rnnt_text=rt))
    tensors[f"audio.{i}"] = wav[0]
    tensors[f"mel.{i}"] = feats[0].float().contiguous()
    tensors[f"enc.{i}"] = torch.from_numpy(enc[0].T.copy()).float()
    runs.append(run)
save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
with open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(dict(snapshot=snap, onnxruntime=ort.__version__, runs=runs), f, ensure_ascii=False, indent=1)
print("wrote", out_dir)
