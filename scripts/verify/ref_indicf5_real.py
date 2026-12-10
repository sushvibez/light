#!/usr/bin/env python3
"""Real-weight IndicF5 reference for models/indicf5_real_test.go: the
official F5-TTS code (CFM, DiT, infer_batch_process; the Hub repo's own
f5_tts/ folder or github.com/AI4Bharat/IndicF5) on ai4bharat/IndicF5
(1.4 GB model.safetensors with its Vocos; gated, MIT: HF_TOKEN), F32,
32 Euler steps, CFG 2, sway -1, with the y0 noise recorded.

    python -I scripts/verify/ref_indicf5_real.py <out_dir> [repo]

The modules are loaded as in scripts/verify/ref_indicf5.py (no
torchaudio, librosa or pydub; x_transformers, torchdiffeq, jieba,
pypinyin and vocos must be importable, or SITE=<folder> holding them).
The reference clip is the model card's prompts/PAN_F_HAPPY_00001.wav
(48 kHz) brought to 24 kHz here by a windowed-sinc halving (saved as
ref_audio, so Light replays the same samples; Light's own resampler is
not under test).

Environment:
  F5_CODE    a checkout holding f5_tts/ (default: the Hub repo's folder)
  VOCOS_CODE a checkout holding vocos/ (default: the installed package)
  SITE       a folder with the pure-Python dependencies
  TEXT       the text to speak (default a Hindi sentence)
  DEVICE     cpu (default) or cuda

Writes <out_dir>/ref.safetensors (ref_audio at 24 kHz, text_ids, noise,
states (every 4th ODE state and the last), out, mel, wave), ref.wav and
ref.json.
"""
import json
import math
import os
import sys
import time
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import ref_indicf5 as tiny  # noqa: E402

PROMPT = "prompts/PAN_F_HAPPY_00001.wav"
PROMPT_TEXT = ("ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, "
               "ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।")
TEXT = "प्रकाश की चाल लगभग तीन लाख किलोमीटर प्रति सेकंड होती है।"
SR, NFFT, HOP, MELS, NFE, CFG, SWAY = 24000, 1024, 256, 100, 32, 2.0, -1.0

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "ai4bharat/IndicF5"
text = os.environ.get("TEXT", TEXT)
dev = os.environ.get("DEVICE", "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
os.makedirs(out_dir, exist_ok=True)

t0 = time.time()
folder = snapshot_download(repo, allow_patterns=["*.json", "*.py", "f5_tts/**", "checkpoints/vocab.txt",
                                                 "model.safetensors", PROMPT])
if os.environ.get("SITE"):
    sys.path.insert(0, os.environ["SITE"])
vocos_root = os.environ.get("VOCOS_CODE")
if not vocos_root:
    import importlib.util as iu
    vocos_root = os.path.dirname(os.path.dirname(iu.find_spec("vocos").origin))
f5, vm = tiny.setup(os.environ.get("F5_CODE", folder), vocos_root, os.environ.get("SITE"))
infer = f5["infer"]
vmap, vsize = f5["utils"].get_tokenizer(os.path.join(folder, "checkpoints", "vocab.txt"), "custom")
cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
dit = f5["dit"].DiT(**cfg, text_num_embeds=vsize, mel_dim=MELS)
model = f5["cfm"].CFM(transformer=dit, mel_spec_kwargs=dict(n_fft=NFFT, hop_length=HOP, win_length=NFFT,
                                                            n_mel_channels=MELS, target_sample_rate=SR,
                                                            mel_spec_type="vocos"),
                      odeint_kwargs=dict(method="euler"), vocab_char_map=vmap).eval()
sd = load_file(os.path.join(folder, "model.safetensors"))
p = "ema_model._orig_mod."
missing, unexpected = model.load_state_dict({k[len(p):]: v.float() for k, v in sd.items() if k.startswith(p)}, strict=False)
missing = [k for k in missing if not k.startswith("mel_spec.")]
assert not missing, missing
bb = vm["models"].VocosBackbone(input_channels=MELS, dim=512, intermediate_dim=1536, num_layers=8)
head = vm["heads"].ISTFTHead(dim=512, n_fft=NFFT, hop_length=HOP, padding="center")
for mod, q in ((bb, "vocoder._orig_mod.backbone."), (head, "vocoder._orig_mod.head.")):
    mod.load_state_dict({k[len(q):]: v.float() for k, v in sd.items() if k.startswith(q)})
    mod.eval()
model, bb, head = model.to(dev), bb.to(dev), head.to(dev)
load_s = time.time() - t0


class Vocoder:
    def decode(self, mel):
        return head(bb(mel))


def read_wav(path):
    with wave.open(path) as w:
        n, ch, rate, width = w.getnframes(), w.getnchannels(), w.getframerate(), w.getsampwidth()
        assert width == 2, width
        x = np.frombuffer(w.readframes(n), "<i2").astype(np.float32) / 32768
    return x.reshape(-1, ch).mean(1), rate


def halve(x):
    """48 -> 24 kHz: a 128-tap Hann-windowed sinc low-pass at 0.45 of the new rate, every 2nd sample."""
    k = np.arange(-64, 64) + 0.5
    h = 0.9 * np.sinc(0.9 * k / 2) / 2 * np.hanning(128)
    h /= h.sum()
    return np.convolve(x, h, mode="same")[::2].astype(np.float32)


x, rate = read_wav(os.path.join(folder, PROMPT))
if rate == 2 * SR:
    x, rate = halve(x), rate // 2
assert rate == SR, rate
audio = torch.from_numpy(x)[None]
ref_text = PROMPT_TEXT
if not ref_text.endswith(". ") and not ref_text.endswith("。"):
    ref_text += " " if ref_text.endswith(".") else ". "  # preprocess_ref_audio_text
infer.target_sample_rate, infer.hop_length = SR, HOP

rec = {}
orig_randn = torch.randn


def randn(*a, **k):
    y = orig_randn(*a, **k)
    rec.setdefault("noise", y.clone())
    return y


orig_sample = model.sample


def sample(*a, **k):
    out, traj = orig_sample(*a, **k)
    rec["out"], rec["traj"], rec["duration"], rec["text"] = out.clone(), traj.clone(), k["duration"], k["text"]
    return out, traj


model.sample = sample
torch.manual_seed(7)
torch.randn = randn
t1 = time.time()
try:
    with torch.no_grad():
        wav, sr, spec = infer.infer_batch_process((audio, SR), ref_text, [text], model, Vocoder(), mel_spec_type="vocos",
                                                  progress=None, target_rms=0.1, cross_fade_duration=0.15, nfe_step=NFE,
                                                  cfg_strength=CFG, sway_sampling_coef=SWAY, speed=1, fix_duration=None,
                                                  device=dev)
finally:
    torch.randn = orig_randn
gen_s = time.time() - t1
text_ids = f5["utils"].list_str_to_idx(rec["text"], vmap)[0]
steps = list(range(0, NFE + 1, 4))
if steps[-1] != NFE:
    steps.append(NFE)
ref = {"ref_audio": audio[0].contiguous(), "text_ids": text_ids.to(torch.int64),
       # y0 is drawn per item as (frames, mels): no batch dimension to drop
       "noise": (rec["noise"][0] if rec["noise"].dim() == 3 else rec["noise"]).float().cpu().contiguous(),
       "states": rec["traj"][steps, 0].float().cpu().contiguous(),
       "out": rec["out"][0].float().cpu().contiguous(), "mel": torch.from_numpy(spec).contiguous(),
       "wave": torch.from_numpy(wav).float().contiguous()}
save_file(ref, os.path.join(out_dir, "ref.safetensors"))
pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2")
with wave.open(os.path.join(out_dir, "ref.wav"), "wb") as w:
    w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
    w.writeframes(pcm.tobytes())
meta = dict(model="indicf5", repo=repo, ref_text=ref_text, gen_text=text, nfe=NFE, cfg=CFG, sway=SWAY, target_rms=0.1,
            duration=int(rec["duration"]), state_steps=steps, frames=int(rec["traj"].shape[2]), device=dev,
            load_s=load_s, generate_s=gen_s, seconds=len(wav) / SR, torch=torch.__version__)
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"duration {rec['duration']} frames, {len(wav) / SR:.2f} s of audio in {gen_s:.1f} s; wrote {out_dir}")
