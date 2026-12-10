#!/usr/bin/env python3
"""Real-weight indic-speak reference for models/indicspeak_real_test.go:
the repo's own inference.py (build_prompt, ids_to_codes) and vocos/load.py
on bodhan-ai/indic-speak (Llama 3B, 6.6 GB of BF16 safetensors plus the
467 MB vocos/best.pt; gated, Indic Open Model License: HF_TOKEN) with
greedy decoding (the card samples at temperature 0.6, top_p 0.9, top_k
50), its stop tokens, then SNAC 24 kHz's quantizer (hubertsiuzdak/
snac_24khz; pip install snac, or SNAC_CODE=<a checkout>) and the Vocos
decoder, F32 on the CPU.

    python -I scripts/verify/ref_indicspeak_real.py <out_dir> [repo]

Environment:
  TEXTS     "|"-separated sentences (default: Hindi, Tamil and English)
  SPEAKER   Kavya (default) or another voices.md speaker
  STYLE     an optional style (default none)
  MAX_NEW   reply budget (default 700 tokens, about 8.5 s)
  DEVICE    cuda (default) or cpu
  DTYPE     bf16 (default, the released dtype; inference.py's) or f32

Writes <out_dir>/ref.safetensors, per sentence i: prompt.<i>, logits.<i>
(the prompt's last logits, F32), reply.<i> (without the stop token),
margin.<i> (top-2 margin per step), z_q.<i> and audio.<i>; ref_<i>.wav
and ref.json.
"""
import importlib.util
import json
import os
import sys
import time
import types
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import ref_snac  # noqa: E402

TEXTS = ["प्रकाश की चाल लगभग तीन लाख किलोमीटर प्रति सेकंड होती है।",
         "வணக்கம், இன்று நாம் அறிவியல் படிக்கப் போகிறோம்.",
         "Today we will learn how plants make their own food."]

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "bodhan-ai/indic-speak"
texts = [s for s in os.environ.get("TEXTS", "").split("|") if s.strip()] or TEXTS
speaker = os.environ.get("SPEAKER", "Kavya")
style = os.environ.get("STYLE", "")
max_new = int(os.environ.get("MAX_NEW", "700"))
dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
dt = {"bf16": torch.bfloat16, "f32": torch.float32}[os.environ.get("DTYPE", "bf16")]
torch.backends.cuda.matmul.allow_tf32 = False
os.makedirs(out_dir, exist_ok=True)

t0 = time.time()
folder = snapshot_download(repo)
spec = importlib.util.spec_from_file_location("indic_speak_inference", os.path.join(folder, "inference.py"))
inf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inf)
pkg = types.ModuleType("indic_speak_vocos")
pkg.__path__ = [os.path.join(folder, "vocos")]
sys.modules["indic_speak_vocos"] = pkg
for name in ("model", "load"):
    spec = importlib.util.spec_from_file_location("indic_speak_vocos." + name, os.path.join(folder, "vocos", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["indic_speak_vocos." + name] = m
    spec.loader.exec_module(m)
vocos = sys.modules["indic_speak_vocos.load"].load_vocos(os.path.join(folder, "vocos", "best.pt"), device="cpu").float()
tok = AutoTokenizer.from_pretrained(folder)
model = AutoModelForCausalLM.from_pretrained(folder, dtype=dt).to(dev).eval()
load_s = time.time() - t0

root = os.environ.get("SNAC_CODE")
if not root:
    import snac as snac_pkg
    root = os.path.dirname(os.path.dirname(os.path.abspath(snac_pkg.__file__)))
mods = ref_snac.load_snac(root)
codec = mods["snac"].SNAC.from_pretrained("hubertsiuzdak/snac_24khz").float().eval()
base = tok.convert_tokens_to_ids("<|snac_0|>")
eos = [tok.convert_tokens_to_ids("<|end_of_speech|>"), tok.eos_token_id]


def save_wav(path, audio):
    pcm = (np.clip(audio.numpy(), -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
        w.writeframes(pcm.tobytes())


tensors, runs = {}, []
for i, text in enumerate(texts):
    prompt = inf.build_prompt(tok, text, speaker, style)
    x = torch.tensor([prompt], device=dev)
    with torch.no_grad():
        logits = model(x).logits[0, -1].float().cpu()
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        g = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                           eos_token_id=eos, pad_token_id=tok.eos_token_id, output_scores=True,
                           return_dict_in_generate=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        gen_s = time.time() - t1
    reply = g.sequences[0, len(prompt):].tolist()
    if reply and reply[-1] in eos:
        reply = reply[:-1]
    margins = [float(s[0].float().topk(2).values.diff().neg()) for s in g.scores]
    tensors[f"prompt.{i}"] = torch.tensor(prompt, dtype=torch.int64)
    tensors[f"logits.{i}"] = logits.contiguous()
    tensors[f"reply.{i}"] = torch.tensor(reply, dtype=torch.int64)
    tensors[f"margin.{i}"] = torch.tensor(margins, dtype=torch.float32)
    secs = 0.0
    try:
        codes = inf.ids_to_codes(reply, base, "cpu")
    except Exception as e:  # no whole frame
        print(f"{i}: no audio ({e})")
        codes = None
    if codes is not None:
        with torch.no_grad():
            z_q = codec.quantizer.from_codes(codes)
            audio = vocos(z_q.float())[0, 0].clamp(-1, 1).float()
        tensors[f"z_q.{i}"] = z_q[0].contiguous()
        tensors[f"audio.{i}"] = audio.contiguous()
        save_wav(os.path.join(out_dir, f"ref_{i}.wav"), audio)
        secs = audio.numel() / 24000
    runs.append(dict(text=text, tokens=len(reply), generate_s=gen_s, tokens_per_s=len(g.scores) / gen_s if gen_s else None,
                     seconds=secs, min_margin=min(margins)))
    print(f"{i}: {len(reply)} tokens in {gen_s:.1f} s ({runs[-1]['tokens_per_s']:.1f} tok/s), {secs:.2f} s of audio, "
          f"smallest margin {min(margins):.3f}", flush=True)

meta = dict(model="indicspeak", repo=repo, speaker=speaker, style=style, texts=texts, max_new_tokens=max_new, device=dev,
            dtype=str(dt).replace("torch.", ""), runs=runs, load_s=load_s, torch=torch.__version__,
            transformers=__import__("transformers").__version__)
if torch.cuda.is_available():
    meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out_dir)
