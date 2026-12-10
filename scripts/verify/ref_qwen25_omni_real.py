#!/usr/bin/env python3
"""Real-weight Qwen2.5-Omni reference for models/qwen25_omni_real_test.go:
transformers' Qwen2_5OmniForConditionalGeneration (thinker only, F32, eager
attention, TF32 off) on Qwen/Qwen2.5-Omni-3B (or -7B).

    python -I scripts/verify/ref_qwen25_omni_real.py <out_dir> [repo]

Cases (the processor's chat template with the default system prompt):
  audio  a LibriSpeech clip (Qwen2-Audio's sample 1272-128104-0000.flac,
         16 kHz) and "Transcribe this audio."
  image  COCO val2017 000000039769.jpg and "Describe this image in one
         sentence."
A synthetic chirp / gradient stands in when a download fails.

Environment: DEVICE cuda (default when present) or cpu; TOKENS greedy
tokens per case (default 32).

Writes <out_dir>/ref.safetensors: wav (the 16 kHz samples), <case>.mel0
(128, frames), <case>.image (patches), <case>.audio_feat /
<case>.image_feat (the encoders' outputs, when a hook caught them),
<case>.logits (the prompt's last-position logits); image.png (the RGB
picture); ref.json (repo, dtype, per case the ids, mel frames, image grid,
greedy ids and text, top-2 margin, timings, versions).
"""
import io
import json
import os
import sys
import time
import urllib.request

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration

out = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-Omni-3B"
os.makedirs(out, exist_ok=True)
dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
N = int(os.environ.get("TOKENS", "32"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

AUDIO_URL = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/1272-128104-0000.flac"
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
          "auditory and visual inputs, as well as generating text and speech.")


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "light-verify"})
    return urllib.request.urlopen(req, timeout=60).read()


def load_audio():
    try:
        import librosa
        wav, _ = librosa.load(io.BytesIO(fetch(AUDIO_URL)), sr=16000, mono=True)
        return wav.astype(np.float32), AUDIO_URL
    except Exception as e:  # noqa: BLE001
        print("audio download failed, a chirp instead:", e)
        t = np.arange(16000 * 4) / 16000
        return (0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t)).astype(np.float32), "chirp"


def load_image():
    try:
        return Image.open(io.BytesIO(fetch(IMAGE_URL))).convert("RGB"), IMAGE_URL
    except Exception as e:  # noqa: BLE001
        print("image download failed, a gradient instead:", e)
        a = np.zeros((320, 480, 3), np.uint8)
        a[..., 0] = np.linspace(0, 255, 480)[None]
        a[..., 1] = np.linspace(0, 255, 320)[:, None]
        return Image.fromarray(a), "gradient"


t0 = time.time()
local = snapshot_download(repo, ignore_patterns=["*.bin"])  # spk_dict.pt: the processor loads it
processor = AutoProcessor.from_pretrained(local)
try:
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(local, dtype=torch.float32, attn_implementation="eager",
                                                                enable_audio_output=False)
except TypeError:
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(local, dtype=torch.float32, attn_implementation="eager")
if hasattr(model, "disable_talker"):
    model.disable_talker()
thinker = model.thinker.to(dev).eval()
load_s = time.time() - t0
D = thinker.config.text_config.hidden_size if hasattr(thinker.config, "text_config") else thinker.config.hidden_size

caught = {}


def hook(key):
    def f(_mod, _inp, o):
        cands = [o] if torch.is_tensor(o) else []
        for name in ("pooler_output", "last_hidden_state"):
            v = getattr(o, name, None)
            if torch.is_tensor(v):
                cands.append(v)
        if isinstance(o, (tuple, list)):
            cands += [v for v in o if torch.is_tensor(v)]
        for v in cands:
            v = v.reshape(-1, v.shape[-1]) if v.dim() > 2 and v.shape[0] == 1 else v
            if v.dim() == 2 and v.shape[-1] == D:
                caught[key] = v.detach().float().cpu().contiguous()
                return
    return f


audio_tower = getattr(thinker, "audio_tower", None) or thinker.model.audio_tower
visual = getattr(thinker, "visual", None) or thinker.model.visual
audio_tower.register_forward_hook(hook("audio_feat"))
visual.register_forward_hook(hook("image_feat"))

wav, wav_src = load_audio()
img, img_src = load_image()
img.save(os.path.join(out, "image.png"))
CASES = {
    "audio": dict(content=[{"type": "audio", "audio": "clip"}, {"type": "text", "text": "Transcribe this audio."}],
                  audio=[wav]),
    "image": dict(content=[{"type": "image", "image": "img"}, {"type": "text", "text": "Describe this image in one sentence."}],
                  images=[img]),
}

tensors = {"wav": torch.from_numpy(wav)}
meta_cases = []
for name, c in CASES.items():
    conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": c["content"]}]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    kw = dict(text=[text], return_tensors="pt", padding=True)
    if "audio" in c:
        kw["audio"] = c["audio"]
    if "images" in c:
        kw["images"] = c["images"]
    inputs = processor(**kw)
    case = dict(name=name, prompt=text, ids=inputs["input_ids"][0].tolist())
    if "input_features" in inputs:
        fr = int(inputs["feature_attention_mask"][0].sum())
        tensors[f"{name}.mel0"] = inputs["input_features"][0, :, :fr].float().contiguous()
        case["mel_frames"] = [fr]
    if "pixel_values" in inputs:
        tensors[f"{name}.image"] = inputs["pixel_values"].float().contiguous()
        case["image_grid"] = inputs["image_grid_thw"][0].tolist()
    inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].float()
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].float()
    caught.clear()
    with torch.no_grad():
        logits = thinker(**inputs).logits[0, -1].float().cpu()
        for k, v in caught.items():
            tensors[f"{name}.{k}"] = v
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        gen = thinker.generate(**inputs, max_new_tokens=N, do_sample=False, num_beams=1, top_p=None, top_k=None,
                               temperature=None)
        if dev == "cuda":
            torch.cuda.synchronize()
        gen_s = time.time() - t1
    seq = gen.sequences if hasattr(gen, "sequences") else gen
    new = seq[0, inputs["input_ids"].shape[1]:].tolist()
    tensors[f"{name}.logits"] = logits.contiguous()
    top = logits.topk(2).values
    case.update(gen=new, gen_text=processor.batch_decode([new], skip_special_tokens=True)[0],
                first_margin=float(top[0] - top[1]), generate_s=gen_s, tokens_per_s=len(new) / gen_s,
                features=sorted(caught))
    meta_cases.append(case)
    print(f"{name}: {len(case['ids'])} prompt ids, {len(new)} tokens in {gen_s:.1f} s: {case['gen_text']!r}; "
          f"features {sorted(caught)}", flush=True)

meta = dict(model="qwen2_5_omni", repo=repo, local=local, device=dev, dtype="float32", audio=wav_src, image=img_src,
            cases=meta_cases, load_s=load_s, torch=torch.__version__,
            transformers=__import__("transformers").__version__)
if torch.cuda.is_available():
    meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
save_file(tensors, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
