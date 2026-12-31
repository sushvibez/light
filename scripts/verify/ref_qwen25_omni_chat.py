#!/usr/bin/env python3
"""Greedy replies of transformers' Qwen2.5-Omni thinker for `light run`
-image / -audio checks (engine: TestQwen25OmniChatMatchesTransformers).

    python -I scripts/verify/ref_qwen25_omni_chat.py <out_dir> <repo> <image.png> <clip.wav>

The weights stay in the checkpoint's BF16 but every module computes in
F32: before a module runs its parameters are widened to F32 (exactly),
afterwards they go back to a zero-memory F32 view. That is the F32 model
in about half the memory, the same arithmetic as Light's -dtype w16.

Cases, each one user turn under the processor's chat template (its
default system prompt), greedy, TOKENS new tokens (default 32):
  image  the picture and "Describe this image in one sentence."
  audio  the clip (a 16 kHz 16-bit WAV, read as int16 / 32768) and
         "Transcribe this audio."

Writes <out_dir>/ref.json: repo, versions, per case the prompt, its ids
(after the processor's expansion), the greedy ids and text, the top-2
margin of every step's logits, timings.
"""
import json
import os
import sys
import time
import wave

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration

out, repo, image_path, wav_path = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
N = int(os.environ.get("TOKENS", "32"))
torch.set_num_threads(int(os.environ.get("THREADS", str(os.cpu_count()))))

t0 = time.time()
local = snapshot_download(repo, ignore_patterns=["*.bin"])
processor = AutoProcessor.from_pretrained(local)
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(local, dtype=torch.bfloat16, attn_implementation="eager",
                                                            enable_audio_output=False)
if hasattr(model, "disable_talker"):
    model.disable_talker()
thinker = model.thinker.eval()
load_s = time.time() - t0

# BF16 storage, F32 compute.
store = {}


def stub(t):
    return torch.zeros(1, dtype=torch.float32).expand(t.shape)


def pre(mod, _args):
    for _, p in mod.named_parameters(recurse=False):
        p.data = store[id(p)].float()


def post(mod, _args, _out):
    for _, p in mod.named_parameters(recurse=False):
        p.data = stub(store[id(p)])


for mod in thinker.modules():
    ps = list(mod.named_parameters(recurse=False))
    if not ps:
        continue
    for _, p in ps:
        if id(p) not in store:
            store[id(p)] = p.data
            p.data = stub(p.data)
    mod.register_forward_pre_hook(pre)
    mod.register_forward_hook(post)
for b in thinker.buffers():
    if b.is_floating_point() and b.dtype != torch.float32:
        b.data = b.data.float()


def read_wav(path):
    with wave.open(path) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1 and w.getframerate() == 16000, "want 16 kHz mono 16-bit"
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


img = Image.open(image_path).convert("RGB")
clip = read_wav(wav_path)
CASES = {
    "image": dict(content=[{"type": "image", "image": "img"}, {"type": "text", "text": "Describe this image in one sentence."}],
                  images=[img]),
    "audio": dict(content=[{"type": "audio", "audio": "clip"}, {"type": "text", "text": "Transcribe this audio."}],
                  audio=[clip]),
}
only = os.environ.get("CASES")
cases = []
for name, c in CASES.items():
    if only and name not in only.split(","):
        continue
    conv = [{"role": "user", "content": c["content"]}]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    kw = dict(text=[text], return_tensors="pt", padding=True)
    if "audio" in c:
        kw["audio"] = c["audio"]
    if "images" in c:
        kw["images"] = c["images"]
    inputs = processor(**kw)
    for k in ("input_features", "pixel_values"):
        if k in inputs:
            inputs[k] = inputs[k].float()
    t1 = time.time()
    with torch.no_grad():
        gen = thinker.generate(**inputs, max_new_tokens=N, do_sample=False, num_beams=1, top_p=None, top_k=None,
                               temperature=None, output_scores=True, return_dict_in_generate=True)
    gen_s = time.time() - t1
    new = gen.sequences[0, inputs["input_ids"].shape[1]:].tolist()
    margins = []
    for s in gen.scores:
        top = s[0].float().topk(2).values
        margins.append(float(top[0] - top[1]))
    case = dict(name=name, prompt=text, ids=inputs["input_ids"][0].tolist(), gen=new,
                gen_text=processor.batch_decode([new], skip_special_tokens=True)[0], margins=margins, generate_s=gen_s)
    cases.append(case)
    print(f"{name}: {len(case['ids'])} prompt ids, {len(new)} tokens in {gen_s:.1f} s, min margin {min(margins):.3g}: "
          f"{case['gen_text']!r}", flush=True)
    json.dump(dict(repo=repo, cases=cases, load_s=load_s, torch=torch.__version__,
                   transformers=__import__("transformers").__version__, compute="bf16 weights, f32 compute"),
              open(os.path.join(out, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
