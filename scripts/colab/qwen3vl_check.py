#!/usr/bin/env python3
"""Qwen3-VL-2B-Instruct real-weight reference (transformers, F32 eager, on the
GPU when there is one with TF32 off, else the CPU)
for models/qwen3_vl_real_test.go and engine/qwen3_vl_real_test.go.

    python scripts/colab/qwen3vl_check.py <out_dir> <image.png>

Image chat: the image and a question rendered through the repo's processor
and chat template (image first, as Light's template places it). Writes
<out_dir>/image.png (a copy), pixel_values.f32 (the processor's patches),
merged.f32 / deepstack.f32 (the vision tower's merged tokens and its
deepstack features, (n_deep, N, D)), last_logits.f32 (the prefill's last
row), step_logits.f32 (the logits after each of 16 greedy tokens) and
ref.json (ids, grid, patch SHA-256, MRoPE positions and delta, top-5, the
greedy tokens and text). Text only: text_ids / text_top5 / text_greedy in
ref.json and text_last_logits.f32. Then, with Light on the same machine:

    LIGHT_QWEN3VL_REF=<out_dir> go test ./models -run TestQwen3VLReal -v -timeout 2h
    LIGHT_QWEN3VL_REF=<out_dir> go test ./engine -run TestQwen3VLRealEngine -v -timeout 2h

(LIGHT_QWEN3VL_DEVICE=cuda runs Light on the GPU; LIGHT_QWEN3VL_DTYPE=w16
keeps the decoder's weights in BF16 under F32 compute, for a 12 GB VM.)
"""
import hashlib, json, os, shutil, sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

REPO = os.environ.get("QWEN3VL_REPO", "Qwen/Qwen3-VL-2B-Instruct")
QUESTION = ("Look at this picture carefully and describe the animal you see, "
            "what it is doing, and the main colors of the scene.")
TEXT = "Explain in two short sentences why the sky looks blue during the day but red at sunset."
N = 16

out, src = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
shutil.copy(src, os.path.join(out, "image.png"))
img = Image.open(os.path.join(out, "image.png")).convert("RGB")
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
proc = AutoProcessor.from_pretrained(REPO, use_fast=False)  # PIL resizing, as Light and the original processor
model = Qwen3VLForConditionalGeneration.from_pretrained(REPO, dtype=torch.float32, attn_implementation="eager",
                                                        device_map=dev).eval()


def f32(name, t):
    t.detach().float().cpu().numpy().astype("<f4").tofile(os.path.join(out, name))


def greedy(inputs):
    """Prefill last row, N greedy tokens, and the logits after each token."""
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    o = model.generate(**inputs, max_new_tokens=N, do_sample=False, temperature=None, top_p=None, top_k=None,
                       output_logits=True, return_dict_in_generate=True)
    gen = o.sequences[0, inputs["input_ids"].shape[1]:].tolist()
    logits = torch.stack([l[0] for l in o.logits])  # (steps, V): row 0 = prefill
    return gen, logits


# Image chat.
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
inputs = proc(text=[text], images=[img], return_tensors="pt")
ids = inputs["input_ids"]
pv, grid = inputs["pixel_values"].float(), inputs["image_grid_thw"]
vo = model.model.visual(pv.to(dev), grid_thw=grid.to(dev), return_dict=True)
merged = vo.pooler_output
deep = torch.stack(list(vo.deepstack_features))
mm = inputs.get("mm_token_type_ids")
if mm is None:
    mm = (ids == model.config.image_token_id).int()
try:
    pos, delta = model.model.get_rope_index(ids, mm, image_grid_thw=grid)
except TypeError:  # transformers 4.57: (input_ids, image_grid_thw, video_grid_thw, attention_mask)
    pos, delta = model.model.get_rope_index(ids, grid, None, inputs.get("attention_mask"))
gen, logits = greedy(inputs)
last = logits[0]
top = last.topk(5)
f32("pixel_values.f32", pv)
f32("merged.f32", merged)
f32("deepstack.f32", deep)
f32("last_logits.f32", last)
f32("step_logits.f32", logits[1:])
gen_text = proc.tokenizer.decode(gen, skip_special_tokens=True)
print("image: tokens", ids.shape[1], "grid", grid.tolist(), "merged", tuple(merged.shape), "deepstack", tuple(deep.shape))
print("image: top5", top.indices.tolist(), [round(v, 4) for v in top.values.tolist()])
print("image: greedy", gen, repr(gen_text))

# Text only.
tmsgs = [{"role": "user", "content": [{"type": "text", "text": TEXT}]}]
ttext = proc.apply_chat_template(tmsgs, add_generation_prompt=True, tokenize=False)
tin = proc(text=[ttext], return_tensors="pt")
tgen, tlogits = greedy(tin)
ttop = tlogits[0].topk(5)
f32("text_last_logits.f32", tlogits[0])
f32("text_step_logits.f32", tlogits[1:])
tgen_text = proc.tokenizer.decode(tgen, skip_special_tokens=True)
print("text: tokens", tin["input_ids"].shape[1], "top5", ttop.indices.tolist(), "greedy", tgen, repr(tgen_text))

import transformers
json.dump({"repo": REPO, "transformers": transformers.__version__, "device": dev, "question": QUESTION, "text_prompt": TEXT,
           "ids": ids[0].tolist(), "grid_thw": grid.tolist(), "pixel_values_shape": list(pv.shape),
           "pixel_values_sha256": hashlib.sha256(pv.numpy().astype("<f4").tobytes()).hexdigest(),
           "merged_shape": list(merged.shape), "deepstack_shape": list(deep.shape),
           "position_ids": pos[:, 0].tolist(), "delta": int(delta.reshape(-1)[0]),
           "top5_ids": top.indices.tolist(), "top5_logits": top.values.tolist(),
           "greedy": gen, "greedy_text": gen_text,
           "text_ids": tin["input_ids"][0].tolist(), "text_top5_ids": ttop.indices.tolist(),
           "text_top5_logits": ttop.values.tolist(), "text_greedy": tgen, "text_greedy_text": tgen_text},
          open(os.path.join(out, "ref.json"), "w"))
print("wrote", out)
