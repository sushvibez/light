#!/usr/bin/env python3
"""Real-weight references for LLaVA 1.5 / 1.6 and PaliGemma 1 / 2 against
transformers, for models/vlm_real_test.go (TestVLMRealMatchesTransformers).

    python -I scripts/verify/ref_vlm_real.py <out dir> <repo> <photo> [prompt]

repo: llava-hf/llava-1.5-7b-hf, llava-hf/llava-v1.6-mistral-7b-hf,
google/paligemma2-3b-pt-224 (gated), google/paligemma-3b-pt-224 (gated),
mistral-community/pixtral-12b (a llava checkpoint with the Pixtral tower,
which takes image_sizes; about 49 GB at F32).
The prompt defaults to "Describe the image in one sentence." for LLaVA
(through the processor's chat template) and "caption en" for PaliGemma.

The model runs in F32 (TF32 off) on CUDA when present, else the CPU, with
the processor's own pixel_values and prompt layout. Written to <out>:
image.png (the photo as given to Light), pixel_values.f32, features.f32
(the projected image rows in prompt order), merged.f32 (inputs_embeds
after the scatter), last_logits.f32, step_logits.f32 (N x vocab) and
ref.json (repo, kind, ids, image token, shapes, N greedy tokens, the reply
text and the seconds per phase). Only the weights' safetensors are read.
"""
import json, os, sys, time

import numpy as np
import torch
from PIL import Image

out, repo, photo = sys.argv[1], sys.argv[2], sys.argv[3]
prompt = sys.argv[4] if len(sys.argv) > 4 else None
N = int(os.environ.get("VLM_STEPS", "24"))
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"

from huggingface_hub import snapshot_download
from transformers import AutoProcessor

snap = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
cfg = json.load(open(os.path.join(snap, "config.json")))
mt = cfg.get("model_type")
img = Image.open(photo).convert("RGB")
img.save(os.path.join(out, "image.png"))
proc = AutoProcessor.from_pretrained(snap)
t0 = time.time()
if mt == "paligemma":
    from transformers import PaliGemmaForConditionalGeneration as Model
    kind = "paligemma"
    prompt = prompt or "caption en"
    inp = proc(text="<image>" + prompt, images=img, return_tensors="pt")
    image_token = cfg.get("image_token_index", cfg.get("image_token_id"))
else:
    from transformers import LlavaForConditionalGeneration, LlavaNextForConditionalGeneration
    Model = LlavaNextForConditionalGeneration if mt == "llava_next" else LlavaForConditionalGeneration
    kind = mt
    prompt = prompt or "Describe the image in one sentence."
    conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True)
    inp = proc(images=img, text=text, return_tensors="pt")
    image_token = cfg.get("image_token_index", cfg.get("image_token_id"))
m = Model.from_pretrained(snap, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
t_load = time.time() - t0
ids = inp["input_ids"][0].tolist()
pv = inp["pixel_values"].float()
image_sizes = inp.get("image_sizes")
kw = {}


def unwrap(f):
    f = getattr(f, "pooler_output", f)
    if isinstance(f, (list, tuple)):
        f = torch.cat([x.reshape(-1, x.shape[-1]) for x in f], 0)
    return f.reshape(-1, f.shape[-1])


t0 = time.time()
with torch.no_grad():
    if kind == "paligemma":
        feats = unwrap(m.model.get_image_features(pixel_values=pv.to(dev)))
        kw = dict(token_type_ids=inp["token_type_ids"].to(dev)) if "token_type_ids" in inp else {}
    elif kind == "llava_next":
        feats = unwrap(m.model.get_image_features(pixel_values=pv.to(dev), image_sizes=image_sizes.to(dev),
                                                  vision_feature_layer=cfg.get("vision_feature_layer", -2),
                                                  vision_feature_select_strategy="default"))
        kw = dict(image_sizes=image_sizes.to(dev))
    else:
        if image_sizes is not None:  # Pixtral: any size, the sizes passed along
            kw = dict(image_sizes=image_sizes.to(dev))
        feats = unwrap(m.model.get_image_features(pixel_values=pv.to(dev),
                                                  vision_feature_layer=cfg.get("vision_feature_layer", -2),
                                                  vision_feature_select_strategy=cfg.get("vision_feature_select_strategy", "default"),
                                                  **kw))
    input_ids = torch.tensor([ids], device=dev)
    emb = m.model.get_input_embeddings()(input_ids)  # as make_llava_tiny.py / make_paligemma_tiny.py
    mask = (input_ids == image_token).unsqueeze(-1).expand_as(emb)
    merged = emb.masked_scatter(mask, feats.to(emb.dtype))
    o = m(input_ids=input_ids, pixel_values=pv.to(dev), use_cache=True, **kw)
    last = o.logits[0, -1].float()
    past = o.past_key_values
    t_prefill = time.time() - t0
    greedy, steps = [], []
    nxt = int(last.argmax())
    t0 = time.time()
    for i in range(N):
        greedy.append(nxt)
        o = m(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=past, use_cache=True)
        past = o.past_key_values
        lg = o.logits[0, -1].float()
        steps.append(lg.cpu())
        nxt = int(lg.argmax())
    t_decode = time.time() - t0

pv.numpy().astype("<f4").tofile(os.path.join(out, "pixel_values.f32"))
feats.float().cpu().numpy().astype("<f4").tofile(os.path.join(out, "features.f32"))
merged[0].float().cpu().numpy().astype("<f4").tofile(os.path.join(out, "merged.f32"))
last.cpu().numpy().astype("<f4").tofile(os.path.join(out, "last_logits.f32"))
torch.stack(steps).numpy().astype("<f4").tofile(os.path.join(out, "step_logits.f32"))
reply = proc.tokenizer.decode(greedy, skip_special_tokens=True)
json.dump({"repo": repo, "kind": kind, "prompt": prompt, "ids": ids, "image_token": image_token,
           "pixel_values_shape": list(pv.shape), "features_shape": list(feats.shape), "vocab": int(last.shape[0]),
           "image_sizes": image_sizes.tolist() if image_sizes is not None else None,
           "greedy": greedy, "reply": reply, "device": dev,
           "seconds": {"load": round(t_load, 1), "prefill": round(t_prefill, 2), "decode": round(t_decode, 2)}},
          open(os.path.join(out, "ref.json"), "w"), indent=1)
print(repo, kind, "pixel_values", tuple(pv.shape), "features", tuple(feats.shape), "prompt tokens", len(ids))
print("top5", last.topk(5).indices.tolist(), "greedy", greedy)
print("reply:", repr(reply))
