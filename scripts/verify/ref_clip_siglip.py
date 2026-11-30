#!/usr/bin/env python3
"""Tiny random CLIP and SigLIP references (transformers CLIPModel /
SiglipModel, CPU, F32) for models/clip_vision_test.go: seeded tiny models
saved with save_pretrained, run on a preprocessed image at the model's
size and at a larger one (interpolated positions), and on token ids.

    python scripts/verify/ref_clip_siglip.py models/testdata/clip-tiny
"""
import json, os, sys

import torch
from transformers import CLIPConfig, CLIPModel, SiglipConfig, SiglipModel

out = sys.argv[1]
r = lambda t: [round(v, 7) for v in t.detach().flatten().tolist()]
ref = {}


def randomize(m):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n and n.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif "logit" in n:
                continue
            else:
                p.normal_(0, 0.1)


ids = [[0, 5, 17, 9, 2], [0, 33, 8, 2, 2], [0, 44, 2, 1, 1]]  # CLIP: BOS 0, EOS 2 (legacy), the highest id
sig_ids = [[5, 17, 9, 1, 1, 1, 1, 1], [33, 8, 21, 40, 6, 1, 1, 1]]  # SigLIP: EOS / pad 1, fixed length
for name in ("clip", "siglip"):
    torch.manual_seed(11 if name == "clip" else 12)
    common = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4)
    if name == "clip":
        cfg = CLIPConfig(text_config=dict(vocab_size=50, max_position_embeddings=16, hidden_act="quick_gelu",
                                          bos_token_id=0, eos_token_id=2, pad_token_id=1, **common),
                         vision_config=dict(image_size=32, patch_size=8, hidden_act="quick_gelu", **common),
                         projection_dim=24, logit_scale_init_value=2.6592)
        m = CLIPModel(cfg).eval()
    else:
        cfg = SiglipConfig(text_config=dict(vocab_size=50, max_position_embeddings=64, projection_size=32, **common),
                           vision_config=dict(image_size=32, patch_size=8, **common))
        m = SiglipModel(cfg).eval()
    randomize(m)
    with torch.no_grad():
        if name == "siglip":
            m.logit_scale.fill_(2.3)
            m.logit_bias.fill_(-1.7)
    d = os.path.join(out, name)
    m.save_pretrained(d, safe_serialization=True)
    m = (CLIPModel if name == "clip" else SiglipModel).from_pretrained(d).eval()
    e = {}
    torch.manual_seed(1)
    for tag, (h, w) in (("native", (32, 32)), ("interp", (40, 48))):
        px = torch.randn(2, 3, h, w)
        with torch.no_grad():
            vo = m.vision_model(pixel_values=px, interpolate_pos_encoding=(tag == "interp"), output_hidden_states=True)
            feats = m.get_image_features(pixel_values=px, interpolate_pos_encoding=(tag == "interp")).pooler_output
        e[tag] = {"pixels": r(px), "shape": [2, 3, h, w], "last": r(vo.last_hidden_state), "pooled": r(vo.pooler_output),
                  "penultimate": r(vo.hidden_states[-2]), "image_embeds": r(feats)}
    with torch.no_grad():
        if name == "clip":
            texts = [torch.tensor([row]) for row in ids]
            te = torch.cat([m.get_text_features(input_ids=t).pooler_output for t in texts])
            px = torch.tensor(e["native"]["pixels"]).reshape(2, 3, 32, 32)
            o = m(input_ids=torch.tensor(ids[:2]), pixel_values=px)
            e["ids"] = ids
        else:
            t = torch.tensor(sig_ids)
            mask = (torch.arange(t.shape[1])[None] < torch.tensor([[3], [5]])).long()
            te = m.get_text_features(input_ids=t).pooler_output
            te_mask = m.get_text_features(input_ids=t, attention_mask=mask).pooler_output
            e["text_embeds_masked"] = r(te_mask)
            e["valid"] = [3, 5]
            px = torch.tensor(e["native"]["pixels"]).reshape(2, 3, 32, 32)
            o = m(input_ids=t, pixel_values=px)
            e["ids"] = sig_ids
    e["text_embeds"] = r(te)
    e["logits_per_image"] = r(o.logits_per_image)
    ref[name] = e
    print(name, o.logits_per_image)
json.dump(ref, open(os.path.join(out, "ref.json"), "w"))

# The zero-shot-image-classification pipeline end to end on the tiny models
# with a letter-level BPE vocabulary and a 32 x 32 processor (SigLIP's
# SentencePiece tokenizer is checked on the released model, on Colab).
from PIL import Image
from transformers import CLIPImageProcessor, CLIPTokenizer, pipeline

img = Image.open(os.path.join(os.path.dirname(out.rstrip("/\\")), "vision-pre", "a.png")).convert("RGB")
labels = ["cat", "dog", "a cat", "cot"]
letters = "acdgot"
vocab = {"<|startoftext|>": 0}
for ch in letters:
    vocab[ch] = len(vocab)
    vocab[ch + "</w>"] = len(vocab)
for t in ("ca", "do", "og</w>"):
    vocab[t] = len(vocab)
vocab["<|endoftext|>"] = 49  # the highest id (legacy eos_token_id 2 pools the argmax)
ctok = CLIPTokenizer(vocab=vocab, merges=[("c", "a"), ("d", "o"), ("o", "g</w>")])
cdir = os.path.join(out, "clip")
ctok.save_pretrained(cdir)
CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}).save_pretrained(cdir)

pipe_ref = {}
for name, d, tok, proc in (("clip", cdir, ctok, CLIPImageProcessor.from_pretrained(cdir)),):
    model = (CLIPModel if name == "clip" else SiglipModel).from_pretrained(d).eval()
    p = pipeline("zero-shot-image-classification", model=model, tokenizer=tok, image_processor=proc, device="cpu")
    res = p(img, candidate_labels=labels, hypothesis_template="{}")
    kw = dict(padding="max_length", max_length=64, truncation=True) if name == "siglip" else dict(padding=True)
    enc = tok(labels, **kw)
    pipe_ref[name] = {"labels": labels, "scores": {r["label"]: r["score"] for r in res},
                      "input_ids": enc["input_ids"], "attention_mask": enc.get("attention_mask")}
    print(name, pipe_ref[name]["scores"], enc["input_ids"][0][:8])
json.dump(pipe_ref, open(os.path.join(out, "pipeline.json"), "w"))
