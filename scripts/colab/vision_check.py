#!/usr/bin/env python3
"""Vision real-weight references (transformers F32, CPU) for
models/vision_real_test.go: CLIP (openai/clip-vit-base-patch32), SigLIP
(google/siglip-base-patch16-224), Depth-Anything-V2-Small-hf and SAM
(facebook/sam-vit-base) on the COCO val2017 image 39769 (two cats),
decoded once by PIL and kept as a PNG so both sides read the same pixels.

    python scripts/colab/vision_check.py <out_dir>
    LIGHT_VISION_REF=<out_dir> go test ./models -run TestVisionRealMatchesTransformers -v -timeout 1h

<out_dir>/vision.ref.safetensors holds the tensors, vision.ref.json the
model folders, prompts, token ids, scores and timings.
"""
import io, json, os, sys, time, urllib.request

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file
from transformers import (AutoImageProcessor, AutoModelForDepthEstimation, AutoProcessor, AutoTokenizer, CLIPModel,
                          SamModel, SamProcessor, SiglipModel, pipeline)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.set_grad_enabled(False)
png = os.path.join(out, "cats.png")
if not os.path.exists(png):
    raw = urllib.request.urlopen("http://images.cocodataset.org/val2017/000000039769.jpg").read()
    Image.open(io.BytesIO(raw)).convert("RGB").save(png)
img = Image.open(png).convert("RGB")
T, meta = {}, {"image": "cats.png", "size": [img.width, img.height], "torch": torch.__version__}
import transformers
meta["transformers"] = transformers.__version__
allow = ["*.json", "*.txt", "*.model", "*.safetensors"]


def fetch(repo, cls):
    """The snapshot folder, or (no safetensors on main, as openai/clip-vit-base-patch32)
    a safetensors copy of its pytorch_model.bin with the configs and tokenizer files."""
    d = snapshot_download(repo, allow_patterns=allow)
    if any(f.endswith(".safetensors") for f in os.listdir(d)):
        return d
    src = snapshot_download(repo, allow_patterns=allow + ["pytorch_model.bin"])
    dst = os.path.join(out, repo.replace("/", "--"))
    if not os.path.exists(os.path.join(dst, "model.safetensors")):
        import shutil
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.bin"))
        cls.from_pretrained(src, torch_dtype=torch.float32).save_pretrained(dst, safe_serialization=True)
    return dst


def timed(f):
    t0 = time.perf_counter()
    r = f()
    return r, time.perf_counter() - t0


labels = ["two cats", "a dog", "a remote control", "a car"]
template = "This is a photo of {}."
texts = [template.format(l) for l in labels]
for name, repo, cls in (("clip", "openai/clip-vit-base-patch32", CLIPModel),
                        ("siglip", "google/siglip-base-patch16-224", SiglipModel)):
    d = fetch(repo, cls)
    model = cls.from_pretrained(d, torch_dtype=torch.float32).eval()
    proc = AutoProcessor.from_pretrained(d)
    kw = dict(padding="max_length", max_length=64, truncation=True) if name == "siglip" else dict(padding=True)
    inp = proc(text=texts, images=img, return_tensors="pt", **kw)
    o, dt = timed(lambda: model(**inp))
    ie = model.get_image_features(pixel_values=inp["pixel_values"]).pooler_output
    te = model.get_text_features(**{k: v for k, v in inp.items() if k != "pixel_values"}).pooler_output
    pipe = pipeline("zero-shot-image-classification", model=model, tokenizer=proc.tokenizer,
                    image_processor=proc.image_processor, device="cpu")
    res = pipe(img, candidate_labels=labels, hypothesis_template=template)
    T[name + ".pixel_values"] = inp["pixel_values"][0].contiguous()
    T[name + ".image_embeds"], T[name + ".text_embeds"] = ie.contiguous(), te.contiguous()
    T[name + ".logits_per_image"] = o.logits_per_image.contiguous()
    meta[name] = {"dir": d, "repo": repo, "labels": labels, "template": template, "texts": texts,
                  "input_ids": inp["input_ids"].tolist(),
                  "attention_mask": inp["attention_mask"].tolist() if "attention_mask" in inp else None,
                  "pipeline": {r["label"]: r["score"] for r in res}, "forward_s": dt}
    print(name, o.logits_per_image.tolist(), meta[name]["pipeline"], flush=True)
    del model

repo = "depth-anything/Depth-Anything-V2-Small-hf"
d = fetch(repo, AutoModelForDepthEstimation)
model = AutoModelForDepthEstimation.from_pretrained(d, torch_dtype=torch.float32).eval()
proc = AutoImageProcessor.from_pretrained(d)
inp = proc(images=img, return_tensors="pt")
o, dt = timed(lambda: model(**inp))
post = proc.post_process_depth_estimation(o, target_sizes=[(img.height, img.width)])[0]["predicted_depth"]
T["depth.pixel_values"] = inp["pixel_values"][0].contiguous()
T["depth.predicted_depth"] = o.predicted_depth[0].contiguous()
T["depth.image_depth"] = post.contiguous()
meta["depth"] = {"dir": d, "repo": repo, "forward_s": dt}
print("depth", tuple(o.predicted_depth.shape), float(post.min()), float(post.max()), flush=True)
del model

repo = "facebook/sam-vit-base"
d = fetch(repo, SamModel)
model = SamModel.from_pretrained(d, torch_dtype=torch.float32).eval()
proc = SamProcessor.from_pretrained(d)
inp = proc(images=img, return_tensors="pt")
emb, dt = timed(lambda: model.get_image_embeddings(inp["pixel_values"]))
T["sam.pixel_values"] = inp["pixel_values"][0].contiguous()
T["sam.image_embeddings"] = emb[0].contiguous()
meta["sam"] = {"dir": d, "repo": repo, "encoder_s": dt, "cases": {}}
cases = {"point": dict(input_points=[[[170.0, 230.0]]], input_labels=[[1]]),
         "points": dict(input_points=[[[170.0, 230.0], [450.0, 200.0]]], input_labels=[[1, 0]]),
         "box": dict(input_boxes=[[[10.0, 40.0, 320.0, 470.0]]])}
for cname, kw in cases.items():
    p = proc(images=img, return_tensors="pt", **{k: [v] for k, v in kw.items()})
    args = {k: p[k] for k in ("input_points", "input_labels", "input_boxes") if k in p}
    for multi in (True, False):
        o = model(image_embeddings=emb, multimask_output=multi, **args)
        post = proc.image_processor.post_process_masks(o.pred_masks, p["original_sizes"], p["reshaped_input_sizes"],
                                                       binarize=False)[0][0]
        tag = cname + ("_multi" if multi else "_single")
        T[f"sam.{tag}.iou"] = o.iou_scores[0, 0].contiguous()
        T[f"sam.{tag}.low_res"] = o.pred_masks[0, 0].contiguous()
        T[f"sam.{tag}.masks"] = post.contiguous()
        meta["sam"]["cases"][tag] = {"prompt": kw, "multimask": multi, "iou": o.iou_scores[0, 0].tolist(),
                                     "area": (post > 0).sum(dim=(-1, -2)).tolist()}
        print("sam", tag, o.iou_scores[0, 0].tolist(), meta["sam"]["cases"][tag]["area"], flush=True)
save_file({k: v.float().contiguous() for k, v in T.items()}, os.path.join(out, "vision.ref.safetensors"))
json.dump(meta, open(os.path.join(out, "vision.ref.json"), "w"), indent=1)
print("done", flush=True)
