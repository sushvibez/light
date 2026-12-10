#!/usr/bin/env python3
"""Real-weight references for `light ground`: WeVisOne-VL and LocateAnything
against their release code, greedy, F32 on CUDA.

    python -I scripts/verify/ref_ground_real.py <out dir> <repo> <photo> <task>=<query> [<task>=<query> ...]

tencent/WeVisOne-VL-2B / -4B: the release engine (wevisone_vl.WeVisOneVL,
transformers backend; WEVISONE_SRC=<checkout of Tencent/WeVisOne-VL>, which
needs transformers 5), dtype float32, repetition_penalty 1.0 (Light's
greedy decoding has none; the release's default is 1.05). Queries for
detection / point are comma separated, as for `light ground -query`. The
mattes are written as 8-bit PNGs (<task>-<i>.png).

nvidia/LocateAnything-3B: the model card's LocateAnythingWorker.predict
(trust_remote_code; transformers 4.57.1), float32, generation_mode hybrid,
temperature 0 (greedy), top_p 0.9, repetition_penalty 1.1, as `light ground`'s
defaults (LA_MODE=slow or fast: the other decoding modes, `light ground -mode`).

Writes <out>/ref.json: per case the task, query, prompt, reply, boxes and
seconds. scripts/verify/cmp_ground_real.py compares it with Light's JSON.
"""
import json, os, sys, time

import numpy as np
import torch
from PIL import Image

out, repo, photo = sys.argv[1], sys.argv[2], sys.argv[3]
cases = [a.split("=", 1) for a in sys.argv[4:]]
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
img = Image.open(photo).convert("RGB")
res = {"repo": repo, "photo": photo, "size": list(img.size), "cases": []}
t0 = time.time()

if "locateanything" in repo.lower():
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    snap = snapshot_download(repo, ignore_patterns=["assets/*", "*.mp4"])
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
    proc = AutoProcessor.from_pretrained(snap, trust_remote_code=True)
    from transformers import AutoConfig

    # SDPA instead of the config's magi attention (magi_attention is a CUDA
    # extension; ref_locateanything.py uses SDPA too).
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    cfg._attn_implementation = cfg.text_config._attn_implementation = cfg.vision_config._attn_implementation = "sdpa"
    model = AutoModel.from_pretrained(snap, config=cfg, torch_dtype=torch.float32, trust_remote_code=True).to(dev).eval()
    res["load_s"] = round(time.time() - t0, 1)
    sys.path.insert(0, snap)
    task_prompt = {
        "detection": lambda q: "Locate all the instances that matches the following description: "
                               + "</c>".join(s.strip() for s in q.split(",") if s.strip()) + ".",
        "referring": lambda q: f"Locate a single instance that matches the following description: {q}.",
        "grounding": lambda q: f"Locate all the instances that match the following description: {q}.",
        "point": lambda q: f"Point to: {q}.",
        "ocr": lambda q: "Detect all the text in box format.",
    }
    for task, query in cases:
        question = task_prompt[task](query)
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": question}]}]
        text = proc.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = proc.process_vision_info(messages)
        inputs = proc(text=[text], images=images, videos=videos, return_tensors="pt").to(dev)
        t1 = time.time()
        with torch.no_grad():
            r = model.generate(pixel_values=inputs["pixel_values"].to(torch.float32), input_ids=inputs["input_ids"],
                               attention_mask=inputs["attention_mask"], image_grid_hws=inputs.get("image_grid_hws"),
                               tokenizer=tok, max_new_tokens=1024, use_cache=True,
                               generation_mode=os.environ.get("LA_MODE", "hybrid"),
                               temperature=0.0, do_sample=False, top_p=0.9, repetition_penalty=1.1, verbose=False)
        answer = r[0] if isinstance(r, tuple) else r
        if isinstance(answer, (list, tuple)):
            answer = answer[0]
        res["cases"].append({"task": task, "query": query, "prompt": question, "reply": str(answer).strip(),
                             "prompt_tokens": int(inputs["input_ids"].shape[1]), "seconds": round(time.time() - t1, 2)})
        print(task, repr(query), "->", repr(str(answer)[:300]), flush=True)
else:
    sys.path.insert(0, os.environ["WEVISONE_SRC"])
    from wevisone_vl import WeVisOneVL

    eng = WeVisOneVL(repo, backend="transformers", device=dev, dtype="float32")
    res["load_s"] = round(time.time() - t0, 1)
    for task, query in cases:
        q = [s.strip() for s in query.split(",") if s.strip()] if task in ("detection", "point") else query
        t1 = time.time()
        r = eng.predict(img, task=task, query=q, repetition_penalty=1.0, max_new_tokens=1024)
        c = {"task": task, "query": query, "prompt": r.prompt, "reply": r.response, "boxes": [list(map(float, b)) for b in r.boxes],
             "seconds": round(time.time() - t1, 2), "masks": []}
        for i, m in enumerate(r.masks):
            a = np.asarray(m, dtype=np.float32)
            if a.max() > 1.0:
                a = a / 255.0
            fn = f"{task}-{i}.png"
            Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8), "L").save(os.path.join(out, fn))
            c["masks"].append({"file": fn, "area": int((a >= 0.5).sum())})
        res["cases"].append(c)
        print(task, repr(query), "->", repr(r.response[:300]), len(r.masks), "masks", flush=True)
json.dump(res, open(os.path.join(out, "ref.json"), "w"), indent=1)
print("wrote", os.path.join(out, "ref.json"))
