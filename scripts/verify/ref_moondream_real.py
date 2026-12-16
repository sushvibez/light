#!/usr/bin/env python3
"""Real Moondream 2 against its own code, for `light vision -model moondream`.

    python -I scripts/verify/ref_moondream_real.py ref <out dir> <photo> [revision]
    python -I scripts/verify/ref_moondream_real.py cmp <out dir> <light dir>

ref loads vikhyatk/moondream2 (trust_remote_code, the given revision,
default main: the snapshot `light vision` downloads) in F32 on the CPU, or
CUDA when DEVICE=cuda, with the BF16 checkpoint widened to F32 and the crops in F32 (vision.prepare_crops makes
them BF16; Light keeps them in F32), and runs greedily (temperature 0):
a short and a normal caption, a query, detect and point. Writes
<out>/ref.json with the revision, the replies and the objects.

cmp reads <light dir>/<case>.txt (caption / query text) and <case>.json
(detect / point JSON) written by

    light vision -model moondream -temp 0 -task caption -length short <photo>
    light vision -model moondream -temp 0 -task query -text <question> <photo>
    light vision -model moondream -task detect -text <object> <photo>

and prints per case: text equal (or the first differing character) and
for objects the count and the largest coordinate difference. Exit 1 when a
reply differs or a coordinate is off by more than 0.01 of the image.
"""
import json, os, sys

CASES = [
    ("caption-short", "caption", "short"),
    ("caption-normal", "caption", "normal"),
    ("query", "query", "How many cats are in the picture, and what are they lying on?"),
    ("detect", "detect", "cat"),
    ("point", "point", "remote control"),
]


def ref(out, photo, rev):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM
    from huggingface_hub import HfApi

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = os.environ.get("DEVICE", "cpu")
    sha = HfApi().model_info("vikhyatk/moondream2", revision=rev).sha
    m = AutoModelForCausalLM.from_pretrained("vikhyatk/moondream2", revision=sha, trust_remote_code=True,
                                             dtype=torch.float32, device_map={"": dev})
    pkg = type(m).__module__.rsplit(".", 1)[0]
    md, crops = sys.modules[pkg + ".moondream"], sys.modules[pkg + ".image_crops"]
    assert not crops.HAS_VIPS, "uninstall pyvips: Light resizes as Pillow does"

    def prepare_crops_f32(image, config, device):
        oc = crops.overlap_crop_image(np.array(image.convert("RGB")), max_crops=config.max_crops,
                                      overlap_margin=config.overlap_margin)
        c = torch.from_numpy(np.transpose(oc["crops"], (0, 3, 1, 2))).to(device=device, dtype=torch.float32)
        return c.div_(255.0).sub_(0.5).div_(0.5), oc["tiling"]

    md.prepare_crops = prepare_crops_f32
    model = m.model.float()  # HfMoondream builds MoondreamModel in BF16 whatever dtype is asked
    model._setup_caches()  # F32 KV caches (from_pretrained leaves none)
    for p in model.parameters():
        assert p.dtype == torch.float32, p.dtype
    img = Image.open(photo).convert("RGB")
    res = {"repo": "vikhyatk/moondream2", "revision": sha, "photo": os.path.basename(photo),
           "size": list(img.size), "device": dev, "cases": {}}
    greedy = {"temperature": 0, "max_tokens": 512}
    with torch.inference_mode():
        enc = model.encode_image(img)
        for name, task, arg in CASES:
            if task == "caption":
                r = model.caption(enc, length=arg, settings=greedy)["caption"]
            elif task == "query":
                r = model.query(enc, arg, settings=greedy)["answer"]
            elif task == "detect":
                r = model.detect(enc, arg)["objects"]
            else:
                r = model.point(enc, arg)["points"]
            res["cases"][name] = {"task": task, "arg": arg, "result": r}
            print(name, json.dumps(r)[:300], flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "ref.json"), "w"), indent=1)


def cmp(out, light):
    ref = json.load(open(os.path.join(out, "ref.json")))
    bad = 0
    for name, c in ref["cases"].items():
        r = c["result"]
        if c["task"] in ("caption", "query"):
            got = open(os.path.join(light, name + ".txt"), encoding="utf-8").read().strip()
            want = r.strip()
            if got == want:
                print(f"REAL moondream {name}: equal ({len(want)} chars)")
            else:
                i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
                print(f"REAL moondream {name}: DIFFERS at char {i}: light {got[max(0, i-20):i+40]!r} ref {want[max(0, i-20):i+40]!r}")
                bad += 1
            continue
        got = json.load(open(os.path.join(light, name + ".json")))
        key = "objects" if c["task"] == "detect" else "points"
        fields = ["x_min", "y_min", "x_max", "y_max"] if key == "objects" else ["x", "y"]
        g = got[key]
        if len(g) != len(r):
            print(f"REAL moondream {name}: {len(g)} objects, reference {len(r)}")
            bad += 1
            continue
        worst = max((abs(a[f] - b[f]) for a, b in zip(g, r) for f in fields), default=0.0)
        ok = worst <= 0.01
        bad += not ok
        print(f"REAL moondream {name}: {len(g)} objects, largest difference {worst:.2e} of the image{'' if ok else ' FAIL'}")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "main")
    else:
        sys.exit(cmp(sys.argv[2], sys.argv[3]))
