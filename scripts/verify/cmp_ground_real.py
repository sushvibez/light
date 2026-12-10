#!/usr/bin/env python3
"""Compares `light ground` with ref_ground_real.py.

    python -I scripts/verify/cmp_ground_real.py <ref dir> <light dir>

<light dir>/<task>.json is `light ground -o` for each case of <ref dir>/ref.json
(and for WeVisOne <light dir>/<task>.png from -mask-png: the union of the
mattes, <task>-<i>.png each one when there are several). Prints one line per
case: replies equal, the first differing character, and for mattes the mean
|alpha difference| and the IoU at 0.5. Exit 1 when a reply or a matte
(mean difference above 0.01) differs.
"""
import json, os, sys

import numpy as np
from PIL import Image

ref_dir, light_dir = sys.argv[1], sys.argv[2]
ref = json.load(open(os.path.join(ref_dir, "ref.json")))
bad = 0
for c in ref["cases"]:
    task = c["task"]
    p = os.path.join(light_dir, task + ".json")
    if not os.path.exists(p):
        print(f"REAL ground {ref['repo']} {task}: no Light output")
        bad += 1
        continue
    lt = json.load(open(p))
    a, b = " ".join(c["reply"].split()), " ".join(lt["reply"].split())
    same = a == b
    first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    line = f"REAL ground {ref['repo']} {task}: reply {'equal' if same else 'differs at char %d' % first} ({len(a)} chars)"
    if not same:
        bad += 1
        print("  ref  :", a[max(0, first - 60):first + 120])
        print("  light:", b[max(0, first - 60):first + 120])
    masks = c.get("masks") or []
    if masks:
        n = len(masks)
        lfiles = [os.path.join(light_dir, f"{task}.png")] if n == 1 else [os.path.join(light_dir, f"{task}-{i}.png") for i in range(n)]
        diffs, ious = [], []
        for m, lf in zip(masks, lfiles):
            if not os.path.exists(lf):
                diffs.append(1.0)
                ious.append(0.0)
                continue
            r = np.asarray(Image.open(os.path.join(ref_dir, m["file"])).convert("L"), dtype=np.float32) / 255
            g = np.asarray(Image.open(lf).convert("L"), dtype=np.float32) / 255
            if r.shape != g.shape:
                diffs.append(1.0)
                ious.append(0.0)
                continue
            diffs.append(float(np.abs(r - g).mean()))
            ri, gi = r >= 0.5, g >= 0.5
            ious.append(float((ri & gi).sum() / max(1, (ri | gi).sum())))
        line += f"; {n} mattes: mean |diff| max {max(diffs):.4f}, IoU min {min(ious):.4f}"
        if max(diffs) > 0.01:
            bad += 1
    print(line)
sys.exit(1 if bad else 0)
