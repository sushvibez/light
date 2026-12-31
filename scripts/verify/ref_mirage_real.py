#!/usr/bin/env python3
"""Real Mirage (Cactus-Compute/mirage) through swedishembedded/brain's CLI,
for models/mirage_real_test.go (TestMirageRealMatchesCrate).

    python -I scripts/verify/ref_mirage_real.py <brain checkout> <out dir> <photo> ...

Cactus serves Mirage from a closed engine; brain's crates/mirage (Apache
2.0) is the open port Light follows. This builds its `brain` command
(`cargo build --release -p brain-cli --bin brain`: the whole workspace,
about 90 minutes on 2 vCPUs; checked at commit 4d3432d34), links the Hub
snapshot of Cactus-Compute/mirage into brain's model store
(~/.local/share/brain/models), and for each photo writes to <out dir>:

  <name>.png            the photo as RGB PNG (decoded with Pillow, so both
                        sides read the same pixels; JPEG decoders differ)
  <name>.bitmap.json    brain mirage describe --mask_format bitmap --max_tokens 600 --json
  <name>.polygons.json  the same with --mask_format polygons
  <name>.form.json      brain mirage extract --form <form.json> --json
  form.json             the form

Then: LIGHT_MIRAGE_DIR=<model folder> LIGHT_MIRAGE_REF=<out dir> go test
./models -run TestMirageRealMatchesCrate -v
"""
import json
import os
import subprocess
import sys

FORM = {"animal": {"enum": ["cat", "dog", "bird", "none"]},
        "count": {"type": "integer", "minimum": 0, "maximum": 6},
        "indoor": {"enum": ["yes", "no"]}}


def main(brain, out, photos):
    from huggingface_hub import snapshot_download
    from PIL import Image
    binary = os.path.join(brain, "target", "release", "brain")
    if not os.path.exists(binary):
        subprocess.run(["cargo", "build", "--release", "-p", "brain-cli", "--bin", "brain"], cwd=brain, check=True)
    snap = snapshot_download("Cactus-Compute/mirage", allow_patterns=["config.json", "mirage.cact", "mirage.safetensors"])
    store = os.path.join(os.path.expanduser("~"), ".local", "share", "brain", "models", "Cactus-Compute")
    os.makedirs(store, exist_ok=True)
    link = os.path.join(store, "mirage")
    if not os.path.exists(link):
        os.symlink(snap, link)
    os.makedirs(out, exist_ok=True)
    form = json.dumps(FORM)
    with open(os.path.join(out, "form.json"), "w") as f:
        f.write(form)
    for p in photos:
        name = os.path.splitext(os.path.basename(p))[0]
        png = os.path.join(out, name + ".png")
        Image.open(p).convert("RGB").save(png)
        runs = {"bitmap": ["describe", "--mask_format", "bitmap", "--max_tokens", "600"],
                "polygons": ["describe", "--mask_format", "polygons", "--max_tokens", "600"],
                "form": ["extract", "--form", form]}
        for mode, args in runs.items():
            r = subprocess.run([binary, "mirage", args[0], "--image", png] + args[1:] + ["--json"],
                               capture_output=True, text=True, check=True)
            with open(os.path.join(out, f"{name}.{mode}.json"), "w", encoding="utf-8") as f:
                f.write(r.stdout)
            print(name, mode, r.stdout.strip().splitlines()[-1][:160], flush=True)
    print("model folder:", snap)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
