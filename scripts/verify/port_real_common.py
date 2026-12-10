"""Shared by the real-weight port references (ref_<model>_real.py of Vidu S3,
the try-on ports, TRELLIS.2 and LTX-2.3) that diffusion/*_real_test.go
replay; scripts/verify/run_real_port_checks.sh runs them.

It extends real_image_common.py (noise, the per-step recorder, save():
ref.safetensors + ref.json + ref.png) with what the ports need:

  checkout(name, url, commit)  the official code: $<NAME>_CODE when set,
                               else a clone under $LIGHT_SRC (the driver
                               sets <out>/_src; default ./_src)
  licence(var, text)           refuses to run unless $var is 1
  input_image(env, default)    an input image: $env when set, else default
                               (a path, usually an example of the official
                               repo); returns a PIL RGB image
  video_pt(frames)             a pipeline's video as (1, C, F, H, W) F32 in
                               [0, 1]
  peak()                       the CUDA peak so far (GiB)

The outputs follow real_image_common: noise (Light's layout, rounded to
BF16 where the pipeline runs BF16), step<i> (the latents after step i + 1,
recorded at the scheduler's step), the final latents, image (1, C, H, W)
or video (1, C, F, H, W) in [0, 1], and in ref.json repo, size, steps,
seed, the seconds of every step, peak memory and versions.
"""
import os, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from real_image_common import (PROMPT, SEED, Steps, fetch, gib, image_pt, noise, save, size, steps,  # noqa: E402,F401
                               sync)


def checkout(name, url, commit=None):
    """The official code of name: $<NAME>_CODE, else a (shallow) clone of
    url at commit under $LIGHT_SRC."""
    env = name.upper().replace("-", "_").replace(".", "_") + "_CODE"
    if os.environ.get(env):
        return os.environ[env]
    root = os.environ.get("LIGHT_SRC", os.path.abspath("_src"))
    d = os.path.join(root, name)
    if not os.path.isdir(os.path.join(d, ".git")):
        os.makedirs(root, exist_ok=True)
        print(f"cloning {url} into {d}", flush=True)
        if commit:
            subprocess.run(["git", "init", "-q", d], check=True)
            subprocess.run(["git", "-C", d, "remote", "add", "origin", url], check=True)
            subprocess.run(["git", "-C", d, "fetch", "-q", "--depth", "1", "origin", commit], check=True)
            subprocess.run(["git", "-C", d, "checkout", "-q", "FETCH_HEAD"], check=True)
        else:
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, d], check=True)
    print(f"{name} code: {d} ({env} overrides)", flush=True)
    return d


def licence(var, text):
    """Exits unless $var is 1: the run is allowed where text says."""
    if os.environ.get(var) != "1":
        print(f"refused: {text}; set {var}=1 where the licence allows the run", flush=True)
        sys.exit(3)


def input_image(env, default):
    from PIL import Image
    path = os.environ.get(env) or default
    if not path or not os.path.exists(path):
        raise SystemExit(f"{env}: no image at {path!r}")
    print(f"{env}: {path}", flush=True)
    return Image.open(path).convert("RGB")


def video_pt(frames):
    """(1, C, F, H, W) F32 in [0, 1] from a pipeline's video: a tensor
    (B, C, F, H, W) / (B, F, C, H, W) / (F, C, H, W), a list of PIL images
    or a (F, H, W, C) array."""
    if isinstance(frames, (list, tuple)) and len(frames) == 1 and not hasattr(frames[0], "size"):
        frames = frames[0]
    if isinstance(frames, (list, tuple)):
        import numpy as np
        frames = torch.from_numpy(np.stack([np.asarray(f, dtype=np.float32) / 255 for f in frames]))  # F H W C
    if not torch.is_tensor(frames):
        frames = torch.as_tensor(frames)
    x = frames.float().cpu()
    if x.ndim == 4 and x.shape[-1] in (1, 3, 4):  # F H W C
        x = x.permute(3, 0, 1, 2)[None]
    elif x.ndim == 4:  # F C H W
        x = x.permute(1, 0, 2, 3)[None]
    elif x.ndim == 5 and x.shape[1] not in (1, 3, 4) and x.shape[2] in (1, 3, 4):  # B F C H W
        x = x.permute(0, 2, 1, 3, 4)
    return x.contiguous()


def peak():
    return gib(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0.0
