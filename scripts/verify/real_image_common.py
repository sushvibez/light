"""Shared by the real-weight image references (ref_qwenimage21_real.py,
ref_flux3_real.py, ref_krea2_real.py, ref_minimax_h3_image_real.py,
ref_ming_image_real.py) that diffusion/*_real_test.go replay.

Each writes <out_dir>/ref.safetensors and ref.json:

  noise          the starting noise in Light's layout, rounded to BF16 (the
                 pipeline casts it to BF16 itself, so both start equal)
  step<i>        the latents after step i + 1, in the pipeline's layout
                 (recorded at the scheduler's step)
  prompt_embeds  the prompt conditioning
  latents        the final latents, where Light returns them
  image          the decoded image, (1, C, H, W) in [0, 1]
  ids            the prompt's token ids, where cheap to get

and ref.json: repo, prompt, size, steps, the seconds of every step, the
steady seconds per step, the peak CUDA memory (allocated; and during the
steps after the first) and versions. Also ref.png, to look at.

The environment sets the inputs: PROMPT, SIZE (WxH, default 1024x1024),
STEPS, SEED (default 42).
"""
import json, os, time

import torch
from safetensors.torch import save_file

PROMPT = os.environ.get("PROMPT", "A red fox sitting in fresh snow at the edge of a pine forest at dawn, soft golden light "
                        "through the trees, breath steaming in the cold air, a weathered wooden sign reading \"LIGHT\" beside it, "
                        "photographic detail, shallow depth of field")
SEED = int(os.environ.get("SEED", "42"))


def fetch(repo, patterns):
    """The local folder of repo: itself, or a Hub snapshot of only the files
    the pipeline reads (the repos also hold single-file checkpoints, FP8
    variants and other layouts of the same weights)."""
    if os.path.isdir(repo):
        return repo
    from huggingface_hub import snapshot_download
    t0 = time.time()
    path = snapshot_download(repo, allow_patterns=patterns)
    print(f"{repo}: {path} ({time.time() - t0:.0f} s)", flush=True)
    return path


def size(default=(1024, 1024)):
    s = os.environ.get("SIZE")
    if not s:
        return default
    w, h = s.lower().split("x")
    return int(w), int(h)


def steps(default):
    return int(os.environ.get("STEPS", default))


def noise(*shape):
    """Seeded noise rounded to BF16, as F32."""
    g = torch.Generator().manual_seed(SEED)
    return torch.randn(*shape, generator=g).to(torch.bfloat16).float()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gib(b):
    return b / 2**30


class Steps:
    """Records the output of every scheduler step (class-wide, so whichever
    instance the pipeline holds) and when it came, and resets the CUDA peak
    after the first so that peak_steps is the denoising loop's."""

    def __init__(self, sched):
        cls = sched if isinstance(sched, type) else type(sched)
        self.cls, self.orig = cls, cls.step
        self.xs, self.stamps, self.peak_first = [], [], 0
        rec = self

        def step(this, *a, **k):
            out = rec.orig(this, *a, **k)
            x = out[0] if isinstance(out, (tuple, list)) else getattr(out, "prev_sample", out)
            sync()
            rec.stamps.append(time.time())
            rec.xs.append(x.detach().float().cpu().clone())
            if len(rec.xs) == 1 and torch.cuda.is_available():
                rec.peak_first = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            return out

        cls.step = step

    def restore(self):
        self.cls.step = self.orig

    def tensors(self):
        return {f"step{i}": x for i, x in enumerate(self.xs)}

    def times(self, start):
        """Seconds of every step (the first from start) and the steady mean."""
        if not self.stamps:
            return [], 0.0
        ts = [self.stamps[0] - start] + [b - a for a, b in zip(self.stamps, self.stamps[1:])]
        steady = (self.stamps[-1] - self.stamps[0]) / (len(self.stamps) - 1) if len(self.stamps) > 1 else ts[0]
        return ts, steady


def image_pt(images):
    """A pipeline's output_type="pt" images as (1, C, H, W) F32."""
    if isinstance(images, (list, tuple)):
        images = images[0] if len(images) == 1 else torch.stack(list(images))
    if images.ndim == 3:
        images = images[None]
    if images.ndim == 5:  # (B, C, F, H, W) of one frame
        images = images[:, :, 0]
    return images.float().cpu().contiguous()


def save(out_dir, tensors, meta, rec=None, start=None, peak_total=None):
    """Writes ref.safetensors, ref.json and ref.png; prints the meta."""
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for k, v in tensors.items():
        if v is None:
            continue
        v = v.detach().cpu()
        if v.dtype in (torch.bfloat16, torch.float16, torch.float64):
            v = v.float()
        if v.dtype in (torch.int32, torch.int16, torch.uint8, torch.bool):
            v = v.long()
        out[k] = v.contiguous().clone()
    if rec is not None:
        for k, v in rec.tensors().items():
            out.setdefault(k, v)
        ts, steady = rec.times(start)
        meta.update(step_s=ts, steady_step_s=steady)
        if torch.cuda.is_available():
            meta["peak_steps_gib"] = gib(torch.cuda.max_memory_allocated())
            meta["peak_gib"] = gib(max(rec.peak_first, torch.cuda.max_memory_allocated(), peak_total or 0))
    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name(0)
    meta.update(torch=torch.__version__, diffusers=_version("diffusers"), transformers=_version("transformers"))
    save_file(out, os.path.join(out_dir, "ref.safetensors"))
    json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w"), indent=1)
    if "image" in out:
        try:
            from PIL import Image
            a = (out["image"][0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
            Image.fromarray(a if a.shape[2] in (3, 4) else a[:, :, :3]).save(os.path.join(out_dir, "ref.png"))
        except Exception as e:  # the picture is only to look at
            print("ref.png:", e)
    print({k: tuple(v.shape) for k, v in out.items()})
    print(json.dumps({k: v for k, v in meta.items() if k != "step_s"}))


def _version(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return None
