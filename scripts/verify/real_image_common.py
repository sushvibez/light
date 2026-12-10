"""Shared by the real-weight image references (ref_qwenimage21_real.py,
ref_flux3_real.py, ref_krea2_real.py, ref_minimax_h3_image_real.py,
ref_ming_image_real.py, ref_ideogram4_real.py) that diffusion/*_real_test.go replay.

Each writes <out_dir>/ref.safetensors and ref.json:

  noise          the starting noise in Light's layout, rounded to BF16 (the
                 pipeline casts it to BF16 itself, so both start equal)
  step<i>        the latents after step i + 1, in the pipeline's layout
                 (recorded at the scheduler's step)
  pre<i>         the latents step i + 1 started from (the scheduler's
                 sample), in the same layout: the Go tests' teacher-forced
                 pass starts each of Light's steps from these
  v<i>           the model output step i + 1 used (the scheduler's
                 model_output): the velocity that pass compares Light's with
  prompt_embeds  the prompt conditioning
  latents        the final latents, where Light returns them
  image          the decoded image, (1, C, H, W) in [0, 1]
  ids            the prompt's token ids, where cheap to get

and ref.json: repo, prompt, size, steps, the seconds of every step, the
steady seconds per step, the peak CUDA memory (allocated; and during the
steps after the first), versions, and precision: the dtype each part of the
reference computed in (text_encoder, transformer, vae: "bf16" or "f32", read
from the loaded modules' parameters; diffusers runs a module in its
parameters' dtype). Also ref.png, to look at.

REF_TEXT_F32=1 asks a script whose text encoder fits beside the rest for a
second conditioning pass with the encoder in F32 (its BF16 weights upcast:
what Light computes, BF16-stored weights and F32 arithmetic). save_extra
writes it to ref_f32.safetensors as <key>_f32 and notes it in ref.json
(text_f32). The pass runs after the main run, so its time and memory do not
count; a failure there is printed and noted, and the main reference stays.

The environment sets the inputs: PROMPT, SIZE (WxH, default 1024x1024),
STEPS, SEED (default 42).
"""
import inspect, json, os, time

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


def text_f32():
    """Whether REF_TEXT_F32=1 asks for the F32 text encoder pass."""
    return os.environ.get("REF_TEXT_F32", "") == "1"


def dtype_name(m):
    """The dtype a module computes in, as the Go tests name it ("bf16",
    "f16", "f32"), read from its first floating parameter; "-" when there
    is none to read."""
    try:
        if isinstance(m, torch.dtype):
            dt = m
        else:
            dt = next(p.dtype for p in m.parameters() if p.is_floating_point())
    except Exception:
        return "-"
    return {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}.get(dt, str(dt))


def attr_dtype(obj, name):
    """dtype_name of obj.name, "-" when there is no such component."""
    try:
        return dtype_name(getattr(obj, name))
    except Exception:
        return "-"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gib(b):
    return b / 2**30


def _host(x):
    """A contiguous F32 host copy, or None for a non-tensor (clone alone
    keeps a view's strides, and safetensors refuses those)."""
    if not torch.is_tensor(x):
        return None
    return x.detach().float().cpu().contiguous().clone()


def _step_inputs(sig, this, a, k):
    """The model output and the sample of a scheduler step call: by name
    (diffusers' step(model_output, timestep, sample, ...)), else the first
    and the last tensor argument of more than one dimension."""
    if sig is not None:
        try:
            b = sig.bind_partial(this, *a, **k).arguments
            mo = next((b[n] for n in ("model_output", "noise_pred", "velocity") if torch.is_tensor(b.get(n))), None)
            sm = next((b[n] for n in ("sample", "latents", "x_t", "x") if torch.is_tensor(b.get(n))), None)
            if mo is not None and sm is not None:
                return mo, sm
        except TypeError:
            pass
    ts = [v for v in list(a) + list(k.values()) if torch.is_tensor(v) and v.ndim > 1]
    if len(ts) >= 2:
        return ts[0], ts[-1]
    return None, None


class Steps:
    """Records every scheduler step (class-wide, so whichever instance the
    pipeline holds): the latents it starts from, the model output it uses,
    the latents it returns and when it came. Resets the CUDA peak after the
    first so that peak_steps is the denoising loop's."""

    def __init__(self, sched):
        cls = sched if isinstance(sched, type) else type(sched)
        self.cls, self.orig = cls, cls.step
        self.xs, self.pres, self.vs, self.stamps, self.peak_first = [], [], [], [], 0
        rec = self
        try:
            sig = inspect.signature(self.orig)
        except (TypeError, ValueError):
            sig = None

        def step(this, *a, **k):
            # The inputs before the call: a scheduler may update sample in place.
            mo, sample = _step_inputs(sig, this, a, k)
            rec.pres.append(_host(sample))
            rec.vs.append(_host(mo))
            out = rec.orig(this, *a, **k)
            x = out[0] if isinstance(out, (tuple, list)) else getattr(out, "prev_sample", out)
            sync()
            rec.stamps.append(time.time())
            rec.xs.append(_host(x))
            if len(rec.xs) == 1 and torch.cuda.is_available():
                rec.peak_first = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            return out

        cls.step = step

    def restore(self):
        self.cls.step = self.orig

    def tensors(self):
        out = {f"step{i}": x for i, x in enumerate(self.xs)}
        out.update({f"pre{i}": x for i, x in enumerate(self.pres) if x is not None})
        out.update({f"v{i}": x for i, x in enumerate(self.vs) if x is not None})
        return out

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


def _for_file(tensors):
    """The tensors as safetensors takes them: on the host, F32 or I64, and
    every one contiguous (a step's latents can be a transposed view: FLUX 3
    Klein's are)."""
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
    return out


def save(out_dir, tensors, meta, rec=None, start=None, peak_total=None):
    """Writes ref.safetensors, ref.json and ref.png; prints the meta."""
    os.makedirs(out_dir, exist_ok=True)
    tensors = dict(tensors)
    if rec is not None:
        for k, v in rec.tensors().items():
            tensors.setdefault(k, v)
    out = _for_file(tensors)
    if rec is not None:
        ts, steady = rec.times(start)
        meta.update(step_s=ts, steady_step_s=steady)
        if torch.cuda.is_available():
            meta["peak_steps_gib"] = gib(torch.cuda.max_memory_allocated())
            meta["peak_gib"] = gib(max(rec.peak_first, torch.cuda.max_memory_allocated(), peak_total or 0))
    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name(0)
    meta.update(torch=torch.__version__, diffusers=_version("diffusers"), transformers=_version("transformers"))
    save_file(out, os.path.join(out_dir, "ref.safetensors"))
    stale = os.path.join(out_dir, "ref_f32.safetensors")  # an earlier reference's F32 pass
    if os.path.exists(stale):
        os.remove(stale)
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


def _update_json(out_dir, key, value):
    p = os.path.join(out_dir, "ref.json")
    j = json.load(open(p))
    j[key] = value
    json.dump(j, open(p, "w"), indent=1)


def save_extra(out_dir, tensors, meta):
    """Writes the F32 text encoder pass after save: tensors (named
    <key>_f32) to ref_f32.safetensors, meta to ref.json's text_f32."""
    out = _for_file(tensors)
    save_file(out, os.path.join(out_dir, "ref_f32.safetensors"))
    _update_json(out_dir, "text_f32", dict(meta, keys=sorted(out)))
    print("text_f32:", {k: tuple(v.shape) for k, v in out.items()}, json.dumps(meta))


def load_f32(module, folder):
    """A fresh F32 load of module's class from folder, on the card: the BF16
    checkpoint's values exactly, and buffers (RoPE inv_freq) computed at
    F32, which upcasting the loaded BF16 module would leave rounded."""
    cls = type(module)
    m = cls.from_pretrained(folder, dtype=torch.float32)
    if dtype_name(m) != "f32":  # a transformers without the dtype argument
        m = cls.from_pretrained(folder, torch_dtype=torch.float32)
    return m.to("cuda").eval()


def text_f32_skipped(out_dir, why):
    """Notes in ref.json why there is no F32 text encoder pass (a failure,
    or a script that has none); the main reference stays."""
    print("REF_TEXT_F32:", why, flush=True)
    _update_json(out_dir, "text_f32", {"skipped": why})


def _version(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return None
