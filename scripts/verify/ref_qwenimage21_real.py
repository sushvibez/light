#!/usr/bin/env python3
"""Real-weight Qwen-Image 2.1 reference for diffusion/qwenimage21_real_test.go:
diffusers' QwenImage21Pipeline (0.42.1) on Qwen/Qwen-Image-2.1 or
Qwen/Qwen-Image-2.1-Turbo, BF16 on CUDA, the whole pipeline on the card (33
GB of weights), text to image from saved noise without guidance
(true_cfg_scale 1, the model's own setting), with the pipeline's prefix KV
cache (use_kv_cache, its default).

    python -I scripts/verify/ref_qwenimage21_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024), STEPS (default 8 of the pipeline's 40; a pipeline
with sample_sigmas, as the Turbo, always runs their number), PROMPT and SEED
as real_image_common.py. Writes <out_dir>/ref.safetensors and ref.json:
noise (1, 64, H/16, W/16), ids (the templated prompt), prompt_embeds (the
last layer's states before the final norm, without the system tokens), the
packed latents after every step (1, H/16 * W/16, 64), with the latents and
model output each step started from, and the RGBA image. REF_TEXT_F32=1
adds prompt_embeds_f32 from the text encoder loaded again at F32 (34 GB; the
transformer and VAE go to the host first, so it fits a 48 GB card).

REF_V_F32=1 (the default; 0 skips it) adds an F32 yardstick for the
teacher-forced steps, as ref_flux3_real.py: every transformer call's inputs
are recorded, and after the run the transformer is loaded again at F32 (28
GB, alone on the card) and called on them without the KV cache (the cache
only skips recomputing the prompt's keys and values, which do not depend on
the image under causal_condition), with the exact F32 timestep (v<i>_f32)
and with the pipeline's BF16-rounded one (v<i>_f32_tbf16), into
ref_vf32.safetensors; ref.json's v_f32 holds the BF16 run's own error
against them per step.
"""
import gc, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from diffusers import QwenImage21Pipeline  # noqa: E402

import real_image_common as c  # noqa: E402

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen-Image-2.1"
W, H = c.size()

local = c.fetch(repo, ["model_index.json", "processor/*", "scheduler/*", "text_encoder/*", "transformer/*", "vae/*"])
fixed = json.load(open(os.path.join(local, "model_index.json"))).get("sample_sigmas")
STEPS = len(fixed) if fixed else c.steps(8)
t0 = time.time()
pipe = QwenImage21Pipeline.from_pretrained(repo, torch_dtype=torch.bfloat16).to("cuda")
pipe.set_progress_bar_config(disable=True)
load_s = time.time() - t0
precision = dict(text_encoder=c.attr_dtype(pipe, "text_encoder"), transformer=c.attr_dtype(pipe, "transformer"), vae=c.attr_dtype(pipe, "vae"))
C = pipe.transformer.config.in_channels
h, w = H // 16, W // 16
noise = c.noise(1, C, h, w)
packed = noise.reshape(1, C, h * w).transpose(1, 2).contiguous()

with torch.no_grad():
    embeds = pipe._get_qwen_prompt_embeds(c.PROMPT, device="cuda")[0]
ids = pipe.processor.tokenizer(pipe.prompt_template_t2i.format(c.PROMPT)).input_ids
peak_enc = torch.cuda.max_memory_allocated()
torch.cuda.reset_peak_memory_stats()

# Every transformer call's keyword inputs, on the host.
calls = []
v_f32 = os.environ.get("REF_V_F32", "1") != "0"


def _pre(mod, args, kw):
    if v_f32:
        calls.append({k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in kw.items()
                      if k not in ("kv_cache", "kv_cache_mode")})


def _last_step(p, i, t, kw):
    # The text encoder (17 GB) goes to the host before the decode: at
    # 2048x2048 the VAE does not fit beside it on a 48 GB card.
    if i == STEPS - 1:
        p.text_encoder.to("cpu")
        torch.cuda.empty_cache()
    return kw


hook = pipe.transformer.register_forward_pre_hook(_pre, with_kwargs=True)
rec = c.Steps(pipe.scheduler)
t0 = time.time()
with torch.no_grad():
    img = pipe(prompt=c.PROMPT, height=H, width=W, num_inference_steps=STEPS, latents=packed.to("cuda", torch.bfloat16),
               output_type="pt", callback_on_step_end=_last_step).images
c.sync()
gen_s = time.time() - t0
rec.restore()
hook.remove()
timesteps = pipe.scheduler.timesteps.float().cpu()
print("steps recorded", len(rec.xs), "transformer calls", len(calls), "sigmas", pipe.scheduler.sigmas.tolist())
c.save(out_dir, {"noise": noise, "ids": torch.tensor(ids), "prompt_embeds": embeds, "image": c.image_pt(img)},
       dict(model="qwenimage21", repo=repo, prompt=c.PROMPT, width=W, height=H, steps=STEPS, guidance=1.0, seed=c.SEED,
            load_s=load_s, generate_s=gen_s, peak_encode_gib=c.gib(peak_enc), precision=precision,
            sigmas=pipe.scheduler.sigmas.tolist()), rec, t0, peak_enc)

pipe.transformer.to("cpu")  # room for the F32 copies on a 48 GB card
pipe.vae.to("cpu")
torch.cuda.empty_cache()
if c.text_f32():
    try:
        te = c.load_f32(pipe.text_encoder, os.path.join(local, "text_encoder"))
        pipe.text_encoder = te
        with torch.no_grad():
            e32 = pipe._get_qwen_prompt_embeds(c.PROMPT, device="cuda")[0]
        c.save_extra(out_dir, {"prompt_embeds_f32": e32}, dict(
            text_encoder=c.dtype_name(pipe.text_encoder), out_dtype=c.dtype_name(e32.dtype),
            bf16_vs_f32=((embeds.float() - e32.float()).norm() / e32.float().norm()).item()))
        del te
    except Exception as e:  # the F32 pass is extra
        c.text_f32_skipped(out_dir, f"failed: {e!r}")


def rel(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


if v_f32:
    stale = os.path.join(out_dir, "ref_vf32.safetensors")
    if os.path.exists(stale):
        os.remove(stale)
    try:
        if len(calls) != len(rec.vs):
            raise ValueError(f"{len(calls)} transformer calls for {len(rec.vs)} steps")
        cls = type(pipe.transformer)
        pipe.text_encoder = None
        pipe.transformer = None
        gc.collect()
        torch.cuda.empty_cache()
        tr = cls.from_pretrained(os.path.join(local, "transformer"), torch_dtype=torch.float32).to("cuda").eval()
        out, rows = {}, []
        with torch.no_grad():
            for i, call in enumerate(calls):
                kw = {k: (v.to("cuda", torch.float32) if torch.is_tensor(v) and v.is_floating_point() else
                          v.to("cuda") if torch.is_tensor(v) else v) for k, v in call.items()}
                v = rec.vs[i]
                res = {}
                for tag, exact in (("", True), ("_tbf16", False)):
                    if exact:
                        kw["timestep"] = (timesteps[i] / 1000).expand(kw["timestep"].shape[0]).to("cuda")
                    else:
                        kw["timestep"] = call["timestep"].to("cuda", torch.float32)
                    o = tr(**kw)[0].float().cpu()
                    o = o[:, -v.shape[1]:] if o.ndim == 3 and v.ndim == 3 else o
                    if o.numel() != v.numel():
                        raise ValueError(f"step {i}: transformer output {tuple(o.shape)}, model output {tuple(v.shape)}")
                    o = o.reshape(v.shape).contiguous()
                    out[f"v{i}_f32{tag}"] = o
                    res["bf16_vs_f32" + tag] = rel(v, o)
                res["tbf16_vs_f32"] = rel(out[f"v{i}_f32_tbf16"], out[f"v{i}_f32"])
                res["timestep"], res["timestep_bf16"] = float(timesteps[i] / 1000), float(call["timestep"].float()[0])
                rows.append(res)
                print(f"v_f32 step {i + 1}: " + ", ".join(f"{k} {v:.4g}" for k, v in res.items()), flush=True)
        from safetensors.torch import save_file
        save_file(out, os.path.join(out_dir, "ref_vf32.safetensors"))
        c._update_json(out_dir, "v_f32", rows)
    except Exception as e:  # the yardstick is extra
        print("REF_V_F32 failed:", repr(e), flush=True)
        c._update_json(out_dir, "v_f32", {"skipped": repr(e)})
