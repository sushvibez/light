#!/usr/bin/env python3
"""Real-weight FLUX 3 Image Klein reference for diffusion/flux3_real_test.go:
diffusers' modular Flux3DistilledModularPipeline (0.42.1) on
black-forest-labs/flux-3-image-klein, BF16 on CUDA with the VAE at F32 (as
the model card loads it), without the prompt upsampler (a separate 9B
model; the prompt goes in as the full caption, as Light takes it). The
transformer, text encoder and VAE (about 20 GB) stay on the card.

    python -I scripts/verify/ref_flux3_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024), STEPS (default 8 of the model's 16), PROMPT and
SEED as real_image_common.py. Writes <out_dir>/ref.safetensors and ref.json:
noise (1, in_channels, H/16, W/16), ids (the chat template, before padding),
prompt_embeds (the stacked Qwen3-VL states of the padded prompt), the packed
latents after every step, with the latents and model output each step
started from, and the image. REF_TEXT_F32=1 adds prompt_embeds_f32 from
the text encoder loaded again at F32 (Flux3TextEncoderStep's own function,
the default layers 4, 8, ..., 32).

REF_V_F32=1 (the default; 0 skips it) adds an F32 yardstick for the
teacher-forced steps: every transformer call of the run is recorded, and
after the run the transformer is loaded again at F32 and called on the same
inputs (the BF16 latents each step started from, the BF16 prompt states)
with the exact timesteps, F32 sigma, where the pipeline rounds them to BF16
with the latents. ref_vf32.safetensors then holds v<i>_f32 (that output, in
v<i>'s layout) and v<i>_f32_tbf16 (the same with the pipeline's rounded
timesteps), and ref.json's v_f32 the BF16 run's own error against them per
step: what diffusers' BF16 arithmetic and timestep rounding cost each step.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from diffusers import FlowMatchEulerDiscreteScheduler, ModularPipeline  # noqa: E402

import real_image_common as c  # noqa: E402

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "black-forest-labs/flux-3-image-klein"
W, H = c.size()
STEPS = c.steps(8)

local = c.fetch(repo, ["modular_model_index.json", "text_encoder/*", "transformer/*", "vae/*"])  # not the BFL-format files or variants/
t0 = time.time()
blocks = ModularPipeline.from_pretrained(repo).blocks
blocks.sub_blocks.pop("prompt_upsampler")
pipe = blocks.init_pipeline(repo)
pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
pipe.to("cuda")
load_s = time.time() - t0
precision = dict(text_encoder=c.attr_dtype(pipe, "text_encoder"), transformer=c.attr_dtype(pipe, "transformer"), vae=c.attr_dtype(pipe, "vae"))
C = pipe.transformer.config.in_channels
noise = c.noise(1, C, H // 16, W // 16)
ids = None
try:
    proc = pipe.tokenizer
    text = proc.apply_chat_template([{"role": "user", "content": c.PROMPT}], tokenize=False, add_generation_prompt=True)
    ids = torch.tensor((proc.tokenizer if hasattr(proc, "tokenizer") else proc)(text).input_ids)
except Exception as e:  # the ids are a side check
    print("ids:", e)

# Every transformer call: its keyword inputs and output, on the host.
calls = []
v_f32 = os.environ.get("REF_V_F32", "1") != "0"


def _pre(mod, args, kw):
    if v_f32:
        calls.append({"kw": {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in kw.items()}})


hook = pipe.transformer.register_forward_pre_hook(_pre, with_kwargs=True)
rec = c.Steps(getattr(pipe, "scheduler", None) or FlowMatchEulerDiscreteScheduler)
t0 = time.time()
state = pipe(prompt=c.PROMPT, height=H, width=W, num_inference_steps=STEPS, latents=noise.to("cuda", torch.bfloat16),
             output_type="pt")
c.sync()
gen_s = time.time() - t0
rec.restore()
hook.remove()
print("steps recorded", len(rec.xs), "transformer calls", len(calls))
timesteps = state.get("timesteps")
embeds = state.get("prompt_embeds")
c.save(out_dir, {"noise": noise, "ids": ids, "prompt_embeds": embeds, "image": c.image_pt(state.get("images"))},
       dict(model="flux3", repo=repo, prompt=c.PROMPT, width=W, height=H, steps=STEPS, guidance=0.0, seed=c.SEED,
            load_s=load_s, generate_s=gen_s, precision=precision), rec, t0)

if c.text_f32():
    try:
        from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
        pipe.text_encoder.to("cpu")  # room for the F32 copy on a 48 GB card
        pipe.transformer.to("cpu")
        torch.cuda.empty_cache()
        te = c.load_f32(pipe.text_encoder, os.path.join(local, "text_encoder"))
        with torch.no_grad():
            e32 = Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(te, pipe.tokenizer, c.PROMPT, device="cuda", max_sequence_length=8192,
                                                                  pad_multiple=80, hidden_states_layers=list(range(4, 33, 4)))
        if embeds is None or tuple(e32.shape) != tuple(embeds.shape):
            raise ValueError(f"F32 embeds {tuple(e32.shape)}, the pipeline's {None if embeds is None else tuple(embeds.shape)}")
        c.save_extra(out_dir, {"prompt_embeds_f32": e32}, dict(
            text_encoder=c.dtype_name(te), out_dtype=c.dtype_name(e32.dtype),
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
        if len(calls) != len(rec.vs) or timesteps is None:
            raise ValueError(f"{len(calls)} transformer calls for {len(rec.vs)} steps, timesteps {timesteps is not None}")
        cls = type(pipe.transformer)
        pipe.text_encoder.to("cpu")
        pipe.transformer.to("cpu")
        torch.cuda.empty_cache()
        tr = cls.from_pretrained(os.path.join(local, "transformer"), torch_dtype=torch.float32).to("cuda").eval()
        ts = timesteps.float().cpu()
        out, rows = {}, []
        with torch.no_grad():
            for i, call in enumerate(calls):
                kw = {k: (v.to("cuda", torch.float32) if torch.is_tensor(v) and v.is_floating_point() else
                          v.to("cuda") if torch.is_tensor(v) else v) for k, v in call["kw"].items()}
                v = rec.vs[i]
                res = {}
                for tag, exact in (("", True), ("_tbf16", False)):
                    if exact:
                        t1 = ts[i + 1] if i + 1 < len(ts) else torch.zeros(())
                        kw["timestep"] = (ts[i] / 1000).expand(kw["timestep"].shape[0]).to("cuda")
                        kw["target_timestep"] = (t1 / 1000).expand(kw["target_timestep"].shape[0]).to("cuda")
                    else:
                        kw["timestep"] = call["kw"]["timestep"].to("cuda", torch.float32)
                        kw["target_timestep"] = call["kw"]["target_timestep"].to("cuda", torch.float32)
                    o = tr(**kw)[0].float().cpu()
                    if o.numel() != v.numel():
                        raise ValueError(f"step {i}: transformer output {tuple(o.shape)}, model output {tuple(v.shape)}")
                    o = o.reshape(v.shape).contiguous()
                    out[f"v{i}_f32{tag}"] = o
                    res["bf16_vs_f32" + tag] = rel(v, o)
                res["tbf16_vs_f32"] = rel(out[f"v{i}_f32_tbf16"], out[f"v{i}_f32"])
                res["timestep"], res["timestep_bf16"] = float(ts[i] / 1000), float(call["kw"]["timestep"].float()[0])
                rows.append(res)
                print(f"v_f32 step {i + 1}: " + ", ".join(f"{k} {v:.4g}" for k, v in res.items()), flush=True)
        from safetensors.torch import save_file
        save_file(out, os.path.join(out_dir, "ref_vf32.safetensors"))
        c._update_json(out_dir, "v_f32", rows)
    except Exception as e:  # the yardstick is extra
        print("REF_V_F32 failed:", repr(e), flush=True)
        c._update_json(out_dir, "v_f32", {"skipped": repr(e)})
