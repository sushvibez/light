#!/usr/bin/env python3
"""Real-weight MOSS-Image reference for diffusion/moss_image_real_test.go:
the release's own pipeline_moss_image.py (OpenMOSS-Team/MOSS-Image-SFT,
Apache 2.0; 27 GB: the Qwen3.5-9B text encoder 16.8 GB, the 5B transformer
10.2 GB, both BF16, and the FLUX.2 VAE with its small decoder, F32), loaded
component by component as its from_components_pretrained does, with the
model card's settings: BF16 text encoder and transformer, F32 VAE, F32
noise from a CPU generator, guidance 3 against the empty prompt with block
22 skipped in the negative branch. Under 40 GB of device memory the
pipeline runs with model CPU offload (the transformer stays on the card
for the steps).

    python -I scripts/verify/ref_moss_image_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024), STEPS (default 50, the card's), PROMPT and SEED
as real_image_common.py. Writes <out_dir>/ref.safetensors and ref.json:
noise (1, 128, H/16, W/16; torch.randn on a CPU generator seeded SEED, as
the card samples it), ids (the chat-formatted prompt's tokens),
prompt_embeds and neg_embeds (the text encoder's last hidden states of the
prompt and of the empty negative prompt), the latents before and after
every step with the guided velocity it took, and the image.

REF_V_F32=1 (the default; 0 skips it) adds an F32 yardstick for the
teacher-forced steps: every transformer call of the run is recorded; after
the run the transformer is loaded again at F32 and called on the same
inputs (the latents each step started from, the BF16 text states), and
v<i>_f32 is the guided velocity from those two outputs, in F32;
ref_vf32.safetensors holds them and ref.json's v_f32 the BF16 run's own
error against them per step.
"""
import importlib.util, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import real_image_common as c  # noqa: E402

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "OpenMOSS-Team/MOSS-Image-SFT"
W, H = c.size()
STEPS = c.steps(50)
GUIDANCE, SKIP = 3.0, [22]

snap = c.fetch(repo, ["model_index.json", "pipeline_moss_image.py", "scheduler/*", "text_encoder/*", "tokenizer/*",
                      "transformer/*.json", "transformer/*.safetensors", "vae/*"])
spec = importlib.util.spec_from_file_location("pipeline_moss_image", os.path.join(snap, "pipeline_moss_image.py"))
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
from diffusers import AutoencoderKLFlux2  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

t0 = time.time()
sub = lambda s: os.path.join(snap, s)
tr = mod.MOSSImageTransformer.from_pretrained(sub("transformer"), torch_dtype=torch.bfloat16).eval()
te = AutoModel.from_pretrained(sub("text_encoder"), dtype=torch.bfloat16).eval()
tok = AutoTokenizer.from_pretrained(sub("tokenizer"))
vae = AutoencoderKLFlux2.from_pretrained(sub("vae"), torch_dtype=torch.float32).eval()
sched = mod.MOSSImageScheduler.from_pretrained(sub("scheduler"))
pipe = mod.MOSSImagePipeline(tr, sched, te, tok, vae)
total = torch.cuda.get_device_properties(0).total_memory
offload = total < 40 * 2**30
if offload:
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)
load_s = time.time() - t0
precision = dict(text_encoder=c.dtype_name(te), transformer=c.dtype_name(tr), vae=c.dtype_name(vae))
print("loaded in", round(load_s), "s; offload", offload, precision, flush=True)

C = tr.config.latent_channels
noise = torch.randn((1, C, H // 16, W // 16), generator=torch.Generator("cpu").manual_seed(c.SEED), dtype=torch.float32)
formatted = tok.apply_chat_template([{"role": "user", "content": c.PROMPT}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=True)
ids = torch.tensor(tok(formatted, truncation=True, max_length=4096).input_ids)
with torch.no_grad():
    pe, _ = pipe.encode_prompt(c.PROMPT)
    ne, _ = pipe.encode_prompt("")
peak_enc = torch.cuda.max_memory_allocated()

calls = []
v_f32 = os.environ.get("REF_V_F32", "1") != "0"


def _pre(m, args, kw):
    if v_f32:
        calls.append(dict(x=args[0].detach().float().cpu().clone(), t=float(torch.as_tensor(args[1]).float().reshape(-1)[0]),
                          ctx=args[2].detach().cpu().clone(), skip=list(kw.get("skip_layers") or [])))


hook = tr.register_forward_pre_hook(_pre, with_kwargs=True)
rec = c.Steps(sched)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
with torch.no_grad():
    img = pipe(prompt_embeds=pe, negative_prompt_embeds=ne, height=H, width=W, num_inference_steps=STEPS,
               guidance_scale=GUIDANCE, uncond_skip_layers=SKIP, latents=noise.clone(), output_type="pt").images
c.sync()
gen_s = time.time() - t0
rec.restore()
hook.remove()
print("steps recorded", len(rec.xs), "transformer calls", len(calls), "sigmas", sched.sigmas.tolist(), flush=True)
c.save(out_dir, {"noise": noise, "ids": ids, "prompt_embeds": pe[0], "neg_embeds": ne[0], "image": c.image_pt(img)},
       dict(model="moss-image", repo=repo, prompt=c.PROMPT, width=W, height=H, steps=STEPS, guidance=GUIDANCE,
            uncond_skip_layers=SKIP, seed=c.SEED, load_s=load_s, generate_s=gen_s, offload=offload, precision=precision),
       rec, t0, peak_enc)


def rel(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


if v_f32:
    stale = os.path.join(out_dir, "ref_vf32.safetensors")
    if os.path.exists(stale):
        os.remove(stale)
    try:
        if len(calls) != 2 * len(rec.vs):
            raise ValueError(f"{len(calls)} transformer calls for {len(rec.vs)} steps")
        pipe.maybe_free_model_hooks()
        if hasattr(pipe, "remove_all_hooks"):
            pipe.remove_all_hooks()
        del pipe, tr, te
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        t32 = mod.MOSSImageTransformer.from_pretrained(sub("transformer"), torch_dtype=torch.float32).to("cuda").eval()
        out, rows = {}, []
        t1 = time.time()
        with torch.no_grad():
            for i in range(len(rec.vs)):
                o = []
                for call in calls[2 * i:2 * i + 2]:
                    x = call["x"].to("cuda")
                    ctx = call["ctx"].to("cuda", torch.float32)
                    o.append(t32(x, call["t"], ctx, skip_layers=call["skip"] or None).sample.float())
                v = (o[1] + GUIDANCE * (o[0] - o[1])).cpu().reshape(rec.vs[i].shape).contiguous()
                out[f"v{i}_f32"] = v
                res = {"bf16_vs_f32": rel(rec.vs[i], v), "timestep": calls[2 * i]["t"]}
                rows.append(res)
                print(f"v_f32 step {i + 1}: " + ", ".join(f"{k} {v:.4g}" for k, v in res.items()), flush=True)
        print("F32 yardstick in", round(time.time() - t1), "s", flush=True)
        from safetensors.torch import save_file
        save_file(out, os.path.join(out_dir, "ref_vf32.safetensors"))
        c._update_json(out_dir, "v_f32", rows)
    except Exception as e:  # the yardstick is extra
        print("REF_V_F32 failed:", repr(e), flush=True)
        c._update_json(out_dir, "v_f32", {"skipped": repr(e)})
