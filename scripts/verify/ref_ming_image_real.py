#!/usr/bin/env python3
"""Real-weight Ming-Image-0.2-Design reference for
diffusion/ming_image_real_test.go: inclusionAI/Ming-Image's own code (the
way its infer.py loads and runs a checkpoint, device map "none"), BF16 on
CUDA, eager attention, text to image from saved noise without guidance (the
release's default). Everything stays on the card: 53 GB of weights (the
Bailing MoE language model 34 GB, connector 6 GB, transformer 12 GB).

MING_CODE is a checkout of github.com/inclusionAI/Ming-Image, MING_PACKAGES
(optional) a folder with the versions its requirements.txt pins
(transformers 4.57.1, diffusers 0.36.0, huggingface-hub 0.34.0, tokenizers
0.22.2, accelerate 1.13.0), put in front of the environment's own, as
ref_ming_image.py does.

    MING_CODE=<clone> MING_PACKAGES=<dir> python -I scripts/verify/ref_ming_image_real.py <out_dir> [repo or folder]

SIZE (default 1024x1024, one of the model's sizes; it is sampled as given),
STEPS (default 8 of the release's 12), PROMPT and SEED as
real_image_common.py. Writes <out_dir>/ref.safetensors and ref.json: noise
(1, 16, H/8, W/8), ids (the prompt with the system prompt), cond1 / cond2
(the connector's condition over the learnable tokens and the projected
prompt states), the latents after every step (with the latents and model output each step
started from), the final latents (as the
VAE gets them, times its scaling factor) and the VAE's RGBA output in
[0, 1] before any rounding.
Also states (the input of proj_directvlm: the prompt's selected hidden
states, joined and masked) and hs<i> (the prompt's rows of every hidden
state of the language model). With REF_TEXT_F32=1 the DiT and VAE are
freed and the text side runs again at F32 (no autocast, the rotary
frequencies computed again at F32): the same keys with _f32 in
ref_f32.safetensors.
"""
import json, os, sys, time
from pathlib import Path

code = os.path.abspath(os.environ["MING_CODE"])
if os.environ.get("MING_PACKAGES"):
    sys.path.insert(0, os.path.abspath(os.environ["MING_PACKAGES"]))
sys.path.insert(0, code)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import infer  # noqa: E402
import real_image_common as c  # noqa: E402
from inference_profile import load_checkpoint_capabilities  # noqa: E402
from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration  # noqa: E402
from processing_bailingmm2 import load_bailingmm2_processor  # noqa: E402

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "inclusionAI/Ming-Image-0.2-Design"
W, H = c.size()
STEPS = c.steps(8)
DT = torch.bfloat16
local = Path(c.fetch(repo, ["config.json", "mllm/*", "connector/*", "mlp/*", "transformer/*", "vae/*", "scheduler/*"]))
profile = load_checkpoint_capabilities(local)
vcfg = json.load(open(local / "vae" / "config.json"))
SCALE, SHIFT = vcfg.get("scaling_factor") or 1.0, vcfg.get("shift_factor") or 0.0
Cz = json.load(open(local / "transformer" / "config.json"))["in_channels"]
noise = c.noise(1, Cz, H // 8, W // 8)

t0 = time.time()
processor = load_bailingmm2_processor(str(local / "mllm"))
m = BailingMM2NativeForConditionalGeneration.from_pretrained(str(local), torch_dtype=DT, attn_implementation="eager", load_image_gen=True,
                                                             image_gen_device="cuda:0")
m = m.to(device="cuda:0", dtype=DT).eval()
load_s = time.time() - t0
# The language model and connector are the text side, diffusion_loss the DiT and VAE.
precision = dict(text_encoder=c.dtype_name(m), transformer=c.attr_dtype(m, "diffusion_loss"),
                 vae=c.attr_dtype(getattr(m, "diffusion_loss", None), "vae"), attention="eager")

_, _, bucket = infer.resolve_t2i_size("text-to-image", None, W, H)
text = processor.apply_chat_template(infer._build_messages("text-to-image", c.PROMPT, None), add_generation_prompt=True)
inputs = processor(text=[text], images=None, videos=None, return_tensors="pt", image_gen_highres=bucket,
                   image_gen_aspect_ratio=(W / H if W != H else None), image_gen_ref_images=None,
                   image_gen_input_channels=profile.vae_input_channels)
ids = inputs["input_ids"][0].clone()
inputs = {k: v.to("cuda:0") for k, v in inputs.items() if k in ("input_ids", "attention_mask")}

# The second condition's input: the selected hidden states of the prompt,
# joined and masked (proj_directvlm is RMSNorm then Linear), as "states".
seen = {}
hook = m.proj_directvlm.register_forward_hook(lambda mod, a, out: seen.__setitem__("states", a[0].detach().float().cpu()))
# Every hidden state of the language model (embeddings, after each layer, the
# last after the final norm), the prompt's rows, as hs<i>.
_llm_fwd = m.model.forward


def llm_fwd(*a, **k):
    o = _llm_fwd(*a, **k)
    if getattr(o, "hidden_states", None) is not None and "hs" not in seen:
        seen["hs"] = [h[0].detach().float().cpu() for h in o.hidden_states]
    return o


m.model.forward = llm_fwd
t0 = time.time()
with torch.no_grad():
    c1, _, c2, _ = m.generate(**inputs, image_gen=True, image_gen_task="text-to-image", image_gen_only_extract_hidden_states=True)
c.sync()
enc_s = time.time() - t0
hook.remove()
m.model.forward = _llm_fwd
hs = {"hs%d" % i: h[:len(ids)].contiguous() for i, h in enumerate(seen.get("hs", []))}
print("conditions", tuple(c1[0].shape), tuple(c2[0].shape), f"{enc_s:.1f} s", flush=True)
peak_enc = torch.cuda.max_memory_allocated()

dl = m.diffusion_loss
got = {}
prep, dec = dl.pipelines.prepare_latents, dl.vae.decode


def prepare(*a, **k):
    want = prep(*a, **k)
    if want.numel() != noise.numel():
        raise SystemExit(f"the pipeline's latents are {tuple(want.shape)}, the noise {tuple(noise.shape)}")
    return noise.to(want.device, want.dtype).reshape(want.shape)


def decode(z, **k):
    got["z"] = z.detach().float().cpu()
    r = dec(z, **k)
    got["x"] = (r[0] if isinstance(r, tuple) else r.sample).detach().float().cpu()
    return r


dl.pipelines.prepare_latents, dl.vae.decode = prepare, decode
rec = c.Steps(getattr(dl.pipelines, "scheduler", None) or dl.noise_scheduler)
t0 = time.time()
with torch.no_grad():
    dl.sample(encoder_hidden_states=c1, directvlm_hidden_states=c2, steps=STEPS, cfg=1.0, height=H, width=W)
c.sync()
gen_s = time.time() - t0 + enc_s
rec.restore()
x = (got["z"] - SHIFT) * SCALE
x = x[:, :, 0] if x.dim() == 5 else x
im = got["x"]
im = ((im[:, :, 0] if im.dim() == 5 else im) / 2 + 0.5).clamp(0, 1)
print("steps recorded", len(rec.xs), "sigmas", dl.noise_scheduler.sigmas.tolist())
c.save(out_dir, {"noise": noise, "ids": ids, "cond1": c1[0], "cond2": c2[0], "states": seen["states"][0], "latents": x, "image": im, **hs},
       dict(model="ming_image", repo=repo, prompt=c.PROMPT, width=W, height=H, steps=STEPS, guidance=1.0, seed=c.SEED, bucket=bucket,
            load_s=load_s, generate_s=gen_s, encode_s=enc_s, peak_encode_gib=c.gib(peak_enc), precision=precision), rec, t0, peak_enc)
if c.text_f32():
    # The text side again at F32, the DiT and VAE freed first (the language
    # model is about 64 GB at F32): the conditions and every hidden state of
    # the prompt (<key>_f32), without autocast and with the rotary
    # frequencies computed again at F32 (the .to(bfloat16) above rounded
    # them).
    import contextlib
    try:
        m.diffusion_loss = None
        del dl, rec
        torch.cuda.empty_cache()
        m.float()
        for mod in m.modules():
            if hasattr(mod, "rope_init_fn") and hasattr(mod, "inv_freq"):
                inv, _ = mod.rope_init_fn(mod.config, mod.inv_freq.device)
                mod.inv_freq = inv.float().to(mod.inv_freq.device)
        torch.cuda.amp.autocast = lambda *a, **k: contextlib.nullcontext()
        seen.clear()
        hook = m.proj_directvlm.register_forward_hook(lambda mod, a, out: seen.__setitem__("states", a[0].detach().float().cpu()))
        m.model.forward = llm_fwd
        with torch.no_grad():
            f1, _, f2, _ = m.generate(**inputs, image_gen=True, image_gen_task="text-to-image", image_gen_only_extract_hidden_states=True)
        hook.remove()
        out = {"cond1_f32": f1[0].float().cpu(), "cond2_f32": f2[0].float().cpu(), "states_f32": seen["states"][0]}
        out.update({"hs%d_f32" % i: h[:len(ids)].contiguous() for i, h in enumerate(seen.get("hs", []))})
        c.save_extra(out_dir, out, dict(precision="f32", note="language model, connector and projections at F32, no autocast"))
    except Exception as e:  # noqa: BLE001
        c.text_f32_skipped(out_dir, "F32 text pass failed: %s" % e)
