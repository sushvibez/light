#!/usr/bin/env python3
"""Real-weight end-to-end reference of Z-Image-Turbo, FLUX.2 klein 4B or
FLUX.1 (schnell / dev; diffusers, BF16 on CUDA with CPU offload) for
diffusion's *RealCUDA tests.
    .venv/bin/python scripts/verify/ref_real_pipe.py zimage|klein|klein-f32|flux2dev|schnell|flux1dev|fill|flux1ip <out.json> [size] [steps]
flux1ip is FLUX.1-dev with XLabs' IP-Adapter v2 and true CFG (see its branch).
klein-f32 is klein at F32 compute from the BF16 weights, as Light runs it
without Mixed16: every weight stays BF16 on the card and widens to F32
around its layer's forward (the 14.6 GB of true F32 weights do not fit a
16 GB card), the VAE is F32, latents and prompt embeddings stay F32.
Both klein modes load the encoder, encode, free it, then load the
transformer (7.4 GB of host memory at a time), refuse to start below
12 GB available, and print the time per step.
flux2dev (FLUX.2-dev: 32B transformer + Mistral-3 24B encoder, 112 GB) needs
an 80 GB card with model CPU offload (an H100 on Colab).
FLUX.1's 12B transformer exceeds a 16 GB card, so it runs with sequential
CPU offload (each module uploaded for its forward); the weights stay
memory-mapped on the host.
Runs the cached pipeline on a fixed prompt with seeded initial noise, which
it captures by patching the pipeline module's randn_tensor (so the JSON
carries the exact latents and their shape, as the tiny references do), and
writes the prompt, size, steps, guidance, latents and the final image
(float, (3, H, W) in [0, 1]) to <out.json>. Light runs the same latents on
the GPU and compares.
"""
import json, sys, time
import torch

which, out_json = sys.argv[1], sys.argv[2]
size = int(sys.argv[3]) if len(sys.argv) > 3 else 512
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 4
prompt = "a watercolour painting of a red lighthouse on a rocky shore at dawn, soft light"
# REF_PROMPT overrides the prompt; klein only: REF_IMAGE is a reference image
# to edit; klein and zimage: REF_LORA a LoRA file loaded with load_lora_weights (unfused) at
# REF_LORA_SCALE (default 1).
import os
prompt = os.environ.get("REF_PROMPT") or prompt
torch.manual_seed(7)
gen = torch.Generator("cpu").manual_seed(7)
captured = {}

def patched_randn(shape, generator=None, device=None, dtype=None, layout=None):
    if "latents" not in captured:
        captured["latents"] = torch.randn(shape, generator=gen, dtype=torch.float32)
    return captured["latents"].to(device=device, dtype=dtype)

if which == "zimage":
    from diffusers import ZImagePipeline
    import diffusers.pipelines.z_image.pipeline_z_image as m
    repo, guidance = "Tongyi-MAI/Z-Image-Turbo", 0.0
    pipe = ZImagePipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    m.randn_tensor = patched_randn
    if os.environ.get("REF_LORA"):  # as klein's: unfused, at REF_LORA_SCALE
        pipe.load_lora_weights(os.environ["REF_LORA"], adapter_name="lora")
        pipe.set_adapters(["lora"], [float(os.environ.get("REF_LORA_SCALE", "1"))])
        print("LoRA", os.environ["REF_LORA"], "at", os.environ.get("REF_LORA_SCALE", "1"))
    pipe.enable_model_cpu_offload()
    times = []
    def on_step(p, i, t, kw):
        torch.cuda.synchronize()
        times.append(time.perf_counter())
        return {}
    torch.cuda.reset_peak_memory_stats()
    img = pipe(prompt=prompt, height=size, width=size, num_inference_steps=steps, guidance_scale=guidance, output_type="pt",
               callback_on_step_end=on_step).images
    st = [b - a for a, b in zip(times[:-1], times[1:])]
    print("zimage: %.3f s per step (after the first), peak allocated %.2f GiB" % (sum(st) / max(len(st), 1), torch.cuda.max_memory_allocated() / 2**30))
    extra = {"step_s": torch.tensor(st)}
elif which in ("klein", "klein-f32"):
    # One model in host memory at a time: the encoder and the transformer
    # are 7.4 GB each, and holding both took the host down (2026-11-24).
    import gc
    from diffusers import Flux2KleinPipeline
    from diffusers.hooks import apply_layerwise_casting
    import diffusers.pipelines.flux2.pipeline_flux2_klein as m
    repo, guidance = "black-forest-labs/FLUX.2-klein-4B", 0.0
    bf, f32 = torch.bfloat16, torch.float32
    wide = which == "klein-f32"

    def host_room(gb):
        avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20
        if avail < gb:
            sys.exit("host has %.1f GB available, this step needs %d GB: not starting" % (avail, gb))

    def f32_compute(model):
        """BF16 weights on the card, each widened to F32 around its layer's
        forward; what has no such hook (norm scales, bare parameters) widens once."""
        apply_layerwise_casting(model, storage_dtype=bf, compute_dtype=f32, skip_modules_pattern=())
        for mod in model.modules():
            reg = getattr(mod, "_diffusers_hook", None)
            if reg is not None and reg.get_hook("layerwise_casting") is not None:
                continue
            for store in (mod._parameters, mod._buffers):
                for t in store.values():
                    if t is not None and t.dtype == bf:
                        t.data = t.data.to(f32)

    host_room(12)
    enc = Flux2KleinPipeline.from_pretrained(repo, transformer=None, vae=None, torch_dtype=bf)
    if wide:
        f32_compute(enc.text_encoder)
        embed = enc._get_qwen3_prompt_embeds  # it rounds to the encoder's stored dtype otherwise
        enc._get_qwen3_prompt_embeds = lambda **kw: embed(**{**kw, "dtype": f32})
    enc.to("cuda")
    with torch.no_grad():
        prompt_embeds, _ = enc.encode_prompt(prompt, device="cuda")
    del enc
    gc.collect()
    torch.cuda.empty_cache()

    host_room(12)
    pipe = Flux2KleinPipeline.from_pretrained(repo, text_encoder=None, tokenizer=None, torch_dtype=bf)
    m.randn_tensor = patched_randn
    if wide:
        f32_compute(pipe.transformer)
        pipe.vae.to(f32)
    if os.environ.get("REF_LORA"):
        pipe.load_lora_weights(os.environ["REF_LORA"], adapter_name="lora")
        pipe.set_adapters(["lora"], [float(os.environ.get("REF_LORA_SCALE", "1"))])
        print("LoRA", os.environ["REF_LORA"], "at", os.environ.get("REF_LORA_SCALE", "1"))
    kw = {}
    if os.environ.get("REF_IMAGE"):
        from PIL import Image
        kw["image"] = Image.open(os.environ["REF_IMAGE"]).convert("RGB")
    pipe.to("cuda")
    marks = []
    def on_step(p, i, t, kw):
        torch.cuda.synchronize()
        marks.append(time.time())
        return {}
    img = pipe(prompt_embeds=prompt_embeds, height=size, width=size, num_inference_steps=steps, output_type="pt",
               callback_on_step_end=on_step, **kw).images
    if len(marks) > 1:
        print("per step: %.2f s (mean of the steps after the first), embeds %s, transformer %s" % (
            (marks[-1] - marks[0]) / (len(marks) - 1), prompt_embeds.dtype, pipe.transformer.dtype))
    print("peak card memory: %.1f GB" % (torch.cuda.max_memory_allocated() / 2**30))
elif which == "flux2dev":
    from diffusers import Flux2Pipeline
    import diffusers.pipelines.flux2.pipeline_flux2 as m
    repo, guidance = "black-forest-labs/FLUX.2-dev", 4.0
    pipe = Flux2Pipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    m.randn_tensor = patched_randn
    pipe.enable_sequential_cpu_offload()  # the 64 GB transformer exceeds a 40 GB card
    img = pipe(prompt=prompt, height=size, width=size, num_inference_steps=steps, guidance_scale=guidance, output_type="pt").images
elif which in ("schnell", "flux1dev"):
    from diffusers import FluxPipeline
    import diffusers.pipelines.flux.pipeline_flux as m
    repo = "black-forest-labs/FLUX.1-schnell" if which == "schnell" else "black-forest-labs/FLUX.1-dev"
    guidance = 0.0 if which == "schnell" else 3.5
    pipe = FluxPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    m.randn_tensor = patched_randn
    pipe.enable_sequential_cpu_offload()
    seq = 256 if which == "schnell" else 512
    # Intermediates for the Go test: text conditioning and the latents after
    # the first step, so a mismatch can be placed.
    extra = {}
    def on_step(p, i, t, kw):
        if i == 0:
            extra["latents_step0"] = kw["latents"].float().cpu()
        return {}
    with torch.no_grad():
        pe, pooled, _ = pipe.encode_prompt(prompt, None, max_sequence_length=seq)
    extra["prompt_embeds"], extra["pooled"] = pe.float().cpu(), pooled.float().cpu()
    img = pipe(prompt=prompt, height=size, width=size, num_inference_steps=steps, guidance_scale=guidance,
               max_sequence_length=seq, output_type="pt", callback_on_step_end=on_step,
               callback_on_step_end_tensor_inputs=["latents"]).images
    extra["sigmas"] = pipe.scheduler.sigmas.float().cpu()
elif which == "fill":
    # FLUX.1 Fill [dev] (gated; HF_TOKEN): inpaint a drawn scene (written
    # beside out.json, so Light reads the same pixels) inside a rectangle.
    # On an 80 GB card the whole BF16 pipeline sits on the GPU (step times
    # comparable with Light's); FILL_OFFLOAD=1 uses model CPU offload, FILL_OFFLOAD=group
    # block-level group offload of the transformer (a 24 GB card).
    import os
    from PIL import Image, ImageDraw
    from diffusers import FluxFillPipeline
    import diffusers.pipelines.flux.pipeline_flux_fill as m
    repo, guidance, seq = "black-forest-labs/FLUX.1-Fill-dev", 30.0, 512
    prompt = "a small wooden sailboat with a white sail on the sea"
    d = os.path.dirname(os.path.abspath(out_json))
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    sky = torch.stack([90 + xx * 120 // size, 140 + yy * 80 // size, 230 - yy * 60 // size], -1)
    sky[size * 2 // 3:] = torch.tensor([20, 70, 140])
    init = Image.fromarray(sky.to(torch.uint8).numpy())
    ImageDraw.Draw(init).ellipse((size * 5 // 8, size // 10, size * 3 // 4, size // 4), fill=(250, 220, 80))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rectangle((size // 4, size // 3, size * 5 // 8, size * 7 // 8), fill=255)
    init.save(os.path.join(d, "fill_init.png"))
    mask.save(os.path.join(d, "fill_mask.png"))
    m.retrieve_latents = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
    m.randn_tensor = patched_randn
    pipe = FluxFillPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    if os.environ.get("FILL_OFFLOAD") == "group":
        # A 24 GB card (an L4): the 23.8 GB transformer streams its blocks
        # on a CUDA stream, the rest sits on the GPU.
        pipe.transformer.enable_group_offload(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                                              offload_type="block_level", num_blocks_per_group=1, use_stream=True,
                                              low_cpu_mem_usage=True)
        for c in (pipe.text_encoder, pipe.text_encoder_2, pipe.vae):
            c.to("cuda")
    elif os.environ.get("FILL_OFFLOAD"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    times = []
    def on_step(p, i, t, kw):
        torch.cuda.synchronize()
        times.append(time.perf_counter())
        return {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    img = pipe(prompt=prompt, image=init, mask_image=mask, height=size, width=size, num_inference_steps=steps,
               guidance_scale=guidance, max_sequence_length=seq, output_type="pt", callback_on_step_end=on_step).images
    st = [b - a for a, b in zip([t0] + times[:-1], times)]
    print("fill: total %.1f s, step times %s" % (time.perf_counter() - t0, [round(x, 3) for x in st]))
    extra = {"step_s": torch.tensor(st)}
elif which == "flux1ip":
    # FLUX.1-dev + XLabs-AI/flux-ip-adapter-v2 (openai/clip-vit-large-patch14
    # encoder) with true CFG on an empty negative prompt (its pass gets a
    # black image's tokens): a drawn image prompt (ip_image.png beside
    # out.json) at IP_SCALE (0.8), TRUE_CFG (4). The 23.8 GB transformer
    # streams its blocks (group offload) on a 24 GB card unless FLUX_RESIDENT=1.
    from PIL import Image, ImageDraw
    from diffusers import FluxPipeline
    import diffusers.pipelines.flux.pipeline_flux as m
    repo, guidance, seq = "black-forest-labs/FLUX.1-dev", 3.5, 512
    prompt = os.environ.get("REF_PROMPT") or "a lighthouse at the edge of the sea, oil painting"
    ip_scale, true_cfg = float(os.environ.get("IP_SCALE", "0.8")), float(os.environ.get("TRUE_CFG", "4"))
    im = Image.new("RGB", (512, 512))
    dr = ImageDraw.Draw(im)
    for y in range(512):
        dr.line([(0, y), (511, y)], fill=(255, 120 + y // 6, 60 + y // 8) if y < 330 else (30, 60, 110 + (y - 330) // 4))
    dr.ellipse((330, 230, 430, 330), fill=(255, 220, 120))
    dr.polygon([(220, 420), (250, 140), (290, 140), (320, 420)], fill=(240, 240, 240))
    for y0 in (180, 260, 340):
        dr.polygon([(250 - (y0 - 140) // 9, y0), (290 + (y0 - 140) // 9, y0), (296 + (y0 - 140) // 9, y0 + 35),
                    (244 - (y0 - 140) // 9, y0 + 35)], fill=(200, 30, 30))
    dr.polygon([(150, 512), (210, 400), (330, 400), (390, 512)], fill=(70, 60, 50))
    im.save(os.path.join(os.path.dirname(os.path.abspath(out_json)), "ip_image.png"))
    pipe = FluxPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    m.randn_tensor = patched_randn
    pipe.load_ip_adapter("XLabs-AI/flux-ip-adapter-v2", weight_name="ip_adapter.safetensors",
                         image_encoder_pretrained_model_name_or_path="openai/clip-vit-large-patch14")
    pipe.set_ip_adapter_scale(ip_scale)
    if os.environ.get("FLUX_RESIDENT"):
        pipe.to("cuda")
    else:
        pipe.transformer.enable_group_offload(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                                              offload_type="block_level", num_blocks_per_group=1, use_stream=True,
                                              low_cpu_mem_usage=True)
        for c in (pipe.text_encoder, pipe.text_encoder_2, pipe.vae, pipe.image_encoder):
            c.to("cuda")
    times = []
    def on_step(p, i, t, kw):
        torch.cuda.synchronize()
        times.append(time.perf_counter())
        return {}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    img = pipe(prompt=prompt, negative_prompt="", true_cfg_scale=true_cfg, ip_adapter_image=im, height=size, width=size,
               num_inference_steps=steps, guidance_scale=guidance, max_sequence_length=seq, output_type="pt",
               callback_on_step_end=on_step).images
    st = [b - a for a, b in zip([t0] + times[:-1], times)]
    print("flux1ip: total %.1f s, step times %s, peak allocated %.2f GiB" % (
        time.perf_counter() - t0, [round(x, 3) for x in st], torch.cuda.max_memory_allocated() / 2**30))
    extra = {"step_s": torch.tensor(st), "ip_scale": torch.tensor([ip_scale]), "true_cfg": torch.tensor([true_cfg])}
else:
    sys.exit("zimage, klein, klein-f32, flux2dev, schnell, flux1dev, fill or flux1ip")

lat = captured["latents"]
img = img[0].float().clamp(0, 1).cpu()
out = {"repo": repo, "prompt": prompt, "height": size, "width": size, "steps": steps, "guidance": guidance,
       "latents": lat.flatten().tolist(), "latents_shape": list(lat.shape),
       "image": img.flatten().tolist(), "image_shape": list(img.shape)}
for k, v in globals().get("extra", {}).items():
    out[k], out[k + "_shape"] = v.flatten().tolist(), list(v.shape)
json.dump(out, open(out_json, "w"))
print("wrote", out_json, "latents", list(lat.shape), "image", list(img.shape))
