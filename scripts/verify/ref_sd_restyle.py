#!/usr/bin/env python3
"""Tiny references for the one-step restyle path (ROADMAP 1.4 item 5):
live LoRA mixes, the turbo / LCM samplers, SD 2.x, ControlNet img2img;
diffusers 0.42 + peft, CPU, F32. For models/sd_restyle_test.go.

    python -I scripts/verify/ref_sd_restyle.py <models/testdata> <diffusion/testdata/flux-tiny-pipe> <out.json>

Reads the tiny pipelines ref_sd_edit.py wrote (sd-tiny-pipe, sdxl-tiny-pipe)
and writes beside them:

  sd2-tiny-pipe/     an SD 2.x-style pipeline (as stabilityai/sd-turbo):
                     a GELU CLIP text encoder whose tokenizer pads with "!",
                     a UNet with linear projections and per-level head counts,
                     SD-Turbo's EulerDiscreteScheduler config ("trailing").
  sd-restyle-loras/  LoRAs with random factors:
                     sd_a   kohya (diffusers module names): every UNet linear and
                            convolution kohya trains (3x3 / 1x1 / stride-2 conv
                            adapters, as LCM-LoRA) + text encoder, with alphas;
                     sd_b   PEFT, saved by diffusers (lora_A / lora_B, alpha in
                            lora_adapter_metadata);
                     sdxl_a kohya (diffusers names) + both text encoders, and
                            sdxl_a_sgm: its UNet part under the SGM names of
                            kohya's SDXL trainer (input_blocks / middle_block /
                            output_blocks, in_layers / out_layers / emb_layers /
                            skip_connection / op), which Light must read as the
                            same adapter (diffusers 0.42 mis-maps them here);
                     every kohya file has one alpha (diffusers 0.42 drops
                     per-module alphas of attention keys);
                     sdxl_b PEFT for the SDXL UNet.
  sd-restyle-depth.png  a depth-like control image (the engine's depth map).

and records (48 x 32 frames):
  - the prompt embeddings and one UNet forward at several LoRA mixes
    (set_adapters(["a", "b"], adapter_weights=[wa, wb])), SD and SDXL;
  - pipeline runs with explicit initial and per-step noise:
    SD-Turbo-style Euler (1-step text-to-image, image-to-image at 0.5,
    v-prediction with CFG), SDXL-Turbo-style Euler ancestral (trailing)
    image-to-image, LCM (LCM-LoRA's scheduler) image-to-image with LoRAs and
    text-to-image, and the restyle path itself: ControlNet image-to-image
    (depth image) with two LoRAs at two mixes (a cross-fade), SD and SDXL.
"""
import json, os, shutil, sys
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
import diffusers.schedulers.scheduling_euler_ancestral_discrete as m_ea
import diffusers.schedulers.scheduling_lcm as m_lcm
import diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img as m_i2i
import diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_img2img as m_xi2i
import diffusers.pipelines.controlnet.pipeline_controlnet_img2img as m_ci2i
import diffusers.pipelines.controlnet.pipeline_controlnet_sd_xl_img2img as m_xci2i
from diffusers import (AutoencoderKL, ControlNetModel, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler,
                       LCMScheduler, StableDiffusionControlNetImg2ImgPipeline, StableDiffusionImg2ImgPipeline,
                       StableDiffusionPipeline, StableDiffusionXLControlNetImg2ImgPipeline,
                       StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline, UNet2DConditionModel)
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

td, flux_tiny, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
mode = lambda enc, generator=None, sample_mode="sample": enc.latent_dist.mode()
for mod in (m_i2i, m_xi2i, m_ci2i, m_xci2i):
    mod.retrieve_latents = mode

W, H, f = 48, 32, 2
prompt = "a neon city street at night"
r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
sd_dir, xd = os.path.join(td, "sd-tiny-pipe"), os.path.join(td, "sdxl-tiny-pipe")
sd2_dir, lora_dir = os.path.join(td, "sd2-tiny-pipe"), os.path.join(td, "sd-restyle-loras")
os.makedirs(lora_dir, exist_ok=True)
init = Image.open(os.path.join(td, "sd-edit-init.png")).convert("RGB")

# The engine's depth map: near (white) at the bottom, a box in front.
yy, xx = np.mgrid[0:H, 0:W]
d = (40 + 180 * yy / (H - 1)).astype(np.uint8)
d[6:20, 10:30] = 235
depth = Image.fromarray(np.stack([d, d, d], -1))
depth.save(os.path.join(td, "sd-restyle-depth.png"))


def randomize(m, s, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(s * torch.randn_like(p))
    return m


# ---- sd2-tiny-pipe (SD-Turbo layout) ----
if os.path.exists(sd2_dir):
    shutil.rmtree(sd2_dir)
tc = CLIPTextConfig.from_pretrained(os.path.join(flux_tiny, "text_encoder"))
assert tc.hidden_act == "gelu"
torch.manual_seed(71)
te2x = CLIPTextModel(tc).eval()
tok_sd2 = CLIPTokenizer.from_pretrained(os.path.join(flux_tiny, "tokenizer"), pad_token="!")
torch.manual_seed(72)
unet2 = randomize(UNet2DConditionModel(
    sample_size=16, in_channels=4, out_channels=4, block_out_channels=(32, 64), layers_per_block=1,
    norm_num_groups=32, down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=32, attention_head_dim=[2, 4],
    use_linear_projection=True).eval(), 0.02, 73)
vae2 = AutoencoderKL.from_pretrained(sd_dir, subfolder="vae").eval()
turbo_cfg = dict(beta_end=0.012, beta_schedule="scaled_linear", beta_start=0.00085, clip_sample=False,
                 interpolation_type="linear", num_train_timesteps=1000, prediction_type="epsilon",
                 set_alpha_to_one=False, sigma_max=None, sigma_min=None, skip_prk_steps=True, steps_offset=1,
                 timestep_spacing="trailing", timestep_type="discrete", trained_betas=None, use_karras_sigmas=False)
StableDiffusionPipeline(vae=vae2, text_encoder=te2x, tokenizer=tok_sd2, unet=unet2,
                        scheduler=EulerDiscreteScheduler.from_config(turbo_cfg), safety_checker=None, feature_extractor=None,
                        requires_safety_checker=False).save_pretrained(sd2_dir, safe_serialization=True)
tdir = os.path.join(sd2_dir, "tokenizer")
for fn in ("vocab.json", "merges.txt"):
    shutil.copy(os.path.join(flux_tiny, "tokenizer", fn), tdir)


# ---- LoRAs ----
def kohya_lora(model, prefix, names, rank, seed, name_map=None):
    """kohya factors for the named Linear / Conv2d modules of model."""
    g = torch.Generator().manual_seed(seed)
    sd = {}
    mods = dict(model.named_modules())
    for i, n in enumerate(names):
        m = mods[n]
        if isinstance(m, torch.nn.Conv2d):
            down = torch.randn(rank, m.in_channels, *m.kernel_size, generator=g) * 0.2
            up = torch.randn(m.out_channels, rank, 1, 1, generator=g) * 0.2
        else:
            down = torch.randn(rank, m.in_features, generator=g) * 0.2
            up = torch.randn(m.out_features, rank, generator=g) * 0.2
        k = prefix + (name_map(n) if name_map else n).replace(".", "_")
        sd[k + ".lora_down.weight"] = down.contiguous()
        sd[k + ".lora_up.weight"] = up.contiguous()
        # One alpha per file (scale 0.5): diffusers 0.42 drops per-module
        # alphas of kohya attention keys that differ from the most common one.
        sd[k + ".alpha"] = torch.tensor(rank * 0.5)
    return sd


def unet_kohya_names(unet):
    out = []
    for n, m in unet.named_modules():
        if not isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
            continue
        if n.startswith(("conv_in", "conv_out", "time_embedding", "add_embedding")):
            continue
        out.append(n)
    return out


def te_names(te, layers):
    """The text encoder's linears (module names with or without transformers
    v4's "text_model." prefix)."""
    pre = "text_model." if "text_model.encoder.layers.0.mlp.fc1" in dict(te.named_modules()) else ""
    out = []
    for i in range(layers):
        for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
            out.append(f"{pre}encoder.layers.{i}.{p}")
    return out


te_key = lambda n: n if n.startswith("text_model.") else "text_model." + n  # kohya's names keep the prefix


def sgm_name(unet, layers):
    """diffusers UNet module name → the SGM / LDM name kohya's SDXL trainer writes."""
    m = {}
    k = 1
    for i, b in enumerate(unet.down_blocks):
        for j in range(len(b.resnets)):
            m[f"down_blocks.{i}.resnets.{j}."] = f"input_blocks.{k}.0."
            if getattr(b, "attentions", None):
                m[f"down_blocks.{i}.attentions.{j}."] = f"input_blocks.{k}.1."
            k += 1
        if b.downsamplers:
            m[f"down_blocks.{i}.downsamplers.0.conv"] = f"input_blocks.{k}.0.op"
            k += 1
    m["mid_block.resnets.0."] = "middle_block.0."
    m["mid_block.attentions.0."] = "middle_block.1."
    m["mid_block.resnets.1."] = "middle_block.2."
    k = 0
    for i, b in enumerate(unet.up_blocks):
        att = bool(getattr(b, "attentions", None))
        for j in range(len(b.resnets)):
            m[f"up_blocks.{i}.resnets.{j}."] = f"output_blocks.{k}.0."
            if att:
                m[f"up_blocks.{i}.attentions.{j}."] = f"output_blocks.{k}.1."
            if j == len(b.resnets) - 1 and b.upsamplers:
                m[f"up_blocks.{i}.upsamplers.0.conv"] = f"output_blocks.{k}.{2 if att else 1}.conv"
            k += 1
    inner = {"conv1": "in_layers.2", "conv2": "out_layers.3", "time_emb_proj": "emb_layers.1",
             "conv_shortcut": "skip_connection"}

    def f(n):
        for a, b in sorted(m.items(), key=lambda kv: -len(kv[0])):
            if n.startswith(a):
                rest = n[len(a):]
                if rest in inner:
                    rest = inner[rest]
                return b + rest
        raise KeyError(n)
    return f


def peft_lora(unet, targets, rank, alpha, seed, path, cls):
    u = UNet2DConditionModel.from_config(unet.config)
    u.load_state_dict(unet.state_dict())
    cfg = LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets, init_lora_weights=False)
    u.add_adapter(cfg)
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in u.named_parameters():
            if "lora_" in n:
                p.copy_(torch.randn_like(p) * 0.2)
    sd = get_peft_model_state_dict(u)
    meta = {"r": rank, "lora_alpha": alpha, "target_modules": targets}
    cls.save_lora_weights(lora_dir, unet_lora_layers=sd, weight_name=os.path.basename(path),
                          unet_lora_adapter_metadata=meta)


sdp = StableDiffusionPipeline.from_pretrained(sd_dir, safety_checker=None, requires_safety_checker=False)
sd_a = kohya_lora(sdp.unet, "lora_unet_", unet_kohya_names(sdp.unet), 4, 81)
sd_a.update(kohya_lora(sdp.text_encoder, "lora_te_", te_names(sdp.text_encoder, sdp.text_encoder.config.num_hidden_layers), 4, 82, te_key))
save_file(sd_a, os.path.join(lora_dir, "sd_a.safetensors"))
peft_lora(sdp.unet, ["to_q", "to_v", "to_out.0", "ff.net.2", "conv1", "conv_shortcut", "proj_out", "time_emb_proj"],
          4, 6, 83, os.path.join(lora_dir, "sd_b.safetensors"), StableDiffusionPipeline)
xp = StableDiffusionXLPipeline.from_pretrained(xd)
xl = xp.unet.config.layers_per_block
xa = kohya_lora(xp.unet, "lora_unet_", unet_kohya_names(xp.unet), 4, 84)
# The same factors under the SGM names of kohya's SDXL trainer (diffusers 0.42
# mis-maps these for this tiny UNet; Light checks it reads them as sdxl_a).
save_file(kohya_lora(xp.unet, "lora_unet_", unet_kohya_names(xp.unet), 4, 84, sgm_name(xp.unet, xl)),
          os.path.join(lora_dir, "sdxl_a_sgm.safetensors"))
xa.update(kohya_lora(xp.text_encoder, "lora_te1_", te_names(xp.text_encoder, xp.text_encoder.config.num_hidden_layers), 4, 85, te_key))
xa.update(kohya_lora(xp.text_encoder_2, "lora_te2_", te_names(xp.text_encoder_2, xp.text_encoder_2.config.num_hidden_layers), 4, 86, te_key))
save_file(xa, os.path.join(lora_dir, "sdxl_a.safetensors"))
peft_lora(xp.unet, ["to_k", "to_out.0", "ff.net.0.proj", "conv2", "proj_in"], 4, 2, 87,
          os.path.join(lora_dir, "sdxl_b.safetensors"), StableDiffusionXLPipeline)
del sdp, xp

out = {"width": W, "height": H, "prompt": prompt}

# ---- noise ----
step_noise = []  # this run's per-step draws, in order


def draw(shape, generator=None, device=None, dtype=None, layout=None):
    z = torch.randn(shape, generator=gen_step)
    step_noise.append(z)
    return z.to(dtype or torch.float32)


m_ea.randn_tensor = draw
m_lcm.randn_tensor = draw
gen_step = torch.Generator()


def run(name, pipe, seed, t2i=False, **kw):
    """Run pipe with the noise of seed (initial) and seed + 1000 (per step)."""
    global step_noise, gen_step
    torch.manual_seed(seed)
    n = torch.randn(1, 4, H // f, W // f)
    step_noise, gen_step = [], torch.Generator().manual_seed(seed + 1000)
    mod = sys.modules[type(pipe).__module__]
    orig = getattr(mod, "randn_tensor", None)
    if t2i:
        kw["latents"] = n.clone()
    else:
        mod.randn_tensor = lambda shape, generator=None, device=None, dtype=None, layout=None: n.clone()
    try:
        with torch.no_grad():
            img = pipe(prompt=prompt, height=H, width=W, output_type="pt", **kw).images
    finally:
        if orig is not None:
            mod.randn_tensor = orig
    print(name, type(pipe).__name__, type(pipe.scheduler).__name__, len(step_noise), "step noises",
          tuple(img.shape), "mean", round(img.mean().item(), 5))
    return {"noise": r(n), "step_noise": [r(z) for z in step_noise], "image": r(img)}


def comps(d, xl):
    p = (StableDiffusionXLPipeline if xl else StableDiffusionPipeline).from_pretrained(d)
    c = dict(p.components)
    if not xl:
        c.update(safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    c.pop("image_encoder", None)
    return c


def load_lora(p, fn, name, xl):
    """p.load_lora_weights(lora_dir, weight_name=fn, adapter_name=name), with
    the text encoder keys renamed for transformers v5's CLIPTextModel (no
    "text_model." level; diffusers' kohya converter writes it, and then
    finds no text encoder keys)."""
    sd, alphas, meta = p.lora_state_dict(lora_dir, weight_name=fn, return_lora_metadata=True)
    for prefix, te in (("text_encoder", p.text_encoder), ("text_encoder_2", getattr(p, "text_encoder_2", None))):
        if te is not None and "encoder.layers.0.mlp.fc1" in dict(te.named_modules()):
            fix = lambda k: k.replace(prefix + ".text_model.", prefix + ".")
            sd = {fix(k): v for k, v in sd.items()}
            alphas = {fix(k): v for k, v in alphas.items()} if alphas else alphas
    p.load_lora_into_unet(sd, network_alphas=alphas, unet=p.unet, adapter_name=name, metadata=meta, _pipeline=p)
    for prefix, te in (("text_encoder", p.text_encoder), ("text_encoder_2", getattr(p, "text_encoder_2", None))):
        if te is not None and any(k.startswith(prefix + ".") for k in sd):
            p.load_lora_into_text_encoder(sd, network_alphas=alphas, text_encoder=te, prefix=prefix,
                                          adapter_name=name, metadata=meta, _pipeline=p)


def with_loras(c, xl, names):
    """Load the LoRAs (adapter names a, b) into the components' UNet / text encoders."""
    base = (StableDiffusionXLPipeline if xl else StableDiffusionPipeline)(**{
        k: v for k, v in c.items() if k not in ("controlnet",)})
    for an, fn in zip(("a", "b"), names):
        load_lora(base, fn, an, xl)
    te_ad = [n for n, _ in base.text_encoder.named_modules() if n.endswith("lora_A.a")]
    assert te_ad, "text encoder LoRA not loaded"
    return base


# ---- LoRA mixes: prompt embeddings + one UNet forward ----
mixes = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.4], [0.3, -0.5], [0.0, 0.0]]
for key, d, xl, files in (("sd", sd_dir, False, ("sd_a.safetensors", "sd_b.safetensors")),
                          ("sdxl", xd, True, ("sdxl_a.safetensors", "sdxl_b.safetensors"))):
    c = comps(d, xl)
    p = with_loras(c, xl, files)
    torch.manual_seed(91)
    lat = torch.randn(1, 4, H // f, W // f)
    t = 601
    rec = {"t": t, "latent": r(lat), "mixes": []}
    for wa, wb in mixes:
        p.set_adapters(["a", "b"], adapter_weights=[wa, wb])
        with torch.no_grad():
            if xl:
                pe, _, pooled, _ = p.encode_prompt(prompt, device="cpu", num_images_per_prompt=1,
                                                   do_classifier_free_guidance=False)
                ids = torch.tensor([[H, W, 0, 0, H, W]], dtype=torch.float32)
                eps = p.unet(lat, t, encoder_hidden_states=pe,
                             added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}).sample
                rec["mixes"].append({"w": [wa, wb], "ctx": r(pe), "pooled": r(pooled), "eps": r(eps)})
            else:
                pe, _ = p.encode_prompt(prompt, "cpu", 1, False)
                eps = p.unet(lat, t, encoder_hidden_states=pe).sample
                rec["mixes"].append({"w": [wa, wb], "ctx": r(pe), "eps": r(eps)})
        print(key, "mix", wa, wb, "eps mean", round(eps.mean().item(), 6))
    out[key + "_lora"] = rec

# ---- samplers and the restyle path ----
runs = {}
# SD-Turbo layout (sd2-tiny: its own Euler "trailing" config).
c2 = comps(sd2_dir, False)
runs["sd2_t2i"] = run("sd2_t2i", StableDiffusionPipeline(**c2), 101, t2i=True, num_inference_steps=1, guidance_scale=0.0)
runs["sd2_i2i"] = run("sd2_i2i", StableDiffusionImg2ImgPipeline(**c2), 102, image=init, strength=0.5,
                      num_inference_steps=4, guidance_scale=0.0)
cv = dict(c2, scheduler=EulerDiscreteScheduler.from_config(c2["scheduler"].config, prediction_type="v_prediction"))
runs["sd2_vpred_i2i"] = run("sd2_vpred_i2i", StableDiffusionImg2ImgPipeline(**cv), 103, image=init, strength=0.75,
                            num_inference_steps=4, guidance_scale=3.0, negative_prompt="blurry")
# SDXL-Turbo's sampler (Euler ancestral, trailing) on sd-tiny and sdxl-tiny.
c1 = comps(sd_dir, False)
ea = lambda c: EulerAncestralDiscreteScheduler.from_config(c["scheduler"].config, timestep_spacing="trailing")
runs["sd_ea_t2i"] = run("sd_ea_t2i", StableDiffusionPipeline(**dict(c1, scheduler=ea(c1))), 104, t2i=True,
                        num_inference_steps=1, guidance_scale=0.0)
cx = comps(xd, True)
runs["sdxl_ea_i2i"] = run("sdxl_ea_i2i", StableDiffusionXLImg2ImgPipeline(**dict(cx, scheduler=ea(cx))), 105,
                          image=init, strength=0.5, num_inference_steps=4, guidance_scale=0.0)
# LCM (LCM-LoRA's scheduler): SD image-to-image with both LoRAs, SDXL text-to-image.
lc = lambda c: LCMScheduler.from_config(c["scheduler"].config)
c1 = comps(sd_dir, False)
p = with_loras(c1, False, ("sd_a.safetensors", "sd_b.safetensors"))
p.set_adapters(["a", "b"], adapter_weights=[0.7, 0.5])
runs["sd_lcm_i2i_lora"] = run("sd_lcm_i2i_lora", StableDiffusionImg2ImgPipeline(**dict(p.components, scheduler=lc(c1))),
                              106, image=init, strength=0.5, num_inference_steps=4, guidance_scale=1.0)
cx = comps(xd, True)
runs["sdxl_lcm_t2i"] = run("sdxl_lcm_t2i", StableDiffusionXLPipeline(**dict(cx, scheduler=lc(cx))), 107, t2i=True,
                           num_inference_steps=4, guidance_scale=1.0)
# The restyle path: ControlNet (the depth image) image-to-image, turbo
# sampler, two LoRAs cross-faded.
for key, d, xl, files, cls, seed in (
        ("sd", sd_dir, False, ("sd_a.safetensors", "sd_b.safetensors"), StableDiffusionControlNetImg2ImgPipeline, 110),
        ("sdxl", xd, True, ("sdxl_a.safetensors", "sdxl_b.safetensors"), StableDiffusionXLControlNetImg2ImgPipeline, 120)):
    c = comps(d, xl)
    cn = ControlNetModel.from_pretrained(d, subfolder="controlnet").eval()
    p = with_loras(c, xl, files)
    pc = dict(p.components, controlnet=cn, scheduler=ea(c))
    pc.pop("image_encoder", None)
    if not xl:
        pc.pop("safety_checker", None)
        pc.update(safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe = cls(**pc)
    for i, (wa, wb) in enumerate(([0.8, 0.2], [0.2, 0.8])):
        p.set_adapters(["a", "b"], adapter_weights=[wa, wb])
        rr = run(f"{key}_restyle_{i}", pipe, seed + i, image=init, control_image=depth, strength=0.5,
                 num_inference_steps=4, guidance_scale=0.0, controlnet_conditioning_scale=0.8)
        rr["w"] = [wa, wb]
        runs[f"{key}_restyle_{i}"] = rr
out["runs"] = runs
json.dump(out, open(out_json, "w"))
print("wrote", out_json)
