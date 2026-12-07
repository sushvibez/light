#!/usr/bin/env python3
"""TwinFlow-Qwen-Image tiny reference (TwinFlow's own code, CPU, F32) for
diffusion/twinflow_test.go. Run where the TwinFlow repo is checked out:

    python ref_twinflow_tiny.py <TwinFlow checkout> <out_dir>

Builds a seeded tiny QwenImagePipeline - Qwen-Image-Edit-2509's tokenizer,
a tiny Qwen2.5-VL text encoder, TwinFlow's QwenImageTransformer2DModelWrapper
(time_text_embed_2) and a tiny AutoencoderKLQwenImage - saves it to
<out_dir>/model, reloads it with TwinFlow's QwenImage wrapper (F32, CPU) and
samples 128 x 96 with UnifiedSampler at the repo's 2-step and 4-step
configs. <out_dir>/ref.json holds per case the prompt ids, the prompt
states, the schedule and the final image; ref.safetensors the initial
noise, each step's fresh noise and each step's model output (unpacked).
"""
import json, os, shutil, sys
from functools import partial

import torch
from safetensors.torch import load_file, save_file

src, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
torch.Tensor.cuda = lambda self, *a, **k: self  # the wrapper moves noise to CUDA; stay on the CPU
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImagePipeline  # noqa: E402
from transformers import Qwen2Tokenizer, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration  # noqa: E402
from diffusers_patch.qwen_image.modeling_qwen_image import QwenImage  # noqa: E402
from diffusers_patch.qwen_image.transformer_qwenimage import QwenImageTransformer2DModelWrapper  # noqa: E402
import unified_sampler as us  # noqa: E402

md = os.path.join(out, "model")
repo = "Qwen/Qwen-Image-Edit-2509"
tok = Qwen2Tokenizer.from_pretrained(repo, subfolder="processor")
sched = FlowMatchEulerDiscreteScheduler.from_pretrained("inclusionAI/TwinFlow",
                                                        subfolder="TwinFlow-Qwen-Image-v1.0/TwinFlow-Qwen-Image/scheduler")
D, Z = 16, 4
torch.manual_seed(301)
te = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(
    text_config=dict(vocab_size=152064, hidden_size=D, intermediate_size=32, num_hidden_layers=2,
                     num_attention_heads=2, num_key_value_heads=1, rms_norm_eps=1e-6, max_position_embeddings=2048,
                     rope_theta=1000000.0, rope_scaling={"type": "default", "mrope_section": [2, 1, 1]}),
    vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=D, patch_size=14,
                       spatial_merge_size=2, temporal_patch_size=2, window_size=112, fullatt_block_indexes=[0]),
    image_token_id=151655, video_token_id=151656, vision_start_token_id=151652, vision_end_token_id=151653,
    tie_word_embeddings=True)).eval()
with torch.no_grad():
    for name, p in te.named_parameters():
        p.copy_(1 + 0.2 * torch.randn_like(p)) if "norm" in name or "ln_q" in name else p.normal_(0, 0.1)
tr = QwenImageTransformer2DModelWrapper(patch_size=2, in_channels=4 * Z, out_channels=Z, num_layers=2,
                                        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=D,
                                        axes_dims_rope=(4, 6, 6)).eval()
with torch.no_grad():
    for name, p in tr.named_parameters():
        p.copy_(1 + 0.2 * torch.randn_like(p)) if "norm" in name and p.dim() == 1 else p.normal_(0, 0.08)
torch.manual_seed(302)
vae = AutoencoderKLQwenImage(base_dim=4, z_dim=Z, dim_mult=[1, 2, 2, 2], num_res_blocks=1, attn_scales=[],
                             temperal_downsample=[False, True, True], latents_mean=(0.1 * torch.randn(Z)).tolist(),
                             latents_std=(1 + 0.2 * torch.rand(Z)).tolist()).eval()
with torch.no_grad():
    for name, p in vae.named_parameters():
        p.copy_(1 + 0.2 * torch.randn_like(p)) if "gamma" in name else p.normal_(0, 0.15)
pipe = QwenImagePipeline(scheduler=sched, vae=vae, text_encoder=te, tokenizer=tok, transformer=tr)
if os.path.exists(md):
    shutil.rmtree(md)
pipe.save_pretrained(md, safe_serialization=True)
idx = json.load(open(os.path.join(md, "model_index.json")))
idx["transformer"] = ["diffusers", "QwenImageTransformer2DModel"]
json.dump(idx, open(os.path.join(md, "model_index.json"), "w"), indent=2)
for f in os.listdir(os.path.join(md, "text_encoder")):  # BF16 weights: a smaller fixture
    if f.endswith(".safetensors"):
        f = os.path.join(md, "text_encoder", f)
        save_file({k: v.to(torch.bfloat16) for k, v in load_file(f).items()}, f, metadata={"format": "pt"})

model = QwenImage(md, aux_time_embed=True, text_dtype=torch.float32, imgs_dtype=torch.float32, device="cpu")
_enc = model.model.encode_prompt


def enc_mask(*a, **k):  # diffusers 0.36+ returns no mask for an unpadded prompt; TwinFlow wants one
    e, m = _enc(*a, **k)
    return e, (torch.ones(e.shape[:2], dtype=torch.long) if m is None else m)


model.model.encode_prompt = enc_mask
calls, draws = [], []
_fwd = model.transformer.transformer.forward


def spy(*a, **k):
    o = _fwd(*a, **k)
    calls.append({"t": k["timestep"].flatten()[0].item(), "tt": k["target_timestep"].flatten()[0].item(),
                  "txt": k["encoder_hidden_states"][0].detach().clone()})
    return o


model.transformer.transformer.forward = spy
_gen = model.transformer.forward
outs = []


def gen_spy(x_t, t, c, tt=None):
    o = _gen(x_t, t, c, tt)
    outs.append(o.detach().clone())
    return o


model.transformer.forward = gen_spy
_randn = torch.randn


def randn_rec(*a, **k):
    x = _randn(*a, **k)
    if "generator" not in k:
        draws.append(x.detach().clone())
    return x


us.torch.randn = randn_rec  # the sampler's fresh noise (torch is the same module object)
torch.randn = randn_rec
cases = {
    "two": dict(sampling_steps=2, stochast_ratio=1.0, extrapol_ratio=0.0, sampling_order=1,
                time_dist_ctrl=[1.0, 1.0, 1.0], rfba_gap_steps=[0.001, 0.6]),
    "four": dict(sampling_steps=4, stochast_ratio=1.0, extrapol_ratio=0.0, sampling_order=1,
                 time_dist_ctrl=[1.0, 1.0, 1.0], rfba_gap_steps=[0.001, 0.5]),
}
prompt = "a lighthouse on a cliff at dusk, a sign reading HELLO"
H, W, seed = 96, 128, 42
meta, tens = {}, {}
for name, cfg in cases.items():
    calls.clear(), draws.clear(), outs.clear()
    torch.manual_seed(seed)
    with torch.no_grad():
        img = model.sample([prompt], cfg_scale=0.0, seed=seed, height=H, width=W,
                           sampler=partial(us.UnifiedSampler().sampling_loop, **cfg))
    noise = _randn([1, Z, H // 8, W // 8], dtype=torch.float32, generator=torch.Generator("cpu").manual_seed(seed))
    ids = tok(pipe.prompt_template_encode.format(prompt))["input_ids"]
    meta[name] = {"prompt": prompt, "width": W, "height": H, "steps": cfg["sampling_steps"],
                  "gap": cfg["rfba_gap_steps"], "ids": ids, "times": [c["t"] for c in calls],
                  "targets": [c["tt"] for c in calls], "embeds_shape": list(calls[0]["txt"].shape)}
    tens[name + ".noise"] = noise.contiguous()
    tens[name + ".embeds"] = calls[0]["txt"].float().contiguous()
    tens[name + ".image"] = ((img[0] + 1) / 2).clamp(0, 1).float().contiguous()
    for i, d in enumerate(draws):
        tens["%s.draw%d" % (name, i)] = d.float().contiguous()
    for i, o in enumerate(outs):
        tens["%s.out%d" % (name, i)] = o.float().contiguous()
    print(name, "times", meta[name]["times"], "draws", len(draws), "image", tuple(img.shape), img.mean().item())
shutil.rmtree(os.path.join(md, "tokenizer"), ignore_errors=True)  # Light reads Edit-2509's tokenizer.json
json.dump(meta, open(os.path.join(out, "ref.json"), "w"))
save_file(tens, os.path.join(out, "ref.safetensors"))
print("ok")
