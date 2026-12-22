"""Tiny-weight PAN 2 reference (IFM/PAN2) for models/pan2_test.go and
diffusion/pan2_test.go.

    python -I scripts/verify/ref_pan2.py <transformer_pan2.py> <out dir>

<transformer_pan2.py> is diffusers' (main) src/diffusers/models/transformers/
transformer_pan2.py, loaded into the installed diffusers until a release
has it. Writes to <out dir>:
  transformer/    a seeded tiny PAN2Transformer3DModel (F32), every
                  parameter randomised (the release zero-initialises some)
  text_encoder/   a seeded tiny Qwen3_5TextModel (no LM head)
  x, ctx, out     one forward at t = 637.5
  noise, cond, pos, neg, latents
                  three guided Euler steps as PAN2's denoise loop runs them
                  (FlowMatchEulerDiscreteScheduler, shift 9, sigmas
                  linspace(1, 0, 4)[:-1], guidance 2.5, latent frame 0
                  conditional as image-to-video)
  ids, hidden     the text model's hidden_states[-3] on ids, from `crop`
  case.json       t, crop, the template text and ids of a prompt with
                  IFM/PAN2's own tokenizer (from the HF cache)
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch

src, out = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("diffusers.models.transformers.transformer_pan2", src)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402
from transformers import AutoTokenizer, Qwen3_5TextConfig, Qwen3_5TextModel  # noqa: E402

os.makedirs(out, exist_ok=True)
save = lambda name, a: np.save(os.path.join(out, name + ".npy"), np.ascontiguousarray(a, dtype=np.float32))

torch.manual_seed(0)
C = 4
tr = mod.PAN2Transformer3DModel(
    patch_size=(1, 2, 2), in_channels=2 * C + 1, out_channels=C, num_attention_heads=2, attention_head_dim=16,
    num_layers=2, num_refiner_layers=2, mlp_ratio=8.0, context_mlp_ratio=4.0, refiner_mlp_ratio=4.0,
    text_embed_dim=24, rope_axes_dim=(4, 6, 6), rope_theta=256.0, rope_temporal_scale=16 / 24,
).eval()
with torch.no_grad():
    for name, p in tr.named_parameters():
        if "norm" in name and p.dim() == 1:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        else:
            p.copy_(0.1 * torch.randn_like(p))
tr.save_pretrained(os.path.join(out, "transformer"), safe_serialization=True)

F, H, W, L = 3, 8, 12, 7
x = torch.randn(1, 2 * C + 1, F, H, W)
ctx = torch.randn(1, L, 24)
t = 637.5
with torch.no_grad():
    y = tr(hidden_states=x, timestep=torch.tensor([t]), encoder_hidden_states=ctx, return_dict=False)[0]
save("x", x); save("ctx", ctx); save("out", y)

# The denoise loop (denoise.py), image-to-video style: frame 0 given.
steps, g = 3, 2.5
sched = FlowMatchEulerDiscreteScheduler(shift=9.0)
sched.set_timesteps(sigmas=np.linspace(1.0, 0.0, steps + 1)[:-1])
lat = torch.randn(1, C, F, H, W)
cond = torch.zeros(1, C + 1, F, H, W)
cond[:, :C, :1] = torch.randn(1, C, 1, H, W)
cond[:, C:, :1] = 1.0
pos, neg = torch.randn(1, 5, 24), torch.randn(1, 9, 24)
save("noise", lat); save("cond", cond); save("pos", pos); save("neg", neg)
with torch.no_grad():
    for tt in sched.timesteps:
        inp = torch.cat([lat, cond], dim=1)
        vc = tr(hidden_states=inp, timestep=tt.expand(1), encoder_hidden_states=pos, return_dict=False)[0]
        vu = tr(hidden_states=inp, timestep=tt.expand(1), encoder_hidden_states=neg, return_dict=False)[0]
        v = vu + g * (vc - vu)
        v[:, :, :1] = vc[:, :, :1]
        lat = sched.step(v.float(), tt, lat, return_dict=False)[0]
save("latents", lat)

# The text encoder: a bare Qwen3_5TextModel, hidden_states[-3].
tcfg = Qwen3_5TextConfig(
    vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
    layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    num_attention_heads=2, num_key_value_heads=1, head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
    linear_conv_kernel_dim=4, max_position_embeddings=512, tie_word_embeddings=False,
    rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 0], "mrope_interleaved": True},
)
torch.manual_seed(1)
te = Qwen3_5TextModel(tcfg).eval()
with torch.no_grad():
    for name, p in te.named_parameters():
        if "norm" in name or "A_log" in name or "dt_bias" in name:
            p.add_(0.2 * torch.randn_like(p))
te.save_pretrained(os.path.join(out, "text_encoder"), safe_serialization=True)
ids = torch.randint(0, 256, (1, 20))
crop = 7
with torch.no_grad():
    hs = te(input_ids=ids, output_hidden_states=True).hidden_states
save("ids", ids); save("hidden", hs[-3][:, crop:])

# The template and its crop with the release's tokenizer.
tok = AutoTokenizer.from_pretrained("IFM/PAN2", subfolder="tokenizer", local_files_only=True)
system = "You are a helpful assistant. Generate the video with the following instructions."
prompt = "A red fox trots through fresh snow in a pine forest at dawn."
msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
full = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True).input_ids
head = tok("<|im_start|>user\n", add_special_tokens=False).input_ids
pcrop = next(i + len(head) for i in range(len(full)) if full[i:i + len(head)] == head)
json.dump({"t": t, "steps": steps, "guidance": g, "shift": 9.0, "crop": crop, "hidden_n": len(hs) - 3,
           "template": text, "prompt": prompt, "prompt_ids": full, "prompt_crop": pcrop},
          open(os.path.join(out, "case.json"), "w"), indent=1)
print("wrote", out, "out", tuple(y.shape), "latents", tuple(lat.shape), "hidden", tuple(hs[-3].shape), "crop", pcrop)
