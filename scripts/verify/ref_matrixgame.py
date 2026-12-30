#!/usr/bin/env python3
"""Tiny Matrix-Game 4.0 references for diffusion/matrixgame_test.go, from
the release's own code (github.com/SkyworkAI/Matrix-Game, Matrix-Game-4/,
Apache 2.0) on the CPU at F32.

    python -I scripts/verify/ref_matrixgame.py <Matrix-Game-4 checkout> <out dir>

Builds a tiny CausalWanModel (2 blocks, 2 heads of 16, z 4, 13 input
channels: noisy 4 | control 4 | 5 zeros), seeded, wrapped as
WanDiffusionWrapper (x0 = x - sigma * v on the shift-5 FlowMatchScheduler),
and runs the DiT side of CastleStream.push written out (its constructor
wants the Wan2.2 VAE): the sink written at position 0 at t = 0 without
control, each chunk denoised over its warped steps with re-noising, then
re-run clean without control to write the KV cache, through the release's
CausalV2VRollout (warp_steps, caches), set_attention_window, the k_sink_raw
slot and the sink RoPE policies of sink_policy.py. The window is 4 latent
frames (the release: 21) so the sink rotation and the window eviction come
early.

Runs (each chunk's control latent is random):
  fixed:  kv_only sink, fixed sink RoPE, steps 1000, 500, first steps
          1000, 750, 500, 250, 9 chunks;
  racing: first_frame sink (output frame 0), future sink RoPE, steps 1000,
          500, 8 chunks.
Every torch.randn draw of the stream is recorded in order.
Writes model.safetensors (the wrapper's state dict, model.-prefixed as the
release saves it) and ref.safetensors.
"""
import os
import sys
import types

repo = os.path.abspath(sys.argv[1])
out = os.path.abspath(sys.argv[2])
sys.path.insert(0, repo)

import diffusers  # noqa: F401  (before the stub: it probes for ftfy itself)

for name in ("ftfy",):
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            m.fix_text = lambda s: s
            sys.modules[name] = m

import torch
from safetensors.torch import save_file

torch.set_num_threads(1)
from matrix_game.inference.wan.modules.causal_model import CausalWanModel
from matrix_game.inference.wrappers import WanDiffusionWrapper, frame_seq_length_of
from matrix_game.inference.rollout import CausalV2VRollout, set_attention_window, warp_steps
from matrix_game.inference.sink_policy import rope_positions_needed
from matrix_game.inference.scheduler import FlowMatchScheduler

torch.manual_seed(0)
model = CausalWanModel(model_type="ti2v", patch_size=(1, 2, 2), text_len=6, in_dim=13, dim=32, ffn_dim=64,
                       freq_dim=16, text_dim=8, out_dim=4, num_heads=2, num_layers=2, qk_norm=True,
                       cross_attn_norm=True, eps=1e-6)
with torch.no_grad():
    for n, p in model.named_parameters():
        if "norm" in n and n.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        else:
            p.copy_(0.3 * torch.randn_like(p))
model.eval()

gen = WanDiffusionWrapper.__new__(WanDiffusionWrapper)
torch.nn.Module.__init__(gen)
gen.model = model
gen.uniform_timestep = False
gen.is_causal = True
gen.extra_in_channels = model.in_dim - model.out_dim
gen.control_channels = 4
gen.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
gen.scheduler.set_timesteps(1000, training=True)
gen.seq_len = None
gen.post_init()

H, W = 4, 6  # latent grid: 2 x 3 tokens a frame
Z = 4
prompt = torch.randn(1, 6, 8)
prompt[:, 4:] = 0  # zero past the prompt's tokens, as WanTextEncoder pads
sink = torch.randn(1, 1, Z, H, W)
ref = {"prompt": prompt.clone(), "sink": sink.clone()}


@torch.no_grad()
def run(name, sink_mode, rope_mode, steps, first_steps, window, chunks):
    draws = []

    def randn(shape):
        n = torch.randn(shape)
        draws.append(n.clone())
        return n

    scheduler = gen.get_scheduler()
    rollout = CausalV2VRollout(gen, scheduler, warp_steps(scheduler, steps), warp_steps(scheduler, first_steps),
                               local_attn_size=window, sink_size=1, sink_rope_mode=rope_mode, memory_mode="none",
                               rope_max_len=rope_positions_needed(rope_mode, 64))
    set_attention_window(gen, window, 1)
    rollout._prepare_rope()
    fsl = frame_seq_length_of(gen, H, W)
    kv, xc = rollout._caches(1, window, fsl, torch.float32, torch.device("cpu"))
    for cache in kv:
        cache["k_sink_raw"] = torch.zeros_like(cache["k"][:, :fsl])
    cond0 = {"prompt_embeds": prompt}
    sink_offset = int(sink_mode == "kv_only")
    if sink_offset:
        gen(noisy_image_or_video=sink, conditional_dict=cond0, timestep=torch.zeros(1, 1), drop_control=True,
            kv_cache=kv, crossattn_cache=xc, current_start=0, sink_rope_mode=rope_mode)
    for index in range(chunks):
        control = torch.randn(1, 1, Z, H, W)
        ref[f"{name}.c{index}.control"] = control.clone()
        position = index + sink_offset
        if sink_mode == "first_frame":
            st = rollout.steps_first if index == 0 else rollout.steps
        else:
            st = rollout.steps_first if position < 2 else rollout.steps
        if index == 0 and sink_mode == "first_frame":
            st = ()
            pred = sink.clone()
        else:
            x = randn((1, 1, Z, H, W))
        cond = {"prompt_embeds": prompt, "control_latent": control}
        common = dict(kv_cache=kv, crossattn_cache=xc, current_start=position * fsl, sink_rope_mode=rope_mode)
        for k, step in enumerate(st):
            t = torch.full((1, 1), float(step))
            ref[f"{name}.c{index}.s{k}.x"] = x.clone()
            ref[f"{name}.c{index}.s{k}.t"] = t.reshape(1).clone()
            _, pred = gen(noisy_image_or_video=x, conditional_dict=cond, timestep=t, **common)
            ref[f"{name}.c{index}.s{k}.x0"] = pred.clone()
            if k + 1 < len(st):
                flat = pred.flatten(0, 1).float()
                noise = randn(flat.shape)
                x = rollout.scheduler.add_noise(flat, noise, torch.full((1,), float(st[k + 1])))
                x = x.unflatten(0, (1, 1))
        gen(noisy_image_or_video=pred, conditional_dict=cond, timestep=torch.zeros(1, 1), drop_control=True, **common)
        ref[f"{name}.c{index}.pred"] = pred.clone()
    ref[f"{name}.noise"] = torch.stack([d.reshape(-1) for d in draws])
    print(name, chunks, "chunks,", len(draws), "draws")


run("fixed", "kv_only", "fixed", [1000, 500], [1000, 750, 500, 250], 4, 9)
run("racing", "first_frame", "future", [1000, 500], [1000], 4, 8)

os.makedirs(out, exist_ok=True)
save_file({k: v.contiguous() for k, v in gen.state_dict().items()}, os.path.join(out, "model.safetensors"))
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
print("wrote", out)
