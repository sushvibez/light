#!/usr/bin/env python3
"""diffusers' PiflowScheduler (Kandinsky 6 distilled config) on random model
outputs, for diffusion/piflow_test.go: schedule and the sample after each of
4 steps (video-like (1, 2, 3, 4, 5) latents, 10 grid points).
    python scripts/verify/ref_piflow.py
"""
import os
import torch
from safetensors.torch import save_file
from diffusers import PiflowScheduler

out = os.path.join(os.path.dirname(__file__), "..", "..", "diffusion", "testdata", "piflow")
torch.manual_seed(0)
s = PiflowScheduler(shift=5.0, n_grid=10, eps=1e-6, final_step_size_scale=0.5, num_policy_substeps=128)
s.set_timesteps(4)
x = torch.randn(1, 2, 3, 4, 5)
t = {"x": x.clone(), "timesteps": s.timesteps.clone(), "sigmas": s.sigmas.clone()}
for i, ts in enumerate(s.timesteps):
    u = torch.randn(1, 2, 3, 4, 50)
    x = s.step(u, ts, x, return_dict=False)[0]
    t[f"u{i}"], t[f"x{i}"] = u, x.clone()
save_file(t, os.path.join(out, "ref.safetensors"))
print(s.timesteps.tolist())
