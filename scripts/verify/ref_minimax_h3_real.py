#!/usr/bin/env python3
"""Real-weight MiniMax-H3 t2va reference for diffusion/minimax_h3_real_test.go:
diffusers 0.42.1's own modular pipeline (MiniMaxAI/MiniMax-H3, BF16, CUDA,
models moved to the GPU on demand by a ComponentsManager) from saved noise.

    python scripts/verify/ref_minimax_h3_real.py <pipe_dir> <out_dir> [height width frames steps]

Writes <out_dir>/ref.safetensors (noise as the pipeline takes it and as Light's
rows, the conditioner state, token tags, final video / audio latents, the
decoded video (1, 3, F, H, W) and stereo audio) and <out_dir>/ref.json
(settings, timings, peak CUDA memory).
"""
import json, os, sys, time

import torch
from diffusers import ComponentsManager, ModularPipeline
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (align_num_frames, audio_latent_num_frames,
                                                                     video_latent_num_frames)
from safetensors.torch import save_file

pipe_dir, out_dir = sys.argv[1], sys.argv[2]
H, W, FRAMES, STEPS = (int(a) for a in (sys.argv[3:7] if len(sys.argv) >= 7 else (384, 672, 124, 8)))
PROMPT = os.environ.get("PROMPT", "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming "
                        "in the cold air. Soft crunching footsteps, a light wind through the trees, distant birdsong.")
os.makedirs(out_dir, exist_ok=True)

frames = align_num_frames(FRAMES, 17, 5)
nlat, naud = video_latent_num_frames(frames, 17, 5), audio_latent_num_frames(frames)
g = torch.Generator().manual_seed(42)
noise_v = torch.randn(1, 24, nlat, H // 16, W // 16, generator=g)
noise_a = torch.randn(2, 32, naud, generator=g)

cm = ComponentsManager()
cm.enable_auto_cpu_offload(device="cuda")
pipe = ModularPipeline.from_pretrained(pipe_dir, components_manager=cm)
t0 = time.time()
pipe.load_components(torch_dtype=torch.bfloat16)
t_load = time.time() - t0

stamps = []
tr = pipe.transformer
tr.register_forward_pre_hook(lambda m, a, k: (torch.cuda.synchronize(), stamps.append(time.time())) and None,
                             with_kwargs=True)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
st = pipe(prompt=PROMPT, height=H, width=W, num_frames=frames, num_inference_steps=STEPS, latents=noise_v,
          audio_latents=noise_a, output_type="pt")
torch.cuda.synchronize()
t_gen = time.time() - t0


def get(k):
    try:
        return st.get(k)
    except Exception:
        return getattr(st, k, None)


refs = {"noise_v": noise_v, "noise_a": noise_a,
        "noise_a_rows": noise_a.permute(0, 2, 1).reshape(-1, 32).contiguous()}
for k in ("prompt_embeds", "text_token_tags", "latents", "audio_latents", "videos", "audio"):
    v = get(k)
    print(k, type(v), getattr(v, "shape", None), getattr(v, "dtype", None))
    if isinstance(v, list):
        v = v[0] if len(v) == 1 else torch.stack(v)
    if torch.is_tensor(v):
        refs[k] = v.detach().cpu().contiguous()
v = refs["videos"]
if v.ndim == 5 and v.shape[2] == 3:  # (B, F, C, H, W) -> (B, C, F, H, W)
    v = v.permute(0, 2, 1, 3, 4)
elif v.ndim == 4:
    v = v[None].permute(0, 2, 1, 3, 4)
refs["videos"] = v.float().contiguous()
for k in list(refs):
    if refs[k].dtype in (torch.bfloat16, torch.float16):
        refs[k] = refs[k].float()
    if refs[k].dtype == torch.int32:
        refs[k] = refs[k].long()
save_file(refs, os.path.join(out_dir, "ref.safetensors"))
steps = [b - a for a, b in zip(stamps, stamps[1:])]
meta = dict(prompt=PROMPT, height=H, width=W, frames=frames, steps=STEPS, latent_frames=nlat, audio_latents=naud,
            load_s=t_load, generate_s=t_gen, step_s=steps, steady_step_s=(sum(steps[1:]) / max(len(steps) - 1, 1)),
            peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30, diffusers=__import__("diffusers").__version__)
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w"), indent=1)
print(json.dumps(meta))
