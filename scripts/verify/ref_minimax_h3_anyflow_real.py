#!/usr/bin/env python3
"""Real-weight MiniMax-H3 + AnyFlow 2.0 t2va reference for
diffusion/minimax_h3_real_test.go with LIGHT_MINIMAX_H3_LORA: NVlabs/AnyFlow's
own transformer head, peft adapter (the official .pt), H3 flow-map scheduler
and modular pipeline, BF16 on CUDA, from saved noise. The text encoder runs
first and leaves the card, then the DiT, so one 96 GB card is enough.

    python -I scripts/verify/ref_minimax_h3_anyflow_real.py <pipe_dir> <AnyFlow2.0 dir> <lora.pt> <out_dir> [height width frames]

Writes <out_dir>/ref.safetensors and ref.json as ref_minimax_h3_real.py does.
"""
import gc, json, os, sys, time, types

import torch

pipe_dir, af, lora_path, out_dir = sys.argv[1:5]
H, W, FRAMES = (int(a) for a in (sys.argv[5:8] if len(sys.argv) >= 8 else (384, 672, 124)))
PROMPT = os.environ.get("PROMPT", "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming "
                        "in the cold air. Soft crunching footsteps, a light wind through the trees, distant birdsong.")
STEPS = 4
af = os.path.abspath(af)
sys.path.insert(0, af)
# AnyFlow's package __init__ files import every model and trainer; load only
# the files used here.
for pkg in ("anyflow", "anyflow.utils", "anyflow.models", "anyflow.pipelines", "anyflow.schedulers"):
    m = types.ModuleType(pkg)
    m.__path__ = [os.path.join(af, *pkg.split("."))]
    sys.modules[pkg] = m

from anyflow.models.transformer_minimax_h3_anyflow2_model import MiniMaxH3AnyFlow2Transformer3DModel  # noqa: E402
from anyflow.pipelines.pipeline_minimax_h3_anyflow2 import MiniMaxH3AnyFlow2DenoiseStep, MiniMaxH3AnyFlow2T2VAPipeline  # noqa: E402
from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler  # noqa: E402
from anyflow.utils.lora_util import filter_learnable_module  # noqa: E402
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (align_num_frames, audio_latent_num_frames,  # noqa: E402
                                                                     video_latent_num_frames)
from peft import LoraConfig, get_peft_model  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration  # noqa: E402

os.makedirs(out_dir, exist_ok=True)
frames = align_num_frames(FRAMES, 17, 5)
nlat, naud = video_latent_num_frames(frames, 17, 5), audio_latent_num_frames(frames)
g = torch.Generator().manual_seed(42)
noise_v = torch.randn(1, 24, nlat, H // 16, W // 16, generator=g)
noise_a = torch.randn(2, 32, naud, generator=g)

t0 = time.time()
tr = MiniMaxH3AnyFlow2Transformer3DModel.from_pretrained(pipe_dir, subfolder="transformer", torch_dtype=torch.bfloat16)
tr.setup_continuous_basis_model(num_horizon_basis=128, video_shift=12.0, audio_shift=3.0)
tr.set_attention_backend("native")
tr = get_peft_model(tr, LoraConfig(r=256, lora_alpha=256, target_modules=filter_learnable_module(tr, ["attn", "ff", "proj_out"]),
                                   lora_dropout=0.0, bias="none"), adapter_name="real", autocast_adapter_dtype=False)
state_dict = torch.load(lora_path, map_location="cpu", weights_only=True, mmap=True)["ema"]
missing, unexpected = tr.load_state_dict(state_dict, strict=False)
if unexpected or any("lora_" in k for k in missing):
    raise SystemExit(f"adapter does not match: missing {[k for k in missing if 'lora_' in k][:5]}, unexpected {unexpected[:5]}")
tr = tr.requires_grad_(False).eval()
te = Qwen3VLForConditionalGeneration.from_pretrained(pipe_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda")
pipe = MiniMaxH3AnyFlow2T2VAPipeline(
    model_name=pipe_dir, transformer=tr,
    tokenizer=AutoTokenizer.from_pretrained(pipe_dir, subfolder="tokenizer"),
    processor=AutoProcessor.from_pretrained(pipe_dir, subfolder="processor"),
    text_encoder=te,
    vae=AutoencoderKLMiniMaxH3.from_pretrained(pipe_dir, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda"),
    audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(pipe_dir, subfolder="audio_vae", torch_dtype=torch.bfloat16).to("cuda"),
    scheduler=H3FlowMapDiscreteScheduler(shift=12.0, final_step_size_scale=0.5),
    audio_scheduler=H3FlowMapDiscreteScheduler(shift=3.0, final_step_size_scale=0.5),
)
t_load = time.time() - t0

state = pipe._build_state(prompt=PROMPT, height=H, width=W, num_frames=frames, num_inference_steps=STEPS,
                          latents=noise_v, audio_latents=noise_a, output_type="pt")
moved = False
stamps = []
tr.register_forward_pre_hook(lambda m, a, k: (torch.cuda.synchronize(), stamps.append(time.time())) and None,
                             with_kwargs=True)
t0 = time.time()
with torch.inference_mode():
    for name, block in pipe.pipeline._blocks.sub_blocks.items():
        print("block", name, type(block).__name__, flush=True)
        if "denoise" in name and not moved:
            # The text encoder is done: swap it for the DiT on the card.
            pipe.pipeline.text_encoder.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            tr.to("cuda")
            moved = True
        if "denoise" in name:
            pipe.pipeline, state = pipe._run_training_block(block, state)
        else:
            pipe.pipeline, state = block(pipe.pipeline, state)
        if "denoise" in name:
            # Free the DiT before decoding.
            tr.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
torch.cuda.synchronize()
t_gen = time.time() - t0


def get(k):
    try:
        return state.get(k)
    except Exception:
        return None


refs = {"noise_v": noise_v, "noise_a": noise_a,
        "noise_a_rows": noise_a.permute(0, 2, 1).reshape(-1, 32).contiguous()}
for k in ("prompt_embeds", "text_token_tags", "latents", "audio_latents", "videos", "audio"):
    v = get(k)
    print(k, type(v), getattr(v, "shape", None), getattr(v, "dtype", None))
    if isinstance(v, list):
        v = v[0] if len(v) == 1 else torch.stack(v)
    if torch.is_tensor(v):
        refs[k] = v.detach().cpu().contiguous()
if "videos" in refs:
    v = refs["videos"]
    if v.ndim == 5 and v.shape[2] == 3:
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
            peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30, diffusers=__import__("diffusers").__version__,
            anyflow=True)
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w"), indent=1)
print(json.dumps(meta))
