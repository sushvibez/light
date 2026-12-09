#!/usr/bin/env python3
"""Real-weight MiniMax-H3 + AnyFlow 2.0 t2va reference for
diffusion/minimax_h3_real_test.go with LIGHT_MINIMAX_H3_LORA: NVlabs/AnyFlow's
own transformer head, peft adapter (the official .pt), H3 flow-map scheduler
and modular pipeline, BF16 on CUDA, from saved noise. The text encoder runs
first (diffusers' own blocks) and leaves the card; AnyFlow's pipeline then
takes its prompt_embeds and token tags (its training_rollout skips the
encoder for them), so one 96 GB card is enough.

    python -I scripts/verify/ref_minimax_h3_anyflow_real.py <pipe_dir> <AnyFlow2.0 dir> <lora.pt> <out_dir> [height width frames]

REF_IMAGE=<file> runs ref2va instead: transformer_ref, AnyFlow's Ref2VA
pipeline (references at a 768 short edge, final step scale 0.6) and its
adapter (lora.pt the H3-Ref2VA-33B one).

Writes <out_dir>/ref.safetensors and ref.json as ref_minimax_h3_real.py does.
"""
import gc, json, os, sys, time, types

import torch

pipe_dir, af, lora_path, out_dir = sys.argv[1:5]
H, W, FRAMES = (int(a) for a in (sys.argv[5:8] if len(sys.argv) >= 8 else (384, 672, 124)))
PROMPT = os.environ.get("PROMPT", "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming "
                        "in the cold air. Soft crunching footsteps, a light wind through the trees, distant birdsong.")
STEPS = 4
REF_IMAGE = os.environ.get("REF_IMAGE", "")
DEV = os.environ.get("DEVICE", "cuda")  # cpu: a smoke run on the tiny pipeline (lora path "none")
af = os.path.abspath(af)
sys.path.insert(0, af)
# AnyFlow's package __init__ files import every model and trainer; load only
# the files used here.
for pkg in ("anyflow", "anyflow.utils", "anyflow.models", "anyflow.pipelines", "anyflow.schedulers"):
    m = types.ModuleType(pkg)
    m.__path__ = [os.path.join(af, *pkg.split("."))]
    sys.modules[pkg] = m

from anyflow.models.transformer_minimax_h3_anyflow2_model import MiniMaxH3AnyFlow2Transformer3DModel  # noqa: E402
from anyflow.pipelines.pipeline_minimax_h3_anyflow2 import (MiniMaxH3AnyFlow2T2VAPipeline,  # noqa: E402
                                                       MiniMaxH3AnyFlow2TransformerSignatureAdapter)
from anyflow.pipelines.pipeline_minimax_h3_ref2va_anyflow2 import MiniMaxH3AnyFlow2Ref2VAPipeline  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference  # noqa: E402
from PIL import Image  # noqa: E402  # noqa: E402
from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler  # noqa: E402
from anyflow.utils.lora_util import filter_learnable_module  # noqa: E402
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (align_num_frames, audio_latent_num_frames,  # noqa: E402
                                                                     video_latent_num_frames)
from peft import LoraConfig, get_peft_model  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration  # noqa: E402
from diffusers.modular_pipelines.modular_pipeline import PipelineState  # noqa: E402

os.makedirs(out_dir, exist_ok=True)
frames = align_num_frames(FRAMES, 17, 5)
nlat, naud = video_latent_num_frames(frames, 17, 5), audio_latent_num_frames(frames)
g = torch.Generator().manual_seed(42)
tcfg = json.load(open(os.path.join(pipe_dir, "transformer", "config.json")))
cv, ca = tcfg.get("in_channels", 24), tcfg.get("audio_in_channels", 32)  # 24 and 32 for the real model
noise_v = torch.randn(1, cv, nlat, H // 16, W // 16, generator=g)
noise_a = torch.randn(2, ca, naud, generator=g)

from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Blocks  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline  # noqa: E402

t0 = time.time()
# 1. The conditioner alone (diffusers' own blocks), then off the card.
tok = AutoTokenizer.from_pretrained(pipe_dir, subfolder="tokenizer")
proc = AutoProcessor.from_pretrained(pipe_dir, subfolder="processor")
te = Qwen3VLForConditionalGeneration.from_pretrained(pipe_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(DEV)
blk = MiniMaxH3Blocks()
WF = "ref2va" if REF_IMAGE else "t2va"
refs = [MiniMaxH3ImageReference(image=Image.open(REF_IMAGE).convert("RGB"))] if REF_IMAGE else None
if REF_IMAGE and hasattr(proc, "video_processor"):
    proc.video_processor.cap_pixels_per_frame = False  # as MiniMaxH3AnyFlow2Ref2VAPipeline.__call__
enc = MiniMaxH3ModularPipeline(blocks=blk, pretrained_model_name_or_path=pipe_dir, workflow=WF)
enc.update_components(text_encoder=te, tokenizer=tok, processor=proc)
if REF_IMAGE:
    enc.register_to_config(reference_image_short_edge=768)
if os.environ.get("TEXT_LAYER"):  # smoke runs: the tiny conditioner's layer
    MiniMaxH3ModularPipeline.text_encoder_layer = property(lambda self: int(os.environ["TEXT_LAYER"]))
est = PipelineState()
for k, v in dict(prompt=PROMPT, height=H, width=W, num_frames=frames, num_inference_steps=STEPS).items():
    est.set(k, v)
if refs:
    est.set("references", refs)
with torch.inference_mode():
    for name in ("before_encode", "text_encoder"):
        enc, est = blk.sub_blocks[name](enc, est)
prompt_embeds, text_token_tags = est.get("prompt_embeds"), est.get("text_token_tags")
print("conditioner", tuple(prompt_embeds.shape), tuple(text_token_tags.shape), flush=True)
del enc, est, te
gc.collect()
(torch.cuda.empty_cache() if DEV == "cuda" else None)

# 2. AnyFlow's DiT with the official adapter, on the card as its demo does.
tr = MiniMaxH3AnyFlow2Transformer3DModel.from_pretrained(pipe_dir, subfolder="transformer_ref" if REF_IMAGE else "transformer",
                                                         torch_dtype=torch.bfloat16)
tr.setup_continuous_basis_model(num_horizon_basis=128, video_shift=12.0, audio_shift=3.0)
tr.set_attention_backend("native")
tr = get_peft_model(tr, LoraConfig(r=256, lora_alpha=256, target_modules=filter_learnable_module(tr, ["attn", "ff", "proj_out"]),
                                   lora_dropout=0.0, bias="none"), adapter_name="real", autocast_adapter_dtype=False)
state_dict = {} if lora_path == "none" else torch.load(lora_path, map_location="cpu", weights_only=True, mmap=True)["ema"]
missing, unexpected = tr.load_state_dict(state_dict, strict=False)
if lora_path != "none" and (unexpected or any("lora_" in k for k in missing)):
    raise SystemExit(f"adapter does not match: missing {[k for k in missing if 'lora_' in k][:5]}, unexpected {unexpected[:5]}")
tr = tr.requires_grad_(False).eval().to(DEV)
FS = 0.6 if REF_IMAGE else 0.5
pipe = (MiniMaxH3AnyFlow2Ref2VAPipeline if REF_IMAGE else MiniMaxH3AnyFlow2T2VAPipeline)(
    model_name=pipe_dir, transformer=tr, tokenizer=tok, processor=proc, text_encoder=None,
    vae=AutoencoderKLMiniMaxH3.from_pretrained(pipe_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(DEV),
    audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(pipe_dir, subfolder="audio_vae", torch_dtype=torch.bfloat16).to(DEV),
    scheduler=H3FlowMapDiscreteScheduler(shift=12.0, final_step_size_scale=FS),
    audio_scheduler=H3FlowMapDiscreteScheduler(shift=3.0, final_step_size_scale=FS),
)
# Without the text encoder the pipeline finds its device on the first module,
# AnyFlow's transformer wrapper, which has no .device of its own.
MiniMaxH3AnyFlow2TransformerSignatureAdapter.device = property(lambda self: next(self.parameters()).device)
t_load = time.time() - t0
stamps = []
tr.register_forward_pre_hook(lambda m, a, k: ((torch.cuda.synchronize() if DEV == "cuda" else None), stamps.append(time.time())) and None,
                             with_kwargs=True)
t0 = time.time()
with torch.inference_mode():
    # The text encoder is skipped for precomputed prompt_embeds and tags.
    state = pipe._build_state(prompt=PROMPT, height=H, width=W, num_frames=frames, num_inference_steps=STEPS,
                              latents=noise_v, audio_latents=noise_a, output_type="pt")
    state.set("prompt_embeds", prompt_embeds)  # as the encoder left them (the tags stay on the CPU)
    state.set("text_token_tags", text_token_tags)
    if refs:
        state.set("references", refs)
    state = pipe.training_rollout(state=state, output=None)
    (torch.cuda.synchronize() if DEV == "cuda" else None)
    t_gen = time.time() - t0
    # The DiT stays on the card: the pipeline takes its device from it.
    for k in ("latents", "audio_latents"):
        state.set(k, state.get(k).to(DEV))
    try:
        _, state = blk.sub_blocks["decode"](pipe.pipeline, state)
    except Exception as e:  # the latents are the check; the decode is extra
        print("decode failed:", e)

def get(k):
    try:
        return state.get(k)
    except Exception:
        return None


refs = {"noise_v": noise_v, "noise_a": noise_a,
        "noise_a_rows": noise_a.permute(0, 2, 1).reshape(-1, ca).contiguous()}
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
            peak_cuda_gib=(torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0), diffusers=__import__("diffusers").__version__,
            anyflow=True, ref_image=os.path.basename(REF_IMAGE))
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w"), indent=1)
print(json.dumps(meta))
