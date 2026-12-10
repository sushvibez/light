#!/usr/bin/env python3
"""Tiny StreamDiffusionV2 references for diffusion/streamdiffusionv2_test.go,
from StreamDiffusionV2's own code (github.com/chenfengxu714/StreamDiffusionV2,
Apache 2.0) on the CPU at F32.

    python -I scripts/verify/ref_streamdiffusionv2.py <StreamDiffusionV2 checkout>

Builds a tiny CausalWanModel (2 blocks, 2 heads of 12, z 4) and a tiny Wan2.1
VAE (WanVAE_, base 8), seeded, and streams a 48 x 64 video through the
official pieces: CausalStreamInferencePipeline.prepare / inference_stream /
inference_wo_batch (the causal DiT with its ring-buffer KV cache, sink
frames, adaptive sink refresh and RoPE realignment), WanVAE_.stream_encode /
stream_decode, compute_noise_scale_and_step (motion-aware noise) and
SingleGPUInferencePipeline._decode_video_array. The chunk loop is
StreamDiffusionV2Pipeline.encode_chunk / denoise_chunk / decode_chunk
written out (its constructor wants the real checkpoints), with these exact
equivalents for an F32 CPU run:
  - the video and latents stay F32 (the pipeline casts both to BF16);
  - the KV and cross-attention caches are allocated with the model's head
    dim (the pipeline hard-codes 128) and F32;
  - flash_attn is absent, so the official SDPA fallbacks run.
Every torch.randn_like draw is recorded in order so the Go side replays it.

Two runs, each into diffusion/testdata/sdv2-tiny/<name>.ref.safetensors:
  batch: stream batch (mode "single"), steps 700, 500; the default config's
         6 cache frames, 3 sinks, adaptive sink threshold 0.2; t_refresh 20
         (RoPE rewind and key realignment), 24 chunks (97 frames);
  wo:    no stream batch (mode "single-wo"), steps 700, 500, 400; the fast
         config's 5 cache frames, 2 sinks, no adaptive sink, 6 chunks.
The video is 8-bit (stored as such); decoded frames are kept for the first
and last outputs, the denoised latents for every one.
The weights go next to them in the release's formats: model.pt
({"generator": state dict}) and Wan2.1_VAE.pth (WanVAE_ state dict), plus
the transformer's diffusers-style config.json.
"""
import json
import math
import os
import sys
import types
from types import SimpleNamespace

repo = os.path.abspath(sys.argv[1])
sys.path.insert(0, repo)

import diffusers  # noqa: F401  (before the stubs below: it probes for ftfy itself)

# Modules only the real text encoder and the video loader need.
for name in ("ftfy", "omegaconf"):
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            m.OmegaConf = None
            m.fix_text = lambda s: s
            sys.modules[name] = m

import torch
from safetensors.torch import save_file

from models.wan.causal_model import CausalWanModel
from models.wan.causal_stream_inference import CausalStreamInferencePipeline
from models.wan.flow_match import FlowMatchScheduler
from models.wan.wan_wrapper import CausalWanDiffusionWrapper, WanVAEWrapper
from models.wan.wan_base.modules.vae import WanVAE_
from streamv2v.inference import SingleGPUInferencePipeline, compute_noise_scale_and_step

torch.set_grad_enabled(False)
out_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "diffusion", "testdata", "sdv2-tiny")
os.makedirs(out_root, exist_ok=True)

HEADS, HD, LAYERS, Z, TEXT_DIM, TEXT_LEN = 2, 12, 2, 4, 20, 16
H, W = 48, 64

# --- the tiny models -------------------------------------------------------
torch.manual_seed(5)
dit = CausalWanModel(model_type="t2v", patch_size=(1, 2, 2), text_len=TEXT_LEN, in_dim=Z, dim=HEADS * HD,
                     ffn_dim=48, freq_dim=16, text_dim=TEXT_DIM, out_dim=Z, num_heads=HEADS, num_layers=LAYERS,
                     qk_norm=True, cross_attn_norm=True, eps=1e-6).eval()
for n, p in dit.named_parameters():
    if "norm" in n and p.ndim == 1:
        p.copy_(1 + 0.2 * torch.randn_like(p))
    elif "modulation" in n:
        p.copy_(0.2 * torch.randn_like(p))
    else:
        p.copy_(torch.randn_like(p) / math.sqrt(max(p[0].numel(), 1)) * (0.5 if p.ndim > 1 else 0.1))

torch.manual_seed(6)
vae = WanVAE_(dim=8, z_dim=Z, dim_mult=[1, 2, 2, 2], num_res_blocks=1, attn_scales=[],
              temperal_downsample=[False, True, True]).eval()
for n, p in vae.named_parameters():
    if "gamma" in n:
        p.copy_(1 + 0.2 * torch.randn_like(p))
    else:
        p.normal_(0, 0.07)
LAT_MEAN = [0.1 * i for i in range(Z)]
LAT_STD = [1.0 + 0.1 * i for i in range(Z)]

torch.save({"generator": {k: v.clone() for k, v in dit.state_dict().items()}}, os.path.join(out_root, "model.pt"))
torch.save({k: v.clone() for k, v in vae.state_dict().items()}, os.path.join(out_root, "Wan2.1_VAE.pth"))
with open(os.path.join(out_root, "config.json"), "w") as f:
    json.dump({"_class_name": "WanTransformer3DModel", "patch_size": [1, 2, 2], "num_attention_heads": HEADS,
               "attention_head_dim": HD, "in_channels": Z, "out_channels": Z, "text_dim": TEXT_DIM,
               "freq_dim": 16, "ffn_dim": 48, "num_layers": LAYERS, "cross_attn_norm": True,
               "qk_norm": "rms_norm_across_heads", "eps": 1e-6, "rope_max_seq_len": 1024}, f, indent=1)

torch.manual_seed(7)
ntok = 7
prompt_embeds = torch.zeros(1, TEXT_LEN, TEXT_DIM)
prompt_embeds[0, :ntok] = torch.randn(ntok, TEXT_DIM)  # UMT5 states, zero past the prompt


def make_video(frames, seed):
    """A smooth moving pattern in [-1, 1] with a cut halfway (motion-aware noise sees it)."""
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(3, H // 8, W // 8, generator=g) * 2 - 1
    base = torch.nn.functional.interpolate(base[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    other = torch.rand(3, H, W, generator=g) * 2 - 1
    out = []
    for t in range(frames):
        f = torch.roll(base, shifts=(t, 2 * t), dims=(1, 2)) * 0.8 + 0.1 * torch.sin(torch.tensor(t * 0.3))
        if t >= frames // 2:
            f = 0.5 * f + 0.5 * other
        out.append(f.clamp(-1, 1))
    v = torch.stack(out, 1)[None]  # (1, 3, T, H, W)
    return torch.round((v + 1) * 127.5)  # 8-bit pixels, as a decoded video


# --- recorded noise ---------------------------------------------------------
draws = []
_randn_like = torch.randn_like


def recording_randn_like(x, *a, **k):
    y = _randn_like(x, *a, **k)
    draws.append(y.clone())
    return y


torch.randn_like = recording_randn_like

# The adaptive sink check's similarities (keys, then values), to count the refreshes.
sims = []
_cos = torch.cosine_similarity


def recording_cos(a, b, *x, **k):
    y = _cos(a, b, *x, **k)
    sims.append(y.clone())
    return y


torch.cosine_similarity = recording_cos

# RoPE realignments of cached keys after a rewind, counted.
import models.wan.causal_model as causal_model

shifts = []
_shift = causal_model._shift_temporal_rope


def counting_shift(k, freqs, delta):
    shifts.append(delta)
    return _shift(k, freqs, delta)


causal_model._shift_temporal_rope = counting_shift


def build(steps, num_kv, sinks, adapt):
    gen = CausalWanDiffusionWrapper.__new__(CausalWanDiffusionWrapper)
    torch.nn.Module.__init__(gen)
    gen.model = dit
    gen.uniform_timestep = False
    gen.scheduler = FlowMatchScheduler(shift=8.0, sigma_min=0.0, extra_one_step=True)
    gen.scheduler.set_timesteps(1000, training=True)
    gen.seq_len = 32760
    gen.post_init()

    vw = WanVAEWrapper.__new__(WanVAEWrapper)
    torch.nn.Module.__init__(vw)
    vw.model = vae
    vw.mean = torch.tensor(LAT_MEAN, dtype=torch.float32)
    vw.std = torch.tensor(LAT_STD, dtype=torch.float32)

    class Text(torch.nn.Module):
        def forward(self, text_prompts):
            return {"prompt_embeds": prompt_embeds.clone()}

    pipe = CausalStreamInferencePipeline.__new__(CausalStreamInferencePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = "cpu"
    pipe.generator, pipe.text_encoder, pipe.vae = gen, Text(), vw
    pipe._init_denoising_step_list(SimpleNamespace(denoising_step_list=list(steps) + [0], t2v=False,
                                                   warp_denoising_step=False), "cpu")
    pipe.num_transformer_blocks, pipe.num_heads = LAYERS, HEADS
    pipe.height, pipe.width = H // 16 * 2, W // 16 * 2
    pipe.frame_seq_length = (H // 16) * (W // 16)
    pipe.num_kv_cache = num_kv
    pipe.kv_cache_length = pipe.frame_seq_length * num_kv
    pipe.num_sink_tokens, pipe.adapt_sink_threshold = sinks, adapt
    pipe.conditional_dict = pipe.kv_cache1 = pipe.hidden_states = pipe.block_x = None
    pipe.args = None
    pipe.num_frame_per_block = 1

    # The caches with the tiny head dim (the pipeline hard-codes 128).
    def init_kv(batch_size, dtype, device):
        kv = []
        for i in range(pipe.num_transformer_blocks):
            dit.blocks[i].self_attn.sink_size = pipe.num_sink_tokens
            dit.blocks[i].self_attn.adapt_sink_thr = pipe.adapt_sink_threshold
            dit.blocks[i].self_attn.evict_idx = None  # a fresh model's state
            kv.append({
                "k": torch.zeros([batch_size, pipe.kv_cache_length, HEADS, HD], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, pipe.kv_cache_length, HEADS, HD], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "pos": torch.full([batch_size, pipe.num_kv_cache], -(1 << 30), dtype=torch.long, device=device),
                "total_steps": len(pipe.denoising_step_list),
                "current_step": len(pipe.denoising_step_list),
            })
        pipe.kv_cache1 = kv

    def init_cross(batch_size, dtype, device):
        pipe.crossattn_cache = [{"k": torch.zeros([batch_size, TEXT_LEN, HEADS, HD], dtype=dtype, device=device),
                                 "v": torch.zeros([batch_size, TEXT_LEN, HEADS, HD], dtype=dtype, device=device),
                                 "is_init": False} for _ in range(pipe.num_transformer_blocks)]

    pipe._initialize_kv_cache = init_kv
    pipe._initialize_crossattn_cache = init_cross

    mgr = SingleGPUInferencePipeline.__new__(SingleGPUInferencePipeline)
    mgr.pipeline, mgr.config, mgr.device = pipe, SimpleNamespace(normalize_latents=False), "cpu"
    mgr.profile, mgr.encode_fps_list, mgr.decode_fps_list = False, [], []
    mgr.processed, mgr.processed_offset, mgr.base_chunk_size, mgr.t_refresh = 0, 3, 4, 50
    return pipe, mgr


def run(name, mode, steps, num_kv, sinks, adapt, refresh, chunks, noise_scale0, seed):
    pipe, mgr = build(steps, num_kv, sinks, adapt)
    mgr.t_refresh = refresh
    mgr.reset_stream_state(reset_vae_flags=True)
    torch.manual_seed(seed)
    draws.clear()
    sims.clear()
    shifts.clear()
    T = 1 + 4 * chunks
    pixels = make_video(T, seed)
    video = pixels / 127.5 - 1.0  # load_mp4_as_tensor's normalisation
    fsl = pipe.frame_seq_length
    num_steps = len(pipe.denoising_step_list)
    rec = {"pixels": pixels.to(torch.uint8), "prompt_embeds": prompt_embeds.clone()}
    noise_scale, init_ns = noise_scale0, noise_scale0
    stream_start = stream_end = 0
    processed = 0
    outputs = 0
    # StreamDiffusionV2Pipeline.chunk_video
    plan = [(0, 5, 0, fsl * 2)]
    s, e, cs, ce = 0, 5, 0, fsl * 2
    while True:
        s, e = e, e + 4
        if e > T:
            break
        cs, ce = ce, ce + fsl
        plan.append((s, e, cs, ce))
    for ci, (start_idx, end_idx, cur_start, cur_end) in enumerate(plan):
        # encode_chunk (F32)
        current_step = None
        if start_idx != 0:
            noise_scale, current_step = compute_noise_scale_and_step(video, end_idx, 4, noise_scale, init_ns)
        lat = mgr._timed_stream_encode(video[:, :, start_idx:end_idx])
        lat = lat.transpose(2, 1).contiguous()
        noisy = torch.randn_like(lat) * noise_scale + lat * (1 - noise_scale)
        rec[f"chunk{ci}.latents"] = lat.clone()
        rec[f"chunk{ci}.noise_scale"] = torch.tensor([noise_scale], dtype=torch.float64)
        rec[f"chunk{ci}.current_step"] = torch.tensor([-1 if current_step is None else current_step], dtype=torch.int64)
        # denoise_chunk
        last_only = True
        if ci == 0:
            denoised = pipe.prepare(text_prompts=["tiny"], device="cpu", dtype=torch.float32, block_mode="input",
                                    noise=noisy, current_start=cur_start, current_end=cur_end,
                                    batch_denoise=(mode == "batch"))
            stream_start, stream_end = cur_end, cur_end + fsl
            last_only = False
        else:
            if stream_start // fsl >= mgr.t_refresh:
                stream_start = pipe.kv_cache_length - fsl
                stream_end = stream_start + fsl
            c0, c1 = stream_start, stream_end
            stream_start, stream_end = stream_end, stream_end + fsl
            rec[f"chunk{ci}.start"] = torch.tensor([c0], dtype=torch.int64)
            if mode == "batch":
                denoised = pipe.inference_stream(noise=noisy, current_start=c0, current_end=c1,
                                                 current_step=current_step)
                processed += 1
                rec[f"chunk{ci}.hidden"] = denoised.clone()
                if processed < num_steps:
                    continue
            else:
                denoised = pipe.inference_wo_batch(noise=noisy, current_start=c0, current_end=c1,
                                                   current_step=current_step)
                processed += 1
        # decode_chunk
        dec = denoised[[-1]] if last_only else denoised
        rec[f"out{outputs}.latents"] = dec.clone()
        frames = mgr._decode_video_array(denoised, last_frame_only=last_only)
        if outputs == 0 or ci == len(plan) - 1:
            rec[f"out{outputs}.frames"] = torch.from_numpy(frames).clone()  # (f, H, W, 3) in [0, 1]
        outputs += 1
    for i, d in enumerate(draws):
        rec[f"noise{i}"] = d
    refreshes = sum(int(((sims[i] + sims[i + 1]) / 2).min() < adapt) for i in range(0, len(sims), 2))
    rec["counts"] = torch.tensor([len(plan), outputs, len(draws), len(sims) // 2, refreshes, len(shifts)],
                                 dtype=torch.int64)
    ev = [blk.self_attn.evict_idx for blk in dit.blocks]
    print(name, "chunks", len(plan), "outputs", outputs, "draws", len(draws), "evict", ev,
          "sink checks", len(sims) // 2, "refreshes", refreshes, "realigned slots", len(shifts), set(shifts))
    print(name, "steps", [r.item() for k, r in rec.items() if k.endswith("current_step")])
    save_file({k: v.contiguous() for k, v in rec.items()}, os.path.join(out_root, name + ".ref.safetensors"))


run("batch", "batch", [700, 500], num_kv=6, sinks=3, adapt=0.2, refresh=20, chunks=24, noise_scale0=0.8, seed=21)
run("wo", "wo", [700, 500, 400], num_kv=5, sinks=2, adapt=-1, refresh=50, chunks=6, noise_scale0=0.7, seed=22)
