#!/usr/bin/env python3
"""StreamDiffusionV2 on real weights with the release's own code
(github.com/chenfengxu714/StreamDiffusionV2, Apache 2.0), for
diffusion/streamdiffusionv2_real_test.go.

    python -I scripts/verify/ref_streamdiffusionv2_real.py <StreamDiffusionV2 checkout> \
        <Wan-AI/Wan2.1-T2V-1.3B folder> <wan_causal_dmd_v2v/model.pt> <video.mp4> <out dir> [chunks]

The 1.3B generator with the original Wan2.1-T2V-1.3B release's UMT5
(models_t5_umt5-xxl-enc-bf16.pth, google/umt5-xxl tokenizer) and VAE
(Wan2.1_VAE.pth), streaming the first 1 + 4 * chunks frames of the video
(default 6 chunks, 25 frames) at 480 x 832 in the release's default mode
(stream batch, mode "single"; configs/wan_causal_dmd_v2v.yaml: 2 steps 700,
500, 6 cache frames, 3 sinks, adaptive sink threshold 0.2, noise scale 0.8,
t_refresh 50), then one noise-only chunk to drain the stream batch. The chunk
loop is StreamDiffusionV2Pipeline.encode_chunk / denoise_chunk /
decode_chunk written out, as in ref_streamdiffusionv2.py.

Two runs from the same noise:
  f32:  everything at F32 (the release casts the pipeline, video and
        latents to BF16); every torch.randn_like draw recorded in order, and
        every stage kept for a teacher-forced comparison;
  bf16: the release's precision (the pipeline at BF16; the VAE at F32 on a
        GPU without BF16 convolutions), replaying the F32 run's draws: its
        outputs measure the release's own BF16 drift.
The text encoder runs at BF16 as the release does (its F32 weights would not
fit). flash_attn is not installed, so the release's own SDPA fallbacks run;
cuDNN's TF32 is off. SDV2_F32_DEVICE=cpu puts the F32 run on the CPU (a
16 GB GPU cannot hold the F32 DiT with its stream-batch KV cache, 12.6 GB).

Writes <out>/sdv2.ref.safetensors, sdv2_bf16.ref.safetensors (the BF16
run's out<k>.latents_bf16 and .frames_bf16) and sdv2.ref.json:
  ids, ntok                  the prompt's token ids (512, padded) and count
  prompt_embeds              UMT5 states (1, 512, 4096), zero past the prompt
  video                      the resized clip (1, 3, T, 480, 832) in [-1, 1]
  chunk<i>.latents           the VAE's streaming encode of chunk i (1, 16, f, 60, 104)
  chunk<i>.noise_scale, .current_step   motion-aware noise (-1: none)
  call<k>.x, .t, .start, .x0 every DiT call: input (B, F, 16, 60, 104),
                             timesteps, token starts and the x0 prediction
  out<k>.latents, .frames    each output's latents (1, f, 16, 60, 104) and
                             decoded frames (f, 480, 832, 3) in [0, 1]
  noise<i>                   the draws in order
  counts                     chunks, outputs, draws, DiT calls, sink checks,
                             sink refreshes, realigned slots
"""
import json
import os
import sys
import time
import types
from types import SimpleNamespace

repo, wan_dir, gen_ckpt, video_path, out = [os.path.abspath(a) for a in sys.argv[1:6]]
CHUNKS = int(sys.argv[6]) if len(sys.argv) > 6 else 6
sys.path.insert(0, repo)
os.makedirs(out, exist_ok=True)

import diffusers  # noqa: F401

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

import models.wan.causal_model as causal_model
from models.wan.causal_model import CausalWanModel
from models.wan.causal_stream_inference import CausalStreamInferencePipeline
from models.wan.flow_match import FlowMatchScheduler
from models.wan.wan_base.modules.t5 import umt5_xxl
from models.wan.wan_base.modules.tokenizers import HuggingfaceTokenizer
from models.wan.wan_base.modules.vae import _video_vae
from models.wan.wan_wrapper import CausalWanDiffusionWrapper, WanVAEWrapper
from streamv2v.inference import SingleGPUInferencePipeline, compute_noise_scale_and_step
from streamv2v.inference_common import load_mp4_as_tensor

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
# Where the F32 run goes: "cpu" when the GPU cannot hold the F32 DiT with its stream-batch KV cache (12.6 GB).
dev32 = os.environ.get("SDV2_F32_DEVICE", dev)
# SDV2_BF16_ONLY=1: only the BF16 run, from an earlier F32 run's sdv2.ref.safetensors.
BF16_ONLY = os.environ.get("SDV2_BF16_ONLY") == "1"
if BF16_ONLY:
    dev32 = dev
H, W = 480, 832
PROMPT = "A dog walks on the grass, realistic"  # examples/prompt.txt
STEPS, NUM_KV, SINKS, ADAPT, NS0, REFRESH = [700, 500], 6, 3, 0.2, 0.8, 50
T = 1 + 4 * CHUNKS
rec = {}
meta = {"prompt": PROMPT, "height": H, "width": W, "frames": T, "chunks": CHUNKS, "steps": STEPS,
        "num_kv_cache": NUM_KV, "sinks": SINKS, "adapt_sink": ADAPT, "noise_scale": NS0, "t_refresh": REFRESH}


def gpu_mem():
    return f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB peak"


def keep(x):
    """A recorded copy (on the CPU, .cpu() alone would alias tensors the pipeline updates in place)."""
    return x.detach().float().cpu().clone()


# --- text: the release's WanTextEncoder at BF16 ------------------------------------
if BF16_ONLY:
    from safetensors.torch import load_file
    rec = load_file(os.path.join(out, "sdv2.ref.safetensors"))
    with open(os.path.join(out, "sdv2.ref.json")) as f:
        meta = json.load(f)
    prompt_embeds, video = rec["prompt_embeds"], rec["video"]
if not BF16_ONLY:
    t0 = time.time()
    tok = HuggingfaceTokenizer(name=os.path.join(wan_dir, "google", "umt5-xxl"), seq_len=512, clean="whitespace")
    ids, mask = tok([PROMPT], return_mask=True, add_special_tokens=True)
    ntok = int(mask.gt(0).sum())
    enc = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16, device="meta").eval()
    sd = torch.load(os.path.join(wan_dir, "models_t5_umt5-xxl-enc-bf16.pth"), map_location="cpu", mmap=True,
                    weights_only=False)
    enc.load_state_dict(sd, assign=True)
    enc = enc.to(dev, dtype=torch.bfloat16)
    assert not any(b.is_meta for b in enc.buffers()), "T5 buffers left on meta"
    ctx = enc(ids.to(dev), mask.to(dev))
    ctx[0, ntok:] = 0
    prompt_embeds = ctx.float()
    rec["ids"], rec["ntok"] = ids[0].long(), torch.tensor([ntok])
    rec["prompt_embeds"] = prompt_embeds.cpu()
    del enc, sd, ctx
    torch.cuda.empty_cache()
    print(f"text: {ntok} tokens in {time.time() - t0:.0f} s, {gpu_mem()}", flush=True)

    # --- the clip: load_mp4_as_tensor as the release reads it ----------------------------
    video = load_mp4_as_tensor(video_path, max_frames=T, resize_hw=(H, W)).unsqueeze(0)  # (1, 3, T, H, W), F32
    assert video.shape[2] == T, f"{video_path} has {video.shape[2]} frames, want {T}"
    rec["video"] = video.clone()

# --- the models ---------------------------------------------------------------------
t0 = time.time()
with torch.device(dev32):  # built in place: host RAM holds no second copy
    dit = CausalWanModel.from_config(CausalWanModel.load_config(wan_dir)).eval()
gen = CausalWanDiffusionWrapper.__new__(CausalWanDiffusionWrapper)
torch.nn.Module.__init__(gen)
gen.model = dit
gen.uniform_timestep = False
gen.scheduler = FlowMatchScheduler(shift=8.0, sigma_min=0.0, extra_one_step=True)
gen.scheduler.set_timesteps(1000, training=True)
gen.seq_len = 32760
gen.post_init()
# load_generator_state_dict, memory-mapped
ckpt = torch.load(gen_ckpt, map_location="cpu", mmap=True, weights_only=False)
state = next((ckpt[k] for k in ("generator", "generator_ema", "state_dict") if k in ckpt), ckpt)
gen.load_state_dict({k if k.startswith("model.") else "model." + k: v for k, v in state.items()}, strict=True)
del ckpt, state
dit.freqs = dit.freqs.cpu()  # where the release keeps it
vw = WanVAEWrapper.__new__(WanVAEWrapper)
torch.nn.Module.__init__(vw)
vw.mean = torch.tensor([-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                        0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921])
vw.std = torch.tensor([2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                       3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160])
vw.model = _video_vae(pretrained_path=os.path.join(wan_dir, "Wan2.1_VAE.pth"), z_dim=16).eval().to(dev32)
print(f"models in {time.time() - t0:.0f} s, {gpu_mem()}", flush=True)

# --- recording hooks ----------------------------------------------------------------------
draws, replay = [], None
_randn_like = torch.randn_like


def randn_like(x, *a, **k):
    if replay is not None:
        return replay.pop(0).to(device=x.device, dtype=x.dtype)
    y = _randn_like(x, *a, **k)
    draws.append(keep(y))
    return y


torch.randn_like = randn_like
sims = []
_cos = torch.cosine_similarity


def cos(a, b, *x, **k):
    y = _cos(a, b, *x, **k)
    sims.append(keep(y))
    return y


torch.cosine_similarity = cos
shifts = []
_shift = causal_model._shift_temporal_rope


def shift(k, freqs, delta):
    shifts.append(delta)
    return _shift(k, freqs, delta)


causal_model._shift_temporal_rope = shift
calls, recording = [], False
_gen_forward = CausalWanDiffusionWrapper.forward


def gen_forward(self, noisy_image_or_video, conditional_dict, timestep, kv_cache=None, crossattn_cache=None,
                current_start=None, current_end=None):
    x = keep(noisy_image_or_video)
    x0 = _gen_forward(self, noisy_image_or_video, conditional_dict, timestep, kv_cache, crossattn_cache,
                      current_start, current_end)
    if recording:
        B = x.shape[0]
        calls.append({"x": x, "t": timestep[:, 0].long().cpu().reshape(B).clone(),
                      "start": current_start.long().cpu().reshape(-1).expand(B).clone(), "x0": keep(x0)})
    return x0


CausalWanDiffusionWrapper.forward = gen_forward


def build(dtype, dev):
    class Text(torch.nn.Module):
        def forward(self, text_prompts):
            return {"prompt_embeds": prompt_embeds.to(dev, dtype).clone()}

    pipe = CausalStreamInferencePipeline.__new__(CausalStreamInferencePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = dev
    pipe.generator, pipe.text_encoder, pipe.vae = gen, Text(), vw
    pipe._init_denoising_step_list(SimpleNamespace(denoising_step_list=STEPS + [0], t2v=False,
                                                   warp_denoising_step=False), dev)
    pipe.num_transformer_blocks, pipe.num_heads = 30, 12
    pipe.height, pipe.width = H // 16 * 2, W // 16 * 2
    pipe.frame_seq_length = (H // 16) * (W // 16)
    pipe.num_kv_cache = NUM_KV
    pipe.kv_cache_length = pipe.frame_seq_length * NUM_KV
    pipe.num_sink_tokens, pipe.adapt_sink_threshold = SINKS, ADAPT
    pipe.conditional_dict = pipe.kv_cache1 = pipe.hidden_states = pipe.block_x = None
    pipe.args = None
    pipe.num_frame_per_block = 1
    for blk in dit.blocks:
        blk.self_attn.evict_idx = None  # a fresh model's state
    mgr = SingleGPUInferencePipeline.__new__(SingleGPUInferencePipeline)
    mgr.pipeline, mgr.config, mgr.device = pipe, SimpleNamespace(normalize_latents=False), dev
    mgr.profile, mgr.encode_fps_list, mgr.decode_fps_list = False, [], []
    mgr.processed, mgr.processed_offset, mgr.base_chunk_size, mgr.t_refresh = 0, 3, 4, REFRESH
    return pipe, mgr


def sync(dev):
    if dev != "cpu":
        torch.cuda.synchronize()


def run(dtype, tag, dev, vae_dtype=None, vae_dev=None):
    vae_dtype, vae_dev = vae_dtype or dtype, vae_dev or dev
    pipe, mgr = build(dtype, dev)
    mgr.reset_stream_state(reset_vae_flags=True)
    vid = video.to(dev, dtype)
    fsl = pipe.frame_seq_length
    num_steps = len(pipe.denoising_step_list)
    noise_scale, init_ns = NS0, NS0
    stream_start = stream_end = 0
    processed = outputs = 0
    plan = [(0, 5, 0, fsl * 2)]
    s, e, cs, ce = 0, 5, 0, fsl * 2
    while True:
        s, e = e, e + 4
        if e > T:
            break
        cs, ce = ce, ce + fsl
        plan.append((s, e, cs, ce))
    plan += [None] * (num_steps - 1)  # noise-only chunks draining the stream batch
    times = []
    for ci, p in enumerate(plan):
        sync(dev)
        t0 = time.time()
        current_step = None
        last_only = ci > 0
        if p is not None:
            start_idx, end_idx, cur_start, cur_end = p
            if start_idx != 0:
                noise_scale, current_step = compute_noise_scale_and_step(vid, end_idx, 4, noise_scale, init_ns)
            lat = mgr._timed_stream_encode(vid[:, :, start_idx:end_idx].to(vae_dev, vae_dtype)).to(dev)
            if tag == "f32":
                rec[f"chunk{ci}.latents"] = keep(lat)
                rec[f"chunk{ci}.noise_scale"] = torch.tensor([noise_scale], dtype=torch.float64)
                rec[f"chunk{ci}.current_step"] = torch.tensor([-1 if current_step is None else current_step])
            lat = lat.transpose(2, 1).contiguous().to(dtype)
        else:
            lat = None  # run_inference past the clip: pure noise
        if lat is None:
            noisy = torch.randn_like(torch.zeros(1, 1, 16, pipe.height, pipe.width, device=dev, dtype=dtype))
        else:
            noisy = torch.randn_like(lat) * noise_scale + lat * (1 - noise_scale)
        if ci == 0:
            denoised = pipe.prepare(text_prompts=[PROMPT], device=dev, dtype=dtype, block_mode="input", noise=noisy,
                                    current_start=cur_start, current_end=cur_end, batch_denoise=True)
            stream_start, stream_end = cur_end, cur_end + fsl
        else:
            if stream_start // fsl >= mgr.t_refresh:
                stream_start = pipe.kv_cache_length - fsl
                stream_end = stream_start + fsl
            c0, c1 = stream_start, stream_end
            stream_start, stream_end = stream_end, stream_end + fsl
            denoised = pipe.inference_stream(noise=noisy, current_start=c0, current_end=c1,
                                             current_step=current_step)
            processed += 1
            if processed < num_steps:
                continue
        dec = denoised[[-1]] if last_only else denoised
        frames = mgr._decode_video_array(denoised.to(vae_dev, vae_dtype), last_frame_only=last_only)
        sync(dev)
        times.append(time.time() - t0)
        sfx = "" if tag == "f32" else "_bf16"
        rec[f"out{outputs}.latents{sfx}"] = keep(dec)
        rec[f"out{outputs}.frames{sfx}"] = torch.from_numpy(frames.copy())
        outputs += 1
        print(f"{tag} chunk {ci}: output {outputs - 1} ({frames.shape[0]} frames) in {times[-1]:.1f} s, "
              f"noise scale {noise_scale:.4f}, step {current_step}", flush=True)
    del pipe.kv_cache1, pipe.crossattn_cache, pipe.hidden_states
    torch.cuda.empty_cache()
    return len(plan), outputs, times


def save_video(name, sfx, n):
    try:  # a convenience
        from diffusers.utils import export_to_video
        import numpy as np
        v = np.concatenate([rec[f"out{k}.frames{sfx}"].numpy() for k in range(n)])
        export_to_video(list(v), os.path.join(out, name), fps=16)
    except Exception as e:
        print("no mp4:", e)


def save_meta():
    with open(os.path.join(out, "sdv2.ref.json"), "w") as f:
        json.dump(meta, f, indent=1)


if not BF16_ONLY:
    recording = True
    torch.manual_seed(0)
    nchunks, nout, times32 = run(torch.float32, "f32", dev32)
    recording = False
    refreshes = sum(int(((sims[i] + sims[i + 1]) / 2).min() < ADAPT) for i in range(0, len(sims), 2))
    rec["counts"] = torch.tensor([nchunks, nout, len(draws), len(calls), len(sims) // 2, refreshes, len(shifts)])
    for i, d in enumerate(draws):
        rec[f"noise{i}"] = d
    for k, c in enumerate(calls):
        for n, v in c.items():
            rec[f"call{k}.{n}"] = v
    ev = [blk.self_attn.evict_idx for blk in dit.blocks[:1]]
    print(f"f32: {nchunks} chunks, {nout} outputs, {len(draws)} draws, {len(calls)} DiT calls, "
          f"{len(sims) // 2} sink checks, {refreshes} refreshes, {len(shifts)} realigned; layer 0 evict {ev}",
          flush=True)
    meta.update({"outputs": nout, "dit_calls": len(calls), "seconds_f32": times32, "f32_device": dev32,
                 "torch": torch.__version__, "gpu": torch.cuda.get_device_name()})
    save_file({k: v.contiguous() for k, v in rec.items()}, os.path.join(out, "sdv2.ref.safetensors"))
    save_meta()
    save_video("sdv2_ref.mp4", "", nout)
    print("f32 saved", flush=True)
else:
    counts = rec["counts"].tolist()
    nout = counts[1]
    draws = [rec[f"noise{i}"] for i in range(counts[2])]

# --- the release's BF16 run from the same draws ---------------------------------------------
# Without BF16 convolutions (cuDNN before sm_80) the VAE runs at F32 on the CPU (on a 16 GB
# GPU its activations do not fit beside the DiT and its cache): its inputs are rounded to
# BF16 as the release's are, its output cast back.
vae16 = torch.cuda.get_device_capability()[0] >= 8
vae_dtype, vae_dev = (torch.bfloat16, dev) if vae16 else (torch.float32, "cpu")
dit.to(dev, torch.bfloat16)
vw.model.to(vae_dev, vae_dtype)
replay = list(draws)
_, _, times16 = run(torch.bfloat16, "bf16", dev, vae_dtype, vae_dev)
assert not replay, f"{len(replay)} draws left"


def rel_rms(a, b):
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


drift = []
for k in range(nout):
    lat_d = rel_rms(rec[f"out{k}.latents_bf16"], rec[f"out{k}.latents"])
    fr = (rec[f"out{k}.frames_bf16"] - rec[f"out{k}.frames"]).abs()
    drift.append({"latents_rel_rms": lat_d, "frames_mean_abs": float(fr.mean()), "frames_max_abs": float(fr.max())})
    print(f"bf16 vs f32 output {k}: latents {lat_d:.4g}, frames mean {fr.mean():.4g} max {fr.max():.4g}")
meta.update({"bf16_drift": drift, "seconds_bf16": times16, "bf16_vae": vae16})
save_file({k: v.contiguous() for k, v in rec.items() if k.endswith("_bf16")}, os.path.join(out, "sdv2_bf16.ref.safetensors"))
save_meta()
save_video("sdv2_ref_bf16.mp4", "_bf16", nout)
print("done", flush=True)
