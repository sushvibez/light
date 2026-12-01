#!/usr/bin/env python3
"""LTX-2 real-weight references for diffusion/ltx2_real_test.go (Colab: an
A100 / G4, or a High-RAM CPU runtime with LTX2_DEVICE=cpu and small sizes).

    python scripts/colab/ltx2_check.py <out_dir>

Downloads what LTX2Pipeline reads from Lightricks/LTX-2 (~90 GB: the Gemma 3
12B text encoder at F32 (its model-* shards only), the 19B DiT at BF16,
connectors, VAEs, vocoder) to <out_dir>/pipe and runs diffusers at BF16 (TF32
off) in two phases so that host memory holds one large model at a time
(50 GB is enough): the text encoder alone, then the rest.

  1. the prompt / negative token ids, the prompt's stacked Gemma states
     (its own tokens) and both prompts' connector outputs;
  2. transformer forwards at t = 1000 on saved noise (the conditional
     prompt; with and without isolate_modalities);
  3. LTX2Pipeline text-to-video + audio at LTX2_WIDTH x LTX2_HEIGHT x
     LTX2_FRAMES (512 x 320 x 25), LTX2_STEPS (8) steps, LTX2_SEQ (1024)
     text tokens, the default guidance (CFG 3 / audio 7, modality 3,
     rescale 0.7; STG off: a no-op pass on LTX-2's blocks) from saved noise:
     denormalised video and audio latents, the video in [0, 1] and the
     waveform.

On a GPU under 48 GB (an L4; LTX2_OFFLOAD=0/1 overrides) the text encoder
(leaf level) and the DiT (block level) run with diffusers' group offload on
a CUDA stream instead of moving to the GPU whole.

<out_dir>/ltx2.ref.safetensors holds the tensors, ltx2.ref.json the settings
and timings. Then, with Light on the same machine:

    LIGHT_LTX2_REF=<out_dir> go test ./diffusion -run TestLTX2RealMatchesDiffusers -v -timeout 3h
"""
import gc, json, os, sys, time

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from diffusers import LTX2Pipeline

REPO = os.environ.get("LTX2_REPO", "Lightricks/LTX-2")
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
dev = os.environ.get("LTX2_DEVICE", "cuda")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
W = int(os.environ.get("LTX2_WIDTH", 512))
H = int(os.environ.get("LTX2_HEIGHT", 320))
NF = int(os.environ.get("LTX2_FRAMES", 25))
STEPS = int(os.environ.get("LTX2_STEPS", 8))
L = int(os.environ.get("LTX2_SEQ", 1024))
FPS = 24.0
SEED = 1234
PROMPT = ("A red fox trotting through fresh snow in a birch forest at sunrise, its breath steaming; "
          "birds chirp and the snow crunches under its paws. Cinematic, shallow depth of field.")
NEG = "worst quality, inconsistent motion, blurry, jittery, distorted"
pats = ["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/config.json",
        "text_encoder/generation_config.json", "text_encoder/model*", "connectors/*", "transformer/*", "vae/*",
        "audio_vae/*", "vocoder/*"]
t0 = time.time()
local = snapshot_download(REPO, local_dir=os.path.join(out, "pipe"), allow_patterns=pats)
print(f"download {time.time() - t0:.0f} s", flush=True)
timings = {}
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
OFFLOAD = dev == "cuda" and os.environ.get(
    "LTX2_OFFLOAD", "1" if torch.cuda.get_device_properties(0).total_memory < 48e9 else "0") == "1"


def place(m, level):
    if not OFFLOAD:
        m.to(dev)
        return
    from diffusers.hooks import apply_group_offloading
    apply_group_offloading(m, onload_device=torch.device(dev), offload_device=torch.device("cpu"), offload_type=level,
                           num_blocks_per_group=1 if level == "block_level" else None, use_stream=True,
                           low_cpu_mem_usage=True)


f32 = lambda t: t.detach().float().cpu().contiguous()
ref = {}

# Phase 1: the text encoder alone.
pipe = LTX2Pipeline.from_pretrained(local, transformer=None, vae=None, audio_vae=None, vocoder=None,
                                    torch_dtype=torch.bfloat16)
tok = pipe.tokenizer
ids = tok(PROMPT.strip(), add_special_tokens=True).input_ids
neg = tok(NEG.strip(), add_special_tokens=True).input_ids
print("ids", len(ids), ids[:8], "neg", len(neg), flush=True)
with torch.no_grad():
    place(pipe.text_encoder, "leaf_level")
    t0 = time.time()
    pe, pm, ne, nm = pipe.encode_prompt(PROMPT, NEG, do_classifier_free_guidance=True, max_sequence_length=L,
                                        device=dev)
    sync()
    timings["encode"] = time.time() - t0
    ref["states"] = f32(pe[0, L - len(ids):])
    pe, pm, ne, nm = pe.cpu(), pm.cpu(), ne.cpu(), nm.cpu()
del pipe
gc.collect()
if dev == "cuda":
    torch.cuda.empty_cache()
print("phase 1 done", timings, flush=True)

# Phase 2: connectors, transformer, VAEs.
pipe = LTX2Pipeline.from_pretrained(local, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16)
with torch.no_grad():
    pe, pm, ne, nm = pe.to(dev), pm.to(dev), ne.to(dev), nm.to(dev)
    pipe.connectors.to(dev)
    cv, ca, cm = pipe.connectors(torch.cat([ne, pe]), torch.cat([nm, pm]), padding_side="left")
    ref["conn_video"], ref["conn_audio"] = f32(cv), f32(ca)
    assert bool((cm == 1).all()), "connector mask not all ones"

    lf, lh, lw = (NF - 1) // 8 + 1, H // 32, W // 32
    alen = round(NF / FPS * 16000 / 160 / 4)
    g = torch.Generator("cpu").manual_seed(SEED)
    noise = torch.randn((1, 128, lf, lh, lw), generator=g)
    anoise = torch.randn((1, 8, alen, 16), generator=g)
    ref["noise"], ref["audio_noise"] = noise, anoise

    place(pipe.transformer, "block_level")
    tr = pipe.transformer
    vtok = LTX2Pipeline._pack_latents(noise).to(dev, torch.bfloat16)
    atok = LTX2Pipeline._pack_audio_latents(anoise).to(dev, torch.bfloat16)
    vc = tr.rope.prepare_video_coords(1, lf, lh, lw, dev, fps=FPS)
    ac = tr.audio_rope.prepare_audio_coords(1, alen, dev)
    t1 = torch.tensor([1000.0], device=dev)
    for iso in (False, True):
        sync()
        t0 = time.time()
        fv, fa = tr(hidden_states=vtok, audio_hidden_states=atok, encoder_hidden_states=cv[1:],
                    audio_encoder_hidden_states=ca[1:], timestep=t1, sigma=t1, encoder_attention_mask=cm[1:],
                    audio_encoder_attention_mask=cm[1:], num_frames=lf, height=lh, width=lw, fps=FPS,
                    audio_num_frames=alen, video_coords=vc, audio_coords=ac, isolate_modalities=iso,
                    use_cross_timestep=True, return_dict=False)
        sync()
        timings["forward_iso" if iso else "forward"] = time.time() - t0
        sfx = "_iso" if iso else ""
        ref["fwd_video" + sfx], ref["fwd_audio" + sfx] = f32(fv), f32(fa)
        print("forward", sfx, timings, flush=True)
    del vtok, atok
    pipe.vae.to(dev)
    pipe.audio_vae.to(dev)
    pipe.vocoder.to(dev)
    if dev == "cuda":
        print("gpu GiB after load", torch.cuda.max_memory_allocated() / 2**30, flush=True)
        torch.cuda.reset_peak_memory_stats()
    kw = dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
              height=H, width=W, num_frames=NF, frame_rate=FPS, num_inference_steps=STEPS, guidance_scale=3.0,
              stg_scale=0.0, audio_stg_scale=0.0, modality_scale=3.0, audio_guidance_scale=7.0, guidance_rescale=0.7,
              max_sequence_length=L, return_dict=False)
    # One run: the denoised latents through the step callback (packed,
    # normalised; de-normalised here as output_type="latent" would), the
    # decoded video and waveform from the return value.
    last = {}

    def grab(p, i, t, kw_):
        last["latents"] = kw_["latents"]
        return {}

    sync()
    t0 = time.time()
    vid, wav = pipe(output_type="pt", generator=torch.Generator("cpu").manual_seed(SEED),
                    callback_on_step_end=grab, callback_on_step_end_tensor_inputs=["latents"], **kw)
    sync()
    timings["pipeline"] = time.time() - t0
    if dev == "cuda":
        timings["pipeline_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    lat = LTX2Pipeline._unpack_latents(last["latents"], lf, lh, lw)
    lat = LTX2Pipeline._denormalize_latents(lat, pipe.vae.latents_mean, pipe.vae.latents_std)
    ref["latents"] = f32(lat)
    ref["video"] = f32(vid.permute(0, 2, 1, 3, 4))  # (1, 3, F, H, W) in [0, 1]
    ref["wav"] = f32(wav)

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ltx2.ref.safetensors"))
json.dump({"repo": REPO, "prompt": PROMPT, "negative": NEG, "ids": ids, "neg_ids": neg, "width": W, "height": H,
           "frames": NF, "fps": FPS, "steps": STEPS, "seed": SEED, "L": L, "audio_frames": alen, "device": dev,
           "timings": timings, "offload": OFFLOAD, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name() if dev == "cuda" else "cpu"},
          open(os.path.join(out, "ltx2.ref.json"), "w"), indent=1)
print(json.dumps(timings), flush=True)
