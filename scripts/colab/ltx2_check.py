#!/usr/bin/env python3
"""LTX-2 real-weight references (Colab A100) for diffusion/ltx2_real_test.go.

    python scripts/colab/ltx2_check.py <out_dir>

Downloads what LTX2Pipeline reads from Lightricks/LTX-2 (~90 GB: the Gemma 3
12B text encoder at F32 (its model-* shards only), the 19B DiT at BF16,
connectors, VAEs, vocoder) to <out_dir>/pipe and runs diffusers at BF16 (TF32
off) with the components moved to the GPU one at a time:

  1. the prompt / negative token ids, the prompt's stacked Gemma states
     (its own tokens) and both prompts' connector outputs;
  2. transformer forwards at t = 1000 on saved noise (the conditional
     prompt; with and without isolate_modalities);
  3. LTX2Pipeline text-to-video + audio at LTX2_WIDTH x LTX2_HEIGHT x
     LTX2_FRAMES (512 x 320 x 25), LTX2_STEPS (8) steps, the default guidance
     (CFG 3 / audio 7, modality 3, rescale 0.7; STG off: a no-op pass on
     LTX-2's blocks) from saved noise: denormalised video and audio latents,
     the video in [0, 1] and the waveform.

<out_dir>/ltx2.ref.safetensors holds the tensors, ltx2.ref.json the settings
and timings. Then, with Light on the same machine:

    LIGHT_LTX2_REF=<out_dir> go test ./diffusion -run TestLTX2RealMatchesDiffusers -v -timeout 3h
"""
import json, os, sys, time

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from diffusers import LTX2Pipeline

REPO = os.environ.get("LTX2_REPO", "Lightricks/LTX-2")
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
dev = "cuda"
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
W = int(os.environ.get("LTX2_WIDTH", 512))
H = int(os.environ.get("LTX2_HEIGHT", 320))
NF = int(os.environ.get("LTX2_FRAMES", 25))
STEPS = int(os.environ.get("LTX2_STEPS", 8))
FPS = 24.0
SEED = 1234
PROMPT = ("A red fox trotting through fresh snow in a birch forest at sunrise, its breath steaming; "
          "birds chirp and the snow crunches under its paws. Cinematic, shallow depth of field.")
NEG = "worst quality, inconsistent motion, blurry, jittery, distorted"
L = 1024
pats = ["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/config.json",
        "text_encoder/generation_config.json", "text_encoder/model*", "connectors/*", "transformer/*", "vae/*",
        "audio_vae/*", "vocoder/*"]
t0 = time.time()
local = snapshot_download(REPO, local_dir=os.path.join(out, "pipe"), allow_patterns=pats)
print(f"download {time.time() - t0:.0f} s", flush=True)
timings = {}

pipe = LTX2Pipeline.from_pretrained(local, torch_dtype=torch.bfloat16)
tok = pipe.tokenizer
ids = tok(PROMPT.strip(), add_special_tokens=True).input_ids
neg = tok(NEG.strip(), add_special_tokens=True).input_ids
print("ids", len(ids), ids[:8], "neg", len(neg), flush=True)

ref = {}
f32 = lambda t: t.detach().float().cpu().contiguous()
with torch.no_grad():
    pipe.text_encoder.to(dev)
    t0 = time.time()
    pe, pm, ne, nm = pipe.encode_prompt(PROMPT, NEG, do_classifier_free_guidance=True, max_sequence_length=L,
                                        device=dev)
    torch.cuda.synchronize()
    timings["encode"] = time.time() - t0
    ref["states"] = f32(pe[0, L - len(ids):])
    pipe.text_encoder.to("cpu")
    del pipe.text_encoder
    pipe.text_encoder = None
    torch.cuda.empty_cache()
    pipe.connectors.to(dev)
    cv, ca, cm = pipe.connectors(torch.cat([ne, pe]), torch.cat([nm, pm]), padding_side="left")
    ref["conn_video"], ref["conn_audio"] = f32(cv), f32(ca)
    pipe.connectors.to("cpu")
    assert bool((cm == 1).all()), "connector mask not all ones"

    lf, lh, lw = (NF - 1) // 8 + 1, H // 32, W // 32
    alen = round(NF / FPS * 16000 / 160 / 4)
    g = torch.Generator("cpu").manual_seed(SEED)
    noise = torch.randn((1, 128, lf, lh, lw), generator=g)
    anoise = torch.randn((1, 8, alen, 16), generator=g)
    ref["noise"], ref["audio_noise"] = noise, anoise

    pipe.transformer.to(dev)
    tr = pipe.transformer
    vtok = LTX2Pipeline._pack_latents(noise).to(dev, torch.bfloat16)
    atok = LTX2Pipeline._pack_audio_latents(anoise).to(dev, torch.bfloat16)
    vc = tr.rope.prepare_video_coords(1, lf, lh, lw, dev, fps=FPS)
    ac = tr.audio_rope.prepare_audio_coords(1, alen, dev)
    t1 = torch.tensor([1000.0], device=dev)
    for iso in (False, True):
        torch.cuda.synchronize()
        t0 = time.time()
        fv, fa = tr(hidden_states=vtok, audio_hidden_states=atok, encoder_hidden_states=cv[1:],
                    audio_encoder_hidden_states=ca[1:], timestep=t1, sigma=t1, encoder_attention_mask=cm[1:],
                    audio_encoder_attention_mask=cm[1:], num_frames=lf, height=lh, width=lw, fps=FPS,
                    audio_num_frames=alen, video_coords=vc, audio_coords=ac, isolate_modalities=iso,
                    use_cross_timestep=True, return_dict=False)
        torch.cuda.synchronize()
        timings["forward_iso" if iso else "forward"] = time.time() - t0
        sfx = "_iso" if iso else ""
        ref["fwd_video" + sfx], ref["fwd_audio" + sfx] = f32(fv), f32(fa)
    del vtok, atok
    pipe.vae.to(dev)
    pipe.audio_vae.to(dev)
    pipe.vocoder.to(dev)
    print("gpu GiB after load", torch.cuda.max_memory_allocated() / 2**30, flush=True)
    kw = dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
              height=H, width=W, num_frames=NF, frame_rate=FPS, num_inference_steps=STEPS, guidance_scale=3.0,
              stg_scale=0.0, audio_stg_scale=0.0, modality_scale=3.0, audio_guidance_scale=7.0, guidance_rescale=0.7,
              max_sequence_length=L, return_dict=False)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    lat, alat = pipe(output_type="latent", generator=torch.Generator("cpu").manual_seed(SEED), **kw)
    torch.cuda.synchronize()
    timings["pipeline_latents"] = time.time() - t0
    timings["pipeline_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    ref["latents"], ref["audio_latents"] = f32(lat), f32(alat)
    t0 = time.time()
    vid, wav = pipe(output_type="pt", generator=torch.Generator("cpu").manual_seed(SEED), **kw)
    torch.cuda.synchronize()
    timings["pipeline_full"] = time.time() - t0
    ref["video"] = f32(vid.permute(0, 2, 1, 3, 4))  # (1, 3, F, H, W) in [0, 1]
    ref["wav"] = f32(wav)

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ltx2.ref.safetensors"))
json.dump({"repo": REPO, "prompt": PROMPT, "negative": NEG, "ids": ids, "neg_ids": neg, "width": W, "height": H,
           "frames": NF, "fps": FPS, "steps": STEPS, "seed": SEED, "L": L, "audio_frames": alen,
           "timings": timings, "torch": torch.__version__, "gpu": torch.cuda.get_device_name()},
          open(os.path.join(out, "ltx2.ref.json"), "w"), indent=1)
print(json.dumps(timings), flush=True)
