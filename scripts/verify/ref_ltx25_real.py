#!/usr/bin/env python3
"""Real-weight LTX-2.5 reference for diffusion/ltx25_real_test.go: diffusers'
LTX2Pipeline (0.42.1) on Lightricks/LTX-2.5-Diffusers (gated: accept its
licence on the Hub first), BF16 on CUDA, text to video with its soundtrack:
the repo's default (distilled) transformer with the model card's recipe
(DISTILLED_SIGMA_VALUES, no guidance, the scheduler's sigmas unshifted),
the duration head picking the length (num_frames None, between
MIN_SECONDS and MAX_SECONDS), MOTION_SPEED conditioning the positions;
then the latents are decoded by the diffusion decoder
(LTX2VideoDiffusionDecodePipeline, one step, untiled, NATTEN's kernels
as the card's diffusion-decode example sets: the default FlexAttention
processor materialises the full score matrix).
Downloads about 116 GB (the repo without transformer_full/,
prompt_enhancer/ and the upsamplers).

    python -I scripts/verify/ref_ltx25_real.py <out_dir> [repo or folder]

Environment: PROMPT, SEED (default 42; CPU torch.Generator), SIZE (WxH,
default 768x512), FPS (24), MIN_SECONDS (1), MAX_SECONDS (default 2, to
keep the run small and the untiled decode in memory),
MOTION_SPEED (1), MAX_SEQ (1024), LTX_OFFLOAD=1 (model CPU offload),
LTX_DECODER_PROC (natten, default: LTX2VideoVaeNeighborhoodNattenProcessor,
which fetches NATTEN's kernels from the Hub; flex: diffusers' default),
LTX_REF_DIAG=1 (not with LTX_OFFLOAD: scripts/verify/ltx2_23_diag.py's
second pass, ref_diag.safetensors: every step's transformer call again with
F32 activations, and the whole run again with F32 activations from the same
draws, the free run's yardstick; see that file).

Writes <out_dir>/ref.safetensors and ref.json:
  noise, audio_noise    the pipeline's draws, (1, 128, f, h, w) and
                        (1, 8, L, 16), not normalised
  decoder_noise         the diffusion decoder's draw (1, 3, F, H, W)
  ids                   the prompt's Gemma 4 token ids (<bos> first, the
                        left padding dropped)
  conn_video, conn_audio  the text connectors' outputs (1, MAX_SEQ, D)
  step<i>, audio_step<i>  the packed video and audio latents after step i + 1
  latents               the de-normalised latents (1, 128, f, h, w)
  video                 (1, 3, F, H, W) in [0, 1]
  wav                   the waveform (1, channels, samples)
meta: frames (the duration head's pick), seconds, fps, motion_speed and
the sigmas.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import port_real_common as c  # noqa: E402
import torch  # noqa: E402

DISTILLED = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875]
NO_GUIDANCE = dict(guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0, guidance_rescale=0.0, audio_guidance_scale=1.0,
                   audio_stg_scale=0.0, audio_modality_scale=1.0, audio_guidance_rescale=0.0)


def main(out_dir, repo):
    from diffusers import FlowMatchEulerDiscreteScheduler, LTX2Pipeline
    from diffusers.models.autoencoders import ltx2_diffusion_decoder as ddm
    from diffusers.pipelines.ltx2 import pipeline_ltx2 as pl
    from diffusers.pipelines.ltx2.pipeline_ltx2_diffusion_decode import LTX2VideoDiffusionDecodePipeline
    from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
    assert list(DISTILLED_SIGMA_VALUES) == DISTILLED, DISTILLED_SIGMA_VALUES

    W, H = c.size((768, 512))
    FPS = float(os.environ.get("FPS", "24"))
    MIN_S = float(os.environ.get("MIN_SECONDS", "1"))
    MAX_S = float(os.environ.get("MAX_SECONDS", "2"))
    MOTION = float(os.environ.get("MOTION_SPEED", "1"))
    L = int(os.environ.get("MAX_SEQ", "1024"))
    os.makedirs(out_dir, exist_ok=True)

    # From the snapshot of only these files: given the repo id, from_pretrained
    # fetches the whole repo (174 GB with transformer_full/, prompt_enhancer/
    # and the upsamplers).
    local = c.fetch(repo, ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "processor/*", "connectors/*",
                           "transformer/*", "vae/*", "audio_vae/*", "vocoder/*", "duration_head/*", "diffusion_decoder/*"])
    t0 = time.time()
    pipe = LTX2Pipeline.from_pretrained(local, torch_dtype=torch.bfloat16, prompt_enhancer=None)
    assert getattr(pipe, "duration_head", None) is not None, "no duration_head in the pipeline"
    dec = ddm.LTX2VideoDiffusionDecoderModel.from_pretrained(local, subfolder="diffusion_decoder",
                                                            torch_dtype=torch.bfloat16)
    if os.environ.get("LTX_DECODER_PROC", "natten") == "natten":
        dec.set_attn_processor(ddm.LTX2VideoVaeNeighborhoodNattenProcessor())
    dpipe = LTX2VideoDiffusionDecodePipeline(diffusion_decoder=dec, scheduler=pipe.scheduler, vae=pipe.vae)
    if os.environ.get("LTX_OFFLOAD") == "1":
        pipe.enable_model_cpu_offload()
        dpipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
        dpipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    load_s = time.time() - t0
    sch = pipe.scheduler.config
    assert not sch.get("use_dynamic_shifting") and sch.get("shift", 1.0) == 1.0 and not sch.get("shift_terminal"), \
        f"not the distilled scheduler (Light runs these sigmas unshifted): {dict(sch)}"

    tok = pipe.tokenizer
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ti = tok([c.PROMPT.strip()], padding="max_length", max_length=L, truncation=True, add_special_tokens=True,
             return_tensors="pt")
    ids = ti.input_ids[0][ti.attention_mask[0].bool()]

    draws, ddraws, conn, secs = [], [], [], []
    orig_randn, orig_drandn = pl.randn_tensor, ddm.randn_tensor

    def randn(*a, **k):
        x = orig_randn(*a, **k)
        draws.append(x.detach().float().cpu().clone())
        return x

    def drandn(*a, **k):
        x = orig_drandn(*a, **k)
        ddraws.append(x.detach().float().cpu().clone())
        return x

    pl.randn_tensor, ddm.randn_tensor = randn, drandn
    pipe.connectors.register_forward_hook(lambda m, i, o: conn.append((o[0].float().cpu(), o[1].float().cpu())))
    pipe.duration_head.register_forward_hook(lambda m, i, o: secs.append(float(o.float().flatten()[0])))

    diag = os.environ.get("LTX_REF_DIAG") == "1" and os.environ.get("LTX_OFFLOAD") != "1"
    if diag:
        import ltx2_23_diag
        calls, diag_hook = ltx2_23_diag.capture(pipe)

    def generate():  # the reference run; the diag's free runs repeat it from the same seeds
        lat, alat = pipe(prompt=c.PROMPT, height=H, width=W, num_frames=None, min_seconds=MIN_S, max_seconds=MAX_S,
                         frame_rate=FPS, motion_speed=MOTION, num_inference_steps=len(DISTILLED), sigmas=DISTILLED,
                         max_sequence_length=L, generator=torch.Generator().manual_seed(c.SEED),
                         output_type="latent", return_dict=False, **NO_GUIDANCE)
        return lat, alat

    def decode(lat, alat):
        vid = dpipe(latents=lat, generator=torch.Generator().manual_seed(c.SEED + 1), output_type="pt",
                    return_dict=False, denormalize=False)[0]
        wav = pipe.vocoder(pipe.audio_vae.decode(alat.to(pipe.audio_vae.dtype), return_dict=False)[0])
        return vid, wav

    rec = c.Steps(FlowMatchEulerDiscreteScheduler)  # the video step, then the audio scheduler's, every iteration
    c.sync()
    t0 = time.time()
    with torch.no_grad():
        lat, alat = generate()
        rec.restore()
        vid, wav = decode(lat, alat)
    c.sync()
    gen_s = time.time() - t0
    pl.randn_tensor, ddm.randn_tensor = orig_randn, orig_drandn

    out = {"noise": draws[0], "audio_noise": draws[1], "decoder_noise": ddraws[0]}
    xs, stamps = rec.xs, rec.stamps
    assert len(xs) % 2 == 0, len(xs)
    rec.xs, rec.stamps = xs[0::2], stamps[1::2]
    for i, a in enumerate(xs[1::2]):
        out[f"audio_step{i}"] = a
    out["ids"] = ids
    out["conn_video"], out["conn_audio"] = conn[0]
    out["latents"] = lat.float()
    out["video"] = vid.float().permute(0, 2, 1, 3, 4).contiguous()  # (B, F, C, H, W) -> (B, C, F, H, W)
    out["wav"] = wav.float()
    out["image"] = out["video"][:, :, 0]
    frames = out["video"].shape[2]
    meta = dict(model="ltx25", repo=repo, prompt=c.PROMPT, width=W, height=H, frames=frames, fps=FPS,
                motion_speed=MOTION, min_seconds=MIN_S, max_seconds=MAX_S, seconds=secs[0] if secs else None,
                steps=len(rec.xs), max_seq=L, seed=c.SEED, sigmas=DISTILLED, load_s=load_s, generate_s=gen_s)
    print("frames", frames, "seconds", meta["seconds"], "steps recorded", len(rec.xs), "video",
          tuple(out["video"].shape), "wav", tuple(out["wav"].shape))
    pres = list(rec.pres)
    c.save(out_dir, out, meta, rec, t0)
    if diag:
        def run_again():
            v, w = decode(*generate())
            return v.float().permute(0, 2, 1, 3, 4).contiguous().cpu(), w.float().cpu()
        ltx2_23_diag.run(pipe, calls, diag_hook, out_dir, pres, run_again)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "Lightricks/LTX-2.5-Diffusers")
