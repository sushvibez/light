#!/usr/bin/env python3
"""Real-weight LTX-2.3 references for diffusion/ltx2_23_real_test.go:
diffusers' LTX2Pipeline (0.42.1) on diffusers/LTX-2.3-Distilled-Diffusers,
BF16 on CUDA, text to video with its soundtrack, the distilled recipe
(DISTILLED_SIGMA_VALUES, no guidance, the scheduler's sigmas unshifted).
Three modes, one per check:

  one       (this script) one pass at SIZE: the 8 distilled steps
  spatial   (ref_ltx2_23_up_real.py) the two-stage recipe of diffusers'
            LTX-2 docs: the pass at half SIZE with output_type="latent",
            LTX2LatentUpsamplePipeline with ltx-2.3-spatial-upscaler-x2,
            then LTX2Pipeline(latents=upsampled, audio_latents=stage 1's,
            sigmas=STAGE_2_DISTILLED_SIGMA_VALUES, noise_scale=its first)
  temporal  (ref_ltx2_23_tup_real.py) the temporal recipe: the pass at
            (FRAMES - 1) / 2 + 1 frames and half the frame rate, the
            temporal upscaler x2 (2F - 1 latent frames), the same
            refinement at FRAMES and FPS

The upsamplers are Lightricks/LTX-2.3's original single files, converted to
diffusers here as scripts/convert_ltx2_to_diffusers.py does (the state dict
loaded strictly into LTX2LatentUpsamplerModel, saved at BF16): the spatial
config is that script's for 2.3 (mid 1024, 4 blocks a stage, plain pixel
shuffle, no rational resampler); the script has no 2.3 temporal config, so
the temporal one is found by loading strictly into the candidate configs
(that script's 2.5 one, mid 512, first). Light loads the same folders.

    python -I scripts/verify/ref_ltx2_23_real.py <out_dir> [repo or folder]

Environment: PROMPT, SEED (default 42; the pipeline's generator is a CPU
torch.Generator with that seed, stage 2 seed + 1), SIZE (WxH of the output,
default 768x512; multiples of 64 for the spatial recipe), FRAMES (default
49: 1 + 8k, and 1 + 16k for the temporal recipe), FPS (24), MAX_SEQ (the
prompt's padded length, default 1024), LTX_OFFLOAD=1 (model CPU offload
instead of the whole pipeline on the card: 64 GB at BF16),
LTX_UPSAMPLER_REPO (default Lightricks/LTX-2.3), LTX_SPATIAL_FILE (default
ltx-2.3-spatial-upscaler-x2-1.1.safetensors), LTX_TEMPORAL_FILE (default
ltx-2.3-temporal-upscaler-x2-1.0.safetensors), LTX_REF_DIAG=1 (every mode,
not with LTX_OFFLOAD; two-stage modes run both stages and the upsampler
again: ltx2_23_diag.py's second pass, ref_diag.safetensors: every
step's transformer call again with F32 activations, per-block hidden
states of step LTX_DIAG_STEP, for the teacher pass's diagnosis, and the
whole run again with F32 activations from the same draws: the free run's
yardstick).

Writes <out_dir>/ref.safetensors and ref.json:
  noise, audio_noise    the first pass's draws, (1, 128, f, h, w) and
                        (1, 8, L, 16), not normalised (LTX2Options.Latents /
                        AudioLatents)
  noise2, audio_noise2  the refinement's draws (two-stage modes), unpacked
                        the same way (LTX2TwoStage.Noise / AudioNoise)
  ids                   the prompt's Gemma 3 token ids (<bos> first, the
                        left padding dropped)
  conn_video, conn_audio  the text connectors' outputs (1, MAX_SEQ, D)
  step<i>, audio_step<i>  the packed video (1, f·h·w, 128) and audio
                        (1, L, 128) latents after step i + 1, both stages
                        numbered on
  stage1_latents, stage1_audio_latents, upsampled  (two-stage modes) the
                        de-normalised first pass and the upsampled latents
  video                 (1, 3, F, H, W) in [0, 1]
  wav                   the waveform (1, channels, samples)
"""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import port_real_common as c  # noqa: E402
import torch  # noqa: E402

DISTILLED = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875]
STAGE2 = [0.909375, 0.725, 0.421875]
NO_GUIDANCE = dict(guidance_scale=1.0, stg_scale=0.0, modality_scale=1.0, guidance_rescale=0.0, audio_guidance_scale=1.0,
                   audio_stg_scale=0.0, audio_modality_scale=1.0, audio_guidance_rescale=0.0)


def convert_upsampler(path, temporal, dst):
    """An original LTX upsampler file as a diffusers latent_upsampler folder."""
    from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
    from safetensors.torch import load_file
    if os.path.exists(os.path.join(dst, "config.json")):
        return dst
    sd = load_file(path)
    prefixes = {k.split(".", 1)[0] for k in sd}
    if len(prefixes) == 1 and next(iter(prefixes)) in ("model", "upsampler", "latent_upsampler"):
        sd = {k.split(".", 1)[1]: v for k, v in sd.items()}
    mids = [v.shape[0] for k, v in sd.items() if k.startswith("initial_conv") and k.endswith("weight")]
    blocks = len({k.split(".")[1] for k in sd if k.startswith("res_blocks.")}) or 4
    cands = []
    for mid in mids or ([512, 1024] if temporal else [1024, 512]):
        if temporal:
            cands.append(dict(in_channels=128, mid_channels=mid, num_blocks_per_stage=blocks, dims=3,
                              spatial_upsample=False, temporal_upsample=True))
        else:
            for rational in (False, True):
                cands.append(dict(in_channels=128, mid_channels=mid, num_blocks_per_stage=blocks, dims=3,
                                  spatial_upsample=True, temporal_upsample=False, rational_spatial_scale=2.0,
                                  use_rational_resampler=rational))
    errors = []
    for cfg in cands:
        m = LTX2LatentUpsamplerModel(**cfg)
        try:
            m.load_state_dict(sd, strict=True)
        except RuntimeError as e:
            errors.append(f"{cfg}: {str(e)[:300]}")
            continue
        m.to(torch.bfloat16).save_pretrained(dst, safe_serialization=True)
        print(f"{os.path.basename(path)} -> {dst}: {cfg}", flush=True)
        return dst
    raise SystemExit(f"{path}: no LTX2LatentUpsamplerModel config loads it strictly:\n" + "\n".join(errors))


def main(out_dir, repo, mode):
    from diffusers import FlowMatchEulerDiscreteScheduler, LTX2LatentUpsamplePipeline, LTX2Pipeline
    from diffusers.pipelines.ltx2 import pipeline_ltx2 as pl
    from huggingface_hub import hf_hub_download

    assert mode in ("one", "spatial", "temporal"), mode
    W, H = c.size((768, 512))
    NF = int(os.environ.get("FRAMES", "49"))
    FPS = float(os.environ.get("FPS", "24"))
    L = int(os.environ.get("MAX_SEQ", "1024"))
    if mode == "spatial" and (W % 64 or H % 64):
        raise SystemExit("the spatial recipe needs SIZE in multiples of 64")
    if mode == "temporal" and (NF - 1) % 16:
        raise SystemExit("the temporal recipe needs FRAMES = 1 + 16k")
    os.makedirs(out_dir, exist_ok=True)

    up_dir = None
    if mode != "one":
        up_repo = os.environ.get("LTX_UPSAMPLER_REPO", "Lightricks/LTX-2.3")
        temporal = mode == "temporal"
        f = os.environ.get("LTX_TEMPORAL_FILE" if temporal else "LTX_SPATIAL_FILE",
                           "ltx-2.3-temporal-upscaler-x2-1.0.safetensors" if temporal
                           else "ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
        src = f if os.path.exists(f) else hf_hub_download(up_repo, f)
        up_dir = convert_upsampler(src, temporal, os.path.join(out_dir, "temporal_latent_upsampler" if temporal
                                                                else "latent_upsampler"))

    c.fetch(repo, ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "connectors/*", "transformer/*",
                   "vae/*", "audio_vae/*", "vocoder/*"])
    t0 = time.time()
    pipe = LTX2Pipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    if os.environ.get("LTX_OFFLOAD") == "1":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    upsampler = None
    if up_dir:
        from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
        upsampler = LTX2LatentUpsamplerModel.from_pretrained(up_dir, torch_dtype=torch.bfloat16).to("cuda")
    load_s = time.time() - t0
    sch = pipe.scheduler.config
    assert not sch.get("use_dynamic_shifting") and sch.get("shift", 1.0) == 1.0 and not sch.get("shift_terminal"), \
        f"not the distilled scheduler (Light runs these sigmas unshifted): {dict(sch)}"

    # The prompt's ids as _get_gemma_prompt_embeds makes them.
    tok = pipe.tokenizer
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ti = tok([c.PROMPT.strip()], padding="max_length", max_length=L, truncation=True, add_special_tokens=True,
             return_tensors="pt")
    ids = ti.input_ids[0][ti.attention_mask[0].bool()]

    # Every draw of the pipeline (initial noise, re-noising) and the connectors' outputs.
    draws, conn = [], []
    orig_randn = pl.randn_tensor

    def randn(*a, **k):
        x = orig_randn(*a, **k)
        draws.append(x.detach().float().cpu().clone())
        return x

    pl.randn_tensor = randn
    pipe.connectors.register_forward_hook(lambda m, i, o: conn.append((o[0].float().cpu(), o[1].float().cpu())))

    diag = os.environ.get("LTX_REF_DIAG") == "1" and os.environ.get("LTX_OFFLOAD") != "1"
    if diag:
        import ltx2_23_diag
        calls, diag_hook = ltx2_23_diag.capture(pipe)
    rec = c.Steps(FlowMatchEulerDiscreteScheduler)  # the video step, then the audio scheduler's, every iteration
    common = dict(prompt=c.PROMPT, frame_rate=FPS, max_sequence_length=L, return_dict=False, **NO_GUIDANCE)
    out = {}
    stage1_steps = len(DISTILLED)
    c.sync()
    t0 = time.time()
    with torch.no_grad():
        if mode == "one":
            vid, wav = pipe(height=H, width=W, num_frames=NF, num_inference_steps=len(DISTILLED), sigmas=DISTILLED,
                            generator=torch.Generator().manual_seed(c.SEED), output_type="pt", **common)
            out["noise"], out["audio_noise"] = draws[0], draws[1]
        else:
            if mode == "spatial":
                s1 = dict(height=H // 2, width=W // 2, num_frames=NF)
                s1_fps = FPS
            else:
                s1 = dict(height=H, width=W, num_frames=(NF - 1) // 2 + 1)
                s1_fps = FPS / 2
            c1 = dict(common, frame_rate=s1_fps)
            lat, alat = pipe(num_inference_steps=len(DISTILLED), sigmas=DISTILLED, output_type="latent",
                             generator=torch.Generator().manual_seed(c.SEED), **s1, **c1)
            out["noise"], out["audio_noise"] = draws[0], draws[1]
            up = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=upsampler)(
                latents=lat, output_type="latent", return_dict=False)[0]
            out["stage1_latents"], out["stage1_audio_latents"], out["upsampled"] = lat, alat, up
            draws.clear()
            vid, wav = pipe(height=H, width=W, num_frames=NF, latents=up, audio_latents=alat,
                            num_inference_steps=len(STAGE2), sigmas=STAGE2, noise_scale=STAGE2[0],
                            generator=torch.Generator().manual_seed(c.SEED + 1), output_type="pt", **common)
            # LTX2Pipeline re-noises the packed tokens: (1, f·h·w, C) and (1, L, C·M).
            _, C, f, h, w = up.shape
            out["noise2"] = draws[0].reshape(1, f, h, w, C).permute(0, 4, 1, 2, 3).contiguous()
            out["audio_noise2"] = draws[1].unflatten(2, (alat.shape[1], -1)).transpose(1, 2).contiguous()
    c.sync()
    gen_s = time.time() - t0
    rec.restore()
    pl.randn_tensor = orig_randn

    # Split the recorded steps: even calls are the video's, odd the audio's.
    xs, stamps = rec.xs, rec.stamps
    assert len(xs) % 2 == 0, len(xs)
    rec.xs, rec.stamps = xs[0::2], stamps[1::2]
    for i, a in enumerate(xs[1::2]):
        out[f"audio_step{i}"] = a
    out["ids"] = ids
    out["conn_video"], out["conn_audio"] = conn[0]
    out["video"] = vid.float().permute(0, 2, 1, 3, 4).contiguous()  # (B, F, C, H, W) -> (B, C, F, H, W)
    out["wav"] = wav.float()
    out["image"] = out["video"][:, :, 0]
    meta = dict(model=f"ltx2_23{'' if mode == 'one' else '_' + mode}", mode=mode, repo=repo, prompt=c.PROMPT, width=W,
                height=H, frames=NF, fps=FPS, steps=len(rec.xs), stage1_steps=stage1_steps, max_seq=L, seed=c.SEED,
                sigmas=DISTILLED, stage2_sigmas=STAGE2 if mode != "one" else None,
                upsampler=os.path.basename(up_dir) if up_dir else None, load_s=load_s, generate_s=gen_s)
    print("steps recorded", len(rec.xs), "video", tuple(out["video"].shape), "wav", tuple(out["wav"].shape))
    pres = list(rec.pres)
    c.save(out_dir, out, meta, rec, t0)
    if diag:
        def run_again():  # the run again, its draws again from the same seeds
            if mode == "one":
                v, w = pipe(height=H, width=W, num_frames=NF, num_inference_steps=len(DISTILLED), sigmas=DISTILLED,
                            generator=torch.Generator().manual_seed(c.SEED), output_type="pt", **common)
            else:
                lat, alat = pipe(num_inference_steps=len(DISTILLED), sigmas=DISTILLED, output_type="latent",
                                 generator=torch.Generator().manual_seed(c.SEED), **s1, **c1)
                up = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=upsampler)(
                    latents=lat, output_type="latent", return_dict=False)[0]
                v, w = pipe(height=H, width=W, num_frames=NF, latents=up, audio_latents=alat,
                            num_inference_steps=len(STAGE2), sigmas=STAGE2, noise_scale=STAGE2[0],
                            generator=torch.Generator().manual_seed(c.SEED + 1), output_type="pt", **common)
            return v.float().permute(0, 2, 1, 3, 4).contiguous().cpu(), w.float().cpu()
        ltx2_23_diag.run(pipe, calls, diag_hook, out_dir, pres, run_again)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "diffusers/LTX-2.3-Distilled-Diffusers",
         os.environ.get("LTX_MODE", "one"))
