"""Tiny-weight reference for Vidu S3 Avatar Mini (shengshu-ai/Vidu-S3).

Usage: python -I ref_vidu_s3_avatar.py <light diffusion/testdata dir> <Vidu-S3 checkout>

Builds Vidu's own Avatar classes from <checkout>/engine with small random
configs (F32, CPU), with the CUDA-kernel stand-ins of ref_vidu_s3.py (the
Editing Mini reference, beside this script), and saves to
<testdata>/vidu-s3-avatar-tiny/:

  backbone/                   ViduS3DenseBackbone (Mini, avatar), BF16 layout
                              (W8A8 is covered by the refiner and Editing)
  refiner/, refiner_bf16/     ViduS3DenseRefiner (avatar), W8A8 (the release)
                              and BF16-layout
  audio_vae/                  DacAudioVAE's encoder (the decoder is not used)
  wav2vec/                    a transformers Wav2Vec2Model + feature extractor
  backbone_ref.safetensors    prefill + six chunks, sink 2 + window 2 chunks
                              (two evictions), two references
  refiner_ref.safetensors     the first window (head + 3 frames) and a second
  audio_ref.safetensors       _build_avatar_audio on 1.5 s of stereo audio
  avatar_ref.safetensors      one second of avatar end to end (the VAE is the
                              Editing reference's, ../vidu-s3-tiny)
  cases.json                  the configs

Vidu's i0 renoise (i0_renoise_t) is off in the release (default 0) and is not
exercised.
"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile

import torch
from safetensors.torch import load_file, save_file

torch.set_grad_enabled(False)


def load_editing_reference():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_vidu_s3.py")
    spec = importlib.util.spec_from_file_location("ref_vidu_s3", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(testdata, root):
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    ed = load_editing_reference()
    out = os.path.join(testdata, "vidu-s3-avatar-tiny")
    os.makedirs(out, exist_ok=True)
    ed.install_stubs(root)
    ed.load_module(root, "engine.transformer.base")
    ed.load_module(root, "engine.transformer.parallel")
    ed.load_module(root, "engine.transformer.modules.quantized")
    att = type(sys)("engine.transformer.modules.attention")
    att.sage_attention = ed.sage
    sys.modules[att.__name__] = att
    ed.load_module(root, "engine.transformer.modules.layers")
    ed.load_module(root, "engine.transformer.modules.dense")
    ed.load_module(root, "engine.transformer.modules.refiner")
    ed.load_module(root, "engine.transformer.models.weights")
    db = ed.load_module(root, "engine.transformer.models.dense_backbone")
    dr = ed.load_module(root, "engine.transformer.models.dense_refiner", patches=[
        ('if self.device.type != "cuda":', "if False:"),
        ("velocity = self.forward_cuda_graph(state, audio, first=first)",
         "velocity = self.forward_with_positions(state, audio, self.prepare_positions(state, audio))"),
    ])
    ed.load_module(root, "engine.video_vae.wvae.base")
    wan = ed.load_module(root, "engine.video_vae.wvae.wan2_2")
    base = sys.modules["engine.transformer.base"]
    # The DAC module imports huggingface_hub and safetensors only.
    ed.load_module(root, "engine.audio_vae.dac")
    dac_mod = sys.modules["engine.audio_vae.dac"]
    w2v_mod = ed.load_module(root, "engine.wav2vec.encoder")
    # media.py pulls the live encoder through runtime.*; only its audio
    # helpers are needed, so those two imports are cut.
    media = ed.load_module(root, "engine.apps.media", patches=[
        ("from ..runtime.contracts import model_resolution", "model_resolution = None"),
        ("from ..runtime.encoder import watermark_filter", "watermark_filter = None"),
    ])

    # Fill the audio stem's RMSNorm weight like the video one (1 + 0.2 N).
    plain_fill = ed.fill

    def fill(state):
        o = plain_fill(state)
        for k in o:
            if k.endswith("a_embed.1.weight"):
                o[k] = (1 + 0.2 * torch.randn(o[k].shape)).to(o[k].dtype)
        return o

    ed.fill = fill

    C = 16
    hidden, heads, layers, ffn = 128, 4, 2, 64  # W8A8 groups: 128 (fc1), 64
    text_dim, caption, dac_ch, speech_ch = 32, 24, 8, 32
    interp = 25 / 3
    bb_cfg = {"hidden_size": hidden, "video_channels": C, "num_attention_heads": heads, "num_layers": layers,
              "ffn_hidden_size": ffn, "gemm_backend": "bf16", "task": "avatar", "text_dim": text_dim,
              "caption_length": caption, "dac_channels": dac_ch, "rope_interpolate_factor": interp,
              "speech_channels": speech_ch, "reference_embeddings": 4}
    cases = {"channels": C, "backbone": bb_cfg}

    # ---- backbone: prefill + six chunks; sink 4 frames (2 chunks), 10 frames
    # of cache (2 rolling chunks): chunks 5 and 6 see evictions ---------------
    h, w, T = 2, 3, 7
    torch.manual_seed(10)
    prompt = torch.randn(1, 10, text_dim)
    mask = torch.ones(1, 10, dtype=torch.long)
    mask[0, 8:] = 0
    head = torch.randn(1, C, 1, h, w)
    refs = (torch.randn(1, C, 1, 2, 3), torch.randn(1, C, 1, 3, 2))
    n_audio = 8 + 25 * (T - 1)
    dac = torch.randn(1, dac_ch, n_audio)
    speech = torch.randn(1, speech_ch, n_audio)
    seed = 7
    bref = {"head": head, "prompt": prompt, "mask": mask.float(), "ref0": refs[0], "ref1": refs[1],
            "dac": dac, "speech": speech}
    # BF16 layout only: the W8A8 linears are the Editing reference's (its
    # backbone_int8), and the refiner below checks W8A8 on the audio stream.
    for tag, backend in (("bf16", "bf16"),):
        cfg = dict(bb_cfg, gemm_backend=backend)
        torch.manual_seed(1)
        m = ed.build(db, db.ViduS3DenseBackbone, cfg, os.path.join(out, "backbone"),
                     task="avatar", gemm_backend=backend, sink_frame_num=4, kv_cache_max_frames=10)
        g = torch.Generator().manual_seed(seed)
        req = base.ViduS3AvatarBackboneRequest(prompt=prompt, prompt_mask=mask, audio_ref=dac, speech_cond=speech,
                                               resolution=(16 * h, 16 * w), seed=seed, cond_video_latent=head,
                                               references=refs, mode="prefill")
        for i in range(T):
            o = m.infer(req).video_latent
            bref[f"{tag}_out{i}"] = o.clone().contiguous()
            if tag == "bf16" and i > 0:
                noise = torch.randn((3 * h * w, C), generator=g, dtype=torch.float32)
                bref[f"noise{i}"] = noise.reshape(3, h, w, C).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            req = base.ViduS3AvatarBackboneRequest(audio_ref=dac, speech_cond=speech, seed=seed, references=refs,
                                                   mode="decode")
    save_file(bref, os.path.join(out, "backbone_ref.safetensors"))
    cases["backbone_case"] = {"chunks": T, "sink_frames": 4, "cache_frames": 10, "seed": seed}

    # ---- refiner: W8A8 (the release) and BF16 layout -----------------------
    # One layer (the refiner's blocks are all alike) keeps the files small.
    rf_cfg = {"hidden_size": hidden, "video_channels": C, "num_attention_heads": heads, "num_layers": 1,
              "ffn_hidden_size": ffn, "gemm_backend": "int8", "task": "avatar",
              "upscaler_channels": 32, "upscaler_blocks": 1, "dac_channels": dac_ch, "rope_interpolate_factor": interp}
    cases["refiner"] = rf_cfg

    def refiner_noise(seed, index, shape):
        key = f"astra-windowed-refiner-v1:{seed}:{index}".encode("ascii")
        noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
        g = torch.Generator().manual_seed(noise_seed)
        return torch.randn(shape, generator=g, dtype=torch.float32)

    torch.manual_seed(12)
    rref = {"lr0": torch.randn(1, C, 4, h, w), "lr1": torch.randn(1, C, 3, h, w),
            "hr0": torch.randn(1, C, 1, 2 * h, 2 * w), "hr1": torch.randn(1, C, 1, 2 * h, 2 * w),
            "audio0": torch.randn(1, dac_ch, 25), "audio1": torch.randn(1, dac_ch, 25)}
    rseed = 5
    for f in range(1, 7):
        rref[f"noise{f}"] = refiner_noise(rseed, f, (C, 2 * h, 2 * w)).reshape(1, C, 1, 2 * h, 2 * w)
    refiners = {}
    for tag, backend in (("int8", "int8"), ("bf16", "bf16")):
        torch.manual_seed(2)
        refiner = ed.build(dr, dr.ViduS3DenseRefiner, dict(rf_cfg, gemm_backend=backend),
                           os.path.join(out, "refiner" if tag == "int8" else "refiner_bf16"),
                           task="avatar", gemm_backend=backend)
        refiners[tag] = refiner
        start = 0
        for i in range(2):
            req = base.ViduS3AvatarRefinerRequest(video_latent=rref[f"lr{i}"], audio_ref=rref[f"audio{i}"],
                                                  reference_latent=rref[f"hr{i}"], latent_start=start, seed=rseed)
            rref[f"{tag}_out{i}"] = refiner.infer(req).video_latent.contiguous()
            start += rref[f"lr{i}"].shape[2]
        refiner.reset()
    save_file(rref, os.path.join(out, "refiner_ref.safetensors"))
    cases["refiner_case"] = {"seed": rseed}

    # ---- audio: DAC VAE encoder + wav2vec2 ---------------------------------
    torch.manual_seed(13)
    enc_cfg = {"in_channels": 2, "latent_dim": 2 * dac_ch, "d_model": 2, "strides": [4, 5, 6, 8]}
    dec_cfg = {"out_channels": 2, "latent_dim": dac_ch, "channels": 16, "rates": [8, 6, 5, 4]}
    vae_cfg = {"model_type": "dac_vae", "sample_rate": 48000, "io_channels": 2, "latent_dim": dac_ch,
               "downsampling_ratio": 960, "norm_latents": True, "encoder": enc_cfg, "decoder": dec_cfg,
               "latents_mean": (0.3 * torch.randn(dac_ch)).tolist(), "latents_var": (0.5 + torch.rand(dac_ch)).tolist()}
    encw = dac_mod.DACEncoderWrapper(**enc_cfg)
    decw = dac_mod.DACDecoderWrapper(**dec_cfg)
    state = {}
    for prefix, mod in (("encoder.", encw), ("decoder.", decw)):
        for k, v in mod.state_dict().items():
            if k.endswith("alpha"):
                v = 0.5 + torch.rand(v.shape)
            elif k.endswith(("weight_g", "original0")):
                v = v * (1 + 0.2 * torch.randn(v.shape))
            elif k.endswith("bias"):
                v = 0.05 * torch.randn(v.shape)
            state[prefix + k] = v.contiguous()
    vae_dir = os.path.join(out, "audio_vae")
    os.makedirs(vae_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "config.json"), "w") as f:
            json.dump(vae_cfg, f, indent=1)
        save_file(state, os.path.join(tmp, "model.safetensors"))
        dacvae = dac_mod.DacAudioVAE(tmp, device="cpu", dtype="fp32")
    with open(os.path.join(vae_dir, "config.json"), "w") as f:
        json.dump(vae_cfg, f, indent=1)
    save_file({k: v for k, v in state.items() if k.startswith("encoder.")}, os.path.join(vae_dir, "model.safetensors"))

    torch.manual_seed(14)
    wcfg = Wav2Vec2Config(conv_dim=(8,) * 7, hidden_size=speech_ch, num_hidden_layers=2, num_attention_heads=2,
                          intermediate_size=48, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4,
                          feat_extract_norm="group", do_stable_layer_norm=False, conv_bias=False, vocab_size=8)
    wm = Wav2Vec2Model(wcfg).float().eval()
    for name, p in wm.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.copy_(0.05 * torch.randn_like(p))
    w2v_dir = os.path.join(out, "wav2vec")
    wm.save_pretrained(w2v_dir, safe_serialization=True)
    Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True,
                             return_attention_mask=False).save_pretrained(w2v_dir)
    speech_enc = w2v_mod.Wav2Vec2Encoder(w2v_dir, device="cpu", dtype="fp32")

    t = torch.arange(72000) / 48000
    wave = torch.stack((0.4 * torch.sin(2 * math.pi * 220 * t) * torch.sin(2 * math.pi * 1.3 * t),
                        0.3 * torch.sin(2 * math.pi * 330 * t + 1))) + 0.05 * torch.randn(2, 72000)
    # F16-exact values, saved as F16.
    wave = wave.unsqueeze(0).clamp(-1, 1).half().float()
    aref = {"wave": wave.half().contiguous()}
    aref["chunk_latent"] = dacvae.encode(wave[..., :24000]).contiguous()
    mono = wave.mean(dim=1)
    aref["resampled"] = w2v_mod.sinc_resample(mono, 48000, 16000).contiguous()
    aref["speech"] = speech_enc.encode(wave, 48000).contiguous()
    feats = media._build_avatar_audio(wave, 1.5, dacvae, speech_enc, torch.device("cpu"))
    aref["features"] = feats.contiguous()
    # load_audio's linear resample to 48 kHz (a 16 kHz mono file).
    aref["mono16k"] = mono[..., :3000:3].contiguous()
    aref["linear48k"] = media.resample_audio(aref["mono16k"].unsqueeze(0), 16000, 48000)[0].contiguous()
    save_file(aref, os.path.join(out, "audio_ref.safetensors"))

    # ---- one second end to end --------------------------------------------
    # validate_transformers.py's Avatar flow: the portrait encoded at the
    # backbone size (head latent) and at twice it (the refiner's first HR
    # reference), audio features, the backbone chunk by chunk, the refiner
    # on windows [head + chunk 1], chunk 2, ... with the last decoded frame
    # re-encoded as the next HR reference, LightVAE streaming decode.
    vdim, ddim, rate = 4, 16, 0.75
    pruned = max(1, int(round(ddim * (1 - rate))))
    torch.manual_seed(3)  # the Editing reference's VAE, rebuilt
    vae = wan.WanVAE_(dim=vdim, dec_dim=pruned, z_dim=C, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                      attn_scales=[], temperal_downsample=[False, True, True]).float().eval()
    for name, p in vae.named_parameters():
        if name.endswith("gamma"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.copy_(0.05 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / math.sqrt(p[0].numel()))
    for p in vae.parameters():
        p.copy_(p.to(torch.bfloat16).float())
    mean = 0.2 * torch.randn(C)
    std = 0.5 + torch.rand(C)
    saved = load_file(os.path.join(testdata, "vidu-s3-tiny", "wan_vae.safetensors"))
    for k, v in vae.state_dict().items():
        if k in saved and not torch.equal(saved[k].float(), v):
            raise RuntimeError(f"rebuilt VAE differs from vidu-s3-tiny at {k}")
    scale = [mean, 1.0 / std]

    def encode(x):
        return vae.encode(x, scale)

    duration, eseed = 1.0, 11
    H, W = 32, 48
    yy = torch.linspace(-1, 1, 2 * H)[None, None, None, :, None]
    xx = torch.linspace(-1, 1, 2 * W)[None, None, None, None, :]
    chans = torch.tensor([0.0, 1.0, 2.0])[None, :, None, None, None]
    torch.manual_seed(15)
    hr_image = (torch.sin(3 * xx + 2 * yy + chans) * 0.8 + 0.1 * torch.randn(1, 3, 1, 2 * H, 2 * W)).clamp(-1, 1)
    image = torch.nn.functional.avg_pool2d(hr_image[:, :, 0], 2).unsqueeze(2)
    eref = {"image": image.contiguous(), "hr_image": hr_image.contiguous(), "prompt": prompt, "mask": mask.float()}
    feats = media._build_avatar_audio(wave[..., :48000], duration, dacvae, speech_enc, torch.device("cpu"))
    eref["features"] = feats.contiguous()
    audio_ref, speech_cond = feats[:, :dac_ch], feats[:, dac_ch:]
    source_latent = encode(image)
    hr_reference = encode(hr_image)
    eref["source_latent"], eref["hr_reference"] = source_latent.contiguous(), hr_reference.contiguous()
    torch.manual_seed(1)
    backbone = ed.build(db, db.ViduS3DenseBackbone, bb_cfg, os.path.join(out, "backbone"), task="avatar",
                        gemm_backend="bf16")
    chunks = 1 + round(duration * 2)
    eh, ew = H // 16, W // 16
    g = torch.Generator().manual_seed(eseed)
    req = base.ViduS3AvatarBackboneRequest(prompt=prompt, prompt_mask=mask, audio_ref=audio_ref, speech_cond=speech_cond,
                                           resolution=(H, W), duration=duration, seed=eseed,
                                           cond_video_latent=source_latent, mode="prefill")
    low = []
    for i in range(chunks):
        if i > 0:
            noise = torch.randn((3 * eh * ew, C), generator=g, dtype=torch.float32)
            eref[f"bnoise{i}"] = noise.reshape(3, eh, ew, C).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        low.append(backbone.infer(req).video_latent)
        eref[f"low{i}"] = low[-1].clone().contiguous()
        req = base.ViduS3AvatarBackboneRequest(audio_ref=audio_ref, speech_cond=speech_cond, seed=eseed, mode="decode")
    refiner = refiners["bf16"]
    refiner.reset()
    windows = [torch.cat(low[:2], dim=2), *low[2:]]
    reference, start, frames = hr_reference, 0, []
    vae.decode_streaming_init(scale)
    for i, window in enumerate(windows):
        first_new = start + (1 if i == 0 else 0)
        for f in range(3):
            eref[f"rnoise{first_new + f}"] = refiner_noise(eseed, first_new + f, (C, 2 * eh, 2 * ew)).reshape(
                1, C, 1, 2 * eh, 2 * ew)
        a0 = 8 + i * 25
        refined = refiner.infer(base.ViduS3AvatarRefinerRequest(
            video_latent=window, audio_ref=audio_ref[..., a0:a0 + 25], reference_latent=reference,
            latent_start=start, seed=eseed)).video_latent
        eref[f"refined{i}"] = refined.contiguous()
        out_frames = vae.decode_streaming_chunk(refined).clamp(-1, 1)
        frames.append(out_frames)
        if i + 1 < len(windows):
            reference = encode(out_frames[:, :, -1:])
            eref[f"feedback{i}"] = reference.contiguous()
        start += window.shape[2]
    vae.decode_streaming_finish()
    frames = torch.cat(frames, dim=2)
    # The first frame, both sides of the window boundary and the last.
    eref["frame_index"] = torch.tensor([0.0, 1.0, 12.0, 13.0, 24.0])
    eref["frames"] = frames[:, :, [0, 1, 12, 13, 24]].contiguous()
    save_file(eref, os.path.join(out, "avatar_ref.safetensors"))
    cases["avatar"] = {"seed": eseed, "duration": duration}
    cases["wav2vec"] = {"hidden": speech_ch}
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    total = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(out) for fn in fns)
    print(f"wrote {out}: {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
