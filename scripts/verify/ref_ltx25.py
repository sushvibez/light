#!/usr/bin/env python3
"""Tiny LTX-2.5 reference (diffusers 0.42.1, transformers 5.21, CPU, F32) for
diffusion/ltx25_test.go.

LTX-2.5 (Lightricks/LTX-2.5-Diffusers) is LTX-2.3's pipeline with:
* a Gemma 4 Unified text encoder (Gemma4UnifiedForConditionalGeneration:
  Gemma 4's text decoder without per-layer embeddings or MoE, a per-layer
  output scalar, keys doubling as values on the full-attention layers with
  their wider head); LTX stacks every hidden state (embeddings + each
  layer, the last after the final norm) as it does for Gemma 3;
* the duration head (LTX2DurationHead: both connector outputs projected
  to a shared width, tagged per modality, attention-pooled by one learned
  query, an MLP to a log-duration in seconds), which picks num_frames
  when it is omitted;
* motion_speed: the transformer's positions use frame_rate / motion_speed
  while the audio length follows frame_rate.

The tiny pipe reuses ltx2.3-tiny-pipe's connectors, VAE, audio VAE, BWE
vocoder and scheduler and ltx2.5-tiny-transformer, so testdata only adds
the text encoder and the duration head.

    python scripts/verify/ref_ltx25.py <ltx2.3-tiny-pipe> <ltx2.5-tiny-transformer> <out pipe dir> <out.json>
"""
import json, os, shutil, sys

import torch
from diffusers import (AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler,
                       LTX2Pipeline, LTX2VideoTransformer3DModel)
from diffusers.pipelines.ltx2 import LTX2TextConnectors
from diffusers.pipelines.ltx2.duration_head import LTX2DurationHead
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration

src23, src25t, pipe_dir, out_json = sys.argv[1:5]
torch.manual_seed(0)

G, NL, L = 16, 3, 16
tcfg = dict(vocab_size=300, hidden_size=G, intermediate_size=32, num_hidden_layers=NL, num_attention_heads=2,
            num_key_value_heads=2, head_dim=8, global_head_dim=16, num_global_key_value_heads=1,
            attention_k_eq_v=True, layer_types=["sliding_attention", "sliding_attention", "full_attention"],
            sliding_window=4, max_position_embeddings=64, final_logit_softcapping=30.0,
            use_bidirectional_attention="vision", rms_norm_eps=1e-6)
te = Gemma4UnifiedForConditionalGeneration(Gemma4UnifiedConfig(text_config=tcfg, vision_config=None,
                                                               audio_config=None)).eval()
with torch.no_grad():  # visible norms and layer scalars
    for n, p in te.named_parameters():
        if "norm" in n:
            p.copy_(1 + 0.3 * torch.randn_like(p))
    for n, b in te.named_buffers():
        if n.endswith("layer_scalar"):
            b.copy_(0.5 + torch.rand_like(b))

conn = LTX2TextConnectors.from_pretrained(os.path.join(src23, "connectors")).eval()
tr = LTX2VideoTransformer3DModel.from_pretrained(src25t).eval()
vae = AutoencoderKLLTX2Video.from_pretrained(os.path.join(src23, "vae")).eval()
avae = AutoencoderKLLTX2Audio.from_pretrained(os.path.join(src23, "audio_vae"), low_cpu_mem_usage=False).eval()  # no encoder
voc = LTX2VocoderWithBWE.from_pretrained(os.path.join(src23, "vocoder")).eval()
sch = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(src23, "scheduler"))
torch.manual_seed(1)
dh = LTX2DurationHead(video_cross_attention_dim=16, audio_cross_attention_dim=8, pooler_hidden_dim=16,
                      num_queries=2, num_pooler_heads=2, mlp_hidden_dim=12).eval()
with torch.no_grad():
    for n, p in dh.named_parameters():
        if "modality_emb" in n or "query_tokens" in n:
            p.normal_(0, 0.5)
    dh.mlp_out.bias.fill_(-0.6)  # about 0.55 s

pipe = LTX2Pipeline(scheduler=sch, vae=vae, audio_vae=avae, text_encoder=te, tokenizer=None, connectors=conn,
                    transformer=tr, vocoder=voc, duration_head=dh)
if os.path.exists(pipe_dir):
    shutil.rmtree(pipe_dir)
os.makedirs(pipe_dir)
te.save_pretrained(os.path.join(pipe_dir, "text_encoder"), safe_serialization=True)
dh.save_pretrained(os.path.join(pipe_dir, "duration_head"), safe_serialization=True)
idx = json.load(open(os.path.join(src23, "model_index.json")))
idx["text_encoder"] = ["transformers", "Gemma4UnifiedForConditionalGeneration"]
idx["duration_head"] = ["diffusers", "LTX2DurationHead"]
json.dump(idx, open(os.path.join(pipe_dir, "model_index.json"), "w"), indent=2)

ids = [2, 117, 35, 240, 88, 61, 7, 199, 12, 150]
neg = [2, 5, 77]


def embeds(tok):
    x = torch.zeros(1, L, dtype=torch.long)
    m = torch.zeros(1, L, dtype=torch.long)
    x[0, L - len(tok):] = torch.tensor(tok)
    m[0, L - len(tok):] = 1
    with torch.no_grad():
        out = te(input_ids=x, attention_mask=m, output_hidden_states=True)
        hs = out.hidden_states
        # The last hidden state is the final norm's output (as with Gemma 3).
        last = te.model.language_model(input_ids=x, attention_mask=m).last_hidden_state
        assert len(hs) == NL + 1 and torch.equal(hs[-1], last), "hidden_states layout changed"
    return torch.stack(hs, dim=-1).flatten(2, 3), m, hs


pe, pm, phs = embeds(ids)
ne, nm, _ = embeds(neg)
n = len(ids)
# Hidden states of the prompt's own tokens (the left padding dropped).
hidden = torch.stack([h[0, L - n:] for h in phs], 0)  # (NL+1, n, G)

W, H, FPS, STEPS, MOTION = 64, 32, 24.0, 2, 0.5
with torch.no_grad():
    cv, ca, cm = conn(torch.cat([ne, pe]), torch.cat([nm, pm]), padding_side="left")
    secs = dh(cv[1:], ca[1:])
    nf = dh.predict_num_frames(cv[1:], ca[1:], frame_rate=FPS, temporal_compression_ratio=4, min_seconds=0.2,
                               max_seconds=2.0)
lf, lh, lw = (nf - 1) // 4 + 1, H // 8, W // 8
alen = round(nf / FPS * 16000 / 160 / 4)
gen = torch.Generator().manual_seed(42)
noise = torch.randn((1, 8, lf, lh, lw), generator=gen)
anoise = torch.randn((1, 4, alen, 4), generator=gen)

kw = dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
          height=H, width=W, num_frames=None, min_seconds=0.2, max_seconds=2.0, frame_rate=FPS,
          motion_speed=MOTION, num_inference_steps=STEPS, guidance_scale=3.0, stg_scale=1.0,
          audio_stg_scale=1.0, spatio_temporal_guidance_blocks=[1], modality_scale=3.0, audio_guidance_scale=7.0,
          audio_modality_scale=3.0, guidance_rescale=0.7, audio_guidance_rescale=0.7, max_sequence_length=L,
          return_dict=False)
with torch.no_grad():
    lat, alat = pipe(output_type="latent", generator=torch.Generator().manual_seed(42), **kw)
print("hidden", tuple(hidden.shape), "seconds", secs.item(), "frames", nf, "latents", tuple(lat.shape), "audio",
      tuple(alat.shape))
f = lambda t: [round(v, 7) for v in t.flatten().tolist()]


def arr(t):
    return {"shape": list(t.shape), "data": f(t)}


json.dump({"ids": ids, "neg": neg, "L": L, "steps": STEPS, "height": H, "width": W, "fps": FPS,
           "motion_speed": MOTION, "min_seconds": 0.2, "max_seconds": 2.0, "frames": nf, "audio_frames": alen,
           "seconds": secs.item(), "noise": f(noise), "audio_noise": f(anoise), "hidden": arr(hidden),
           "conn_video": arr(cv[1:]), "conn_audio": arr(ca[1:]), "latents": arr(lat), "audio_latents": arr(alat)},
          open(out_json, "w"))
