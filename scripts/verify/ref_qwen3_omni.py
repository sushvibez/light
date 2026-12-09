#!/usr/bin/env python3
"""Tiny random Qwen3-Omni (qwen3_omni_moe) and its transformers reference,
for models/qwen3_omni_test.go.

    C:/Workspace/Self/light-venv/Scripts/python.exe -I scripts/verify/ref_qwen3_omni.py models/testdata/qwen3-omni-tiny

Builds a seeded Qwen3OmniMoeForConditionalGeneration from transformers' own
classes with small configs (F32, CPU, eager attention):

  thinker: AuT audio encoder (2 layers, 32 mel bins, attention windows of
           26 post-conv frames), Qwen3-VL vision tower (2 blocks, deepstack
           after both), 4-layer Qwen3-MoE decoder (8 experts, top-2,
           interleaved MRoPE [4, 2, 2]);
  talker:  2-layer MoE decoder with a gated shared expert, code predictor
           (2 dense layers, 4 code groups), text / hidden projections;
  code2wav: 2-layer sliding-window transformer, ConvNeXt upsampler, SnakeBeta
           decoder (upsampling 2 x 2 x 3).

The checkpoint is saved in the hub layout (experts one by one, as
Qwen/Qwen3-Omni-30B-A3B-Instruct ships them) and reloaded through
from_pretrained, so the reference runs on what transformers makes of it.
Writes <dir>/config.json, model.safetensors, ref.safetensors (inputs and
outputs) and ref.json (ids, positions, greedy tokens, codes).
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration

d = sys.argv[1]
os.makedirs(d, exist_ok=True)

# Token ids (tiny vocabulary of 512).
IM_START, IM_END, SYSTEM, USER, ASSISTANT, NL = 500, 501, 502, 503, 504, 10
AUDIO_START, AUDIO_END, AUDIO, IMAGE, VIDEO, VS, VE = 505, 506, 507, 508, 509, 510, 511
TTS_PAD, TTS_BOS, TTS_EOS = 495, 496, 497
# Talker codec ids: codes 0..63, the specials above them, 1024 extra entries
# (the talker suppresses the last 1024 ids but its EOS).
CODEBOOK, TALKER_VOCAB = 64, 64 + 1024
CODEC_PAD, CODEC_BOS, CODEC_EOS, NOTHINK, THINK_BOS, THINK_EOS, SPEAKER = 70, 71, 72, 73, 74, 75, 80

cfg = Qwen3OmniMoeConfig(
    thinker_config=dict(
        audio_config=dict(num_mel_bins=32, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64,
                          d_model=32, max_source_positions=1500, n_window=50, n_window_infer=200,
                          output_dim=64, downsample_hidden_size=8, conv_chunksize=500),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, in_channels=3,
                           patch_size=4, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64,
                           num_position_embeddings=16, deepstack_visual_indexes=[0, 1],
                           hidden_act="gelu_pytorch_tanh"),
        text_config=dict(vocab_size=512, hidden_size=64, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
                         rms_norm_eps=1e-6, decoder_sparse_step=1, moe_intermediate_size=32, num_experts_per_tok=2,
                         num_experts=8, norm_topk_prob=True, mlp_only_layers=[], tie_word_embeddings=False,
                         rope_parameters={"rope_type": "default", "rope_theta": 1000000.0,
                                          "mrope_section": [4, 2, 2], "mrope_interleaved": True,
                                          "interleaved": True}),
        position_id_per_seconds=13, audio_start_token_id=AUDIO_START, user_token_id=USER,
        audio_token_id=AUDIO, image_token_id=IMAGE, video_token_id=VIDEO,
        vision_start_token_id=VS, vision_end_token_id=VE, audio_end_token_id=AUDIO_END,
    ),
    talker_config=dict(
        code_predictor_config=dict(vocab_size=CODEBOOK, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=64, rms_norm_eps=1e-6, num_code_groups=4,
                                   rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}),
        text_config=dict(vocab_size=TALKER_VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                         rms_norm_eps=1e-6, decoder_sparse_step=1, moe_intermediate_size=16,
                         num_experts_per_tok=2, num_experts=4, norm_topk_prob=True, mlp_only_layers=[],
                         shared_expert_intermediate_size=24,
                         rope_parameters={"rope_type": "default", "rope_theta": 1000000.0,
                                          "mrope_section": [2, 1, 1], "mrope_interleaved": True,
                                          "interleaved": True}),
        num_code_groups=4, thinker_hidden_size=64, codec_eos_token_id=CODEC_EOS, accept_hidden_layer=2,
        codec_nothink_id=NOTHINK, codec_think_bos_id=THINK_BOS, codec_think_eos_id=THINK_EOS,
        codec_pad_id=CODEC_PAD, codec_bos_id=CODEC_BOS, audio_token_id=AUDIO, image_token_id=IMAGE,
        video_token_id=VIDEO, vision_start_token_id=VS, position_id_per_seconds=13,
        audio_start_token_id=AUDIO_START, speaker_id={"ethan": SPEAKER}, spatial_merge_size=2,
    ),
    code2wav_config=dict(codebook_size=CODEBOOK, hidden_size=32, max_position_embeddings=8000,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
                         num_attention_heads=4, num_key_value_heads=4, sliding_window=4, intermediate_size=64,
                         layer_scale_initial_scale=0.01, rms_norm_eps=1e-5, num_hidden_layers=2,
                         num_quantizers=4, upsample_rates=[2, 3], upsampling_ratios=[2], decoder_dim=32),
    enable_audio_output=True, im_start_token_id=IM_START, im_end_token_id=IM_END, tts_pad_token_id=TTS_PAD,
    tts_bos_token_id=TTS_BOS, tts_eos_token_id=TTS_EOS, system_token_id=SYSTEM, user_token_id=USER,
    assistant_token_id=ASSISTANT,
)


def eager(model):
    for c in [model.config] + [m.config for m in model.modules() if hasattr(m, "config")]:
        c._attn_implementation = "eager"


torch.manual_seed(0)
m = Qwen3OmniMoeForConditionalGeneration(cfg).eval()
with torch.no_grad():
    for name, p in m.named_parameters():
        if name.endswith(("alpha", "beta")):  # SnakeBeta log-scales
            p.copy_(0.3 * torch.randn_like(p))
        elif name.endswith(("layer_scale.scale", ".gamma")):
            p.copy_(0.5 + 0.2 * torch.randn_like(p))
        elif "norm" in name or "ln_" in name:
            p.add_(0.2 * torch.randn_like(p))
        elif p.dim() >= 2:
            p.normal_(0, 0.1 if "code2wav" in name else 0.08)
        else:
            p.normal_(0, 0.02)
m.save_pretrained(d, safe_serialization=True)

# Rewrite the experts in the hub layout (experts.<e>.gate_proj / up_proj /
# down_proj, (I, H) / (I, H) / (H, I)) and reload.
st = os.path.join(d, "model.safetensors")
sd = load_file(st)
hub = {}
for k, v in sd.items():
    if k.endswith("mlp.experts.gate_up_proj") or k.endswith("mlp.experts.down_proj"):
        p = k[: -len("gate_up_proj")] if k.endswith("gate_up_proj") else k[: -len("down_proj")]
        for e in range(v.shape[0]):
            if k.endswith("gate_up_proj"):
                gu = v[e]
                if gu.shape[0] != 2 * gu.shape[1] and gu.shape[1] % 2 == 0 and gu.shape[0] < gu.shape[1]:
                    gu = gu.T  # saved (H, 2I)
                i = gu.shape[0] // 2
                hub[f"{p}{e}.gate_proj.weight"] = gu[:i].contiguous()
                hub[f"{p}{e}.up_proj.weight"] = gu[i:].contiguous()
            else:
                hub[f"{p}{e}.down_proj.weight"] = v[e].contiguous()
    else:
        hub[k] = v.contiguous()
fused = [k for k in sd if k.endswith("experts.gate_up_proj")]
print("saved fused experts:", len(fused), "shape", tuple(sd[fused[0]].shape) if fused else None)
save_file(hub, st, metadata={"format": "pt"})
ref_m = m
m = Qwen3OmniMoeForConditionalGeneration.from_pretrained(d, dtype=torch.float32).eval()
eager(m)
with torch.no_grad():
    a, b = ref_m.state_dict(), m.state_dict()
    md = max((a[k] - b[k]).abs().max().item() for k in a if a[k].dtype.is_floating_point)
print("hub-layout reload: max weight change", md, "tensors", len(hub))
assert md == 0

out = {}
meta = {}
g = torch.Generator().manual_seed(1)


def audio_features(frames):
    mel = torch.randn((1, 32, frames), generator=g)
    mask = torch.ones((1, frames), dtype=torch.long)
    return mel, mask


th = m.thinker
with torch.no_grad():
    # 1. Audio encoder on 230 mel frames: chunks of 100, 100, 30 -> 13 + 13 + 4
    #    tokens in attention windows of 26 + 4.
    mel_a, mask_a = audio_features(230)
    audio_a = th.get_audio_features(mel_a, mask_a, return_dict=True).last_hidden_state
    out["mel_a"], out["audio_a"] = mel_a[0], audio_a
    print("audio a", tuple(audio_a.shape))

    def greedy(ids, n, **kw):
        ids_t = torch.tensor([ids])
        o = th(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), use_cache=True, **kw)
        last = o.logits[0, -1]
        past = o.past_key_values
        delta = int(th.model.rope_deltas[0, 0])
        gen, steps = [], []
        nxt = int(last.argmax())
        L = len(ids)
        for i in range(n):
            gen.append(nxt)
            p = torch.full((3, 1, 1), L + i + delta, dtype=torch.long)
            o2 = th(input_ids=torch.tensor([[nxt]]), past_key_values=past, position_ids=p, use_cache=True)
            past = o2.past_key_values
            lg = o2.logits[0, -1]
            steps.append(lg)
            nxt = int(lg.argmax())
        return last, torch.stack(steps), gen, delta

    # 2. Audio prompt (positions stay 1-D without vision).
    n_a = audio_a.shape[0]
    ids_a = [IM_START, SYSTEM, NL, 7, 8, IM_END, NL, IM_START, USER, NL, AUDIO_START] + [AUDIO] * n_a + \
            [AUDIO_END, 20, 21, IM_END, NL, IM_START, ASSISTANT, NL]
    last, steps, gen, delta = greedy(ids_a, 5, input_features=mel_a, feature_attention_mask=mask_a)
    out["audio_last"], out["audio_steps"] = last, steps
    meta["audio"] = {"ids": ids_a, "greedy": gen, "delta": delta}
    print("audio prompt", len(ids_a), "greedy", gen)

    # 3. Image + video + audio prompt (3-D positions).
    img_grid = torch.tensor([[1, 4, 6]])
    vid_grid = torch.tensor([[2, 4, 4]])
    pv = torch.randn((24, 3 * 2 * 4 * 4), generator=g)
    pvv = torch.randn((32, 3 * 2 * 4 * 4), generator=g)
    mel_b, mask_b = audio_features(130)
    vo = th.model.visual(pv, grid_thw=img_grid, return_dict=True)
    vv = th.model.visual(pvv, grid_thw=vid_grid, return_dict=True)
    out["pixels_image"], out["pixels_video"] = pv, pvv
    out["image_merged"], out["image_deep"] = vo.pooler_output, torch.stack(vo.deepstack_features)
    out["video_merged"], out["video_deep"] = vv.pooler_output, torch.stack(vv.deepstack_features)
    out["mel_b"] = mel_b[0]
    n_b = int(th.get_audio_features(mel_b, mask_b, return_dict=True).last_hidden_state.shape[0])
    ids_b = [IM_START, USER, NL, VS] + [IMAGE] * 6 + [VE, 30, VS] + [VIDEO] * 8 + [VE, 31, AUDIO_START] + \
            [AUDIO] * n_b + [AUDIO_END, 32, IM_END, NL, IM_START, ASSISTANT, NL]
    ids_bt = torch.tensor([ids_b])
    pos_b, _ = th.model.get_rope_index(ids_bt, img_grid, vid_grid, torch.ones_like(ids_bt), False,
                                       torch.tensor([130]), torch.tensor([1.0]))
    last, steps, gen, delta = greedy(ids_b, 4, input_features=mel_b, feature_attention_mask=mask_b,
                                     pixel_values=pv, image_grid_thw=img_grid, pixel_values_videos=pvv,
                                     video_grid_thw=vid_grid, video_second_per_grid=torch.tensor([1.0]))
    out["vision_last"], out["vision_steps"] = last, steps
    meta["vision"] = {"ids": ids_b, "greedy": gen, "delta": delta, "positions": pos_b[:, 0].long().tolist(),
                      "image_grid": img_grid.tolist(), "video_grid": vid_grid.tolist(), "video_seconds_per_grid": [1.0],
                      "audio_frames": 130, "audio_tokens": n_b}
    print("vision prompt", len(ids_b), "delta", delta, "greedy", gen)

    # 4. code2wav alone on random codes (12 frames, past the sliding window).
    codes = torch.randint(0, CODEBOOK, (1, 4, 12), generator=g)
    wav = m.code2wav(codes)
    out["c2w_codes"], out["c2w_wav"] = codes[0].int(), wav[0, 0]
    print("code2wav", tuple(wav.shape))

    # 5. Speech: thinker -> talker -> code predictor -> code2wav, greedy, on
    #    the audio prompt. The talker's logits and the codes are recorded.
    talker_logits = []
    h = m.talker.codec_head.register_forward_hook(lambda mod, i, o: talker_logits.append(o[0, -1].clone()))
    seen = {}
    orig = m.code2wav.chunked_decode

    def rec(codes, **kw):
        seen["codes"] = codes.clone()
        return orig(codes, **kw)

    m.code2wav.chunked_decode = rec
    ids_t = torch.tensor([ids_a])
    seq, wav = m.generate(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), input_features=mel_a,
                          feature_attention_mask=mask_a, speaker="ethan", return_audio=True,
                          thinker_max_new_tokens=6, thinker_eos_token_id=IM_END, talker_max_new_tokens=8,
                          talker_do_sample=False, talker_repetition_penalty=1.05)
    h.remove()
    out["speech_talker_logits"] = torch.stack(talker_logits)
    out["speech_wav"] = wav.reshape(-1)
    out["speech_codes"] = seen["codes"][0].int()
    meta["speech"] = {"ids": ids_a, "sequence": seq[0].tolist(), "codes": seen["codes"][0].tolist(),
                      "talker_max_new_tokens": 8, "thinker_max_new_tokens": 6, "repetition_penalty": 1.05}
    print("speech: thinker", seq[0, len(ids_a):].tolist(), "codes", tuple(seen["codes"].shape), "wav", tuple(wav.shape))

    # 6. A clip shorter than one chunk (45 frames -> 6 tokens): transformers
    #    convolves it at its own length.
    mel_c, mask_c = audio_features(45)
    out["mel_c"] = mel_c[0]
    out["audio_c"] = th.get_audio_features(mel_c, mask_c, return_dict=True).last_hidden_state
    print("audio c", tuple(out["audio_c"].shape))

save_file({k: v.float().contiguous() if v.dtype.is_floating_point else v.contiguous() for k, v in out.items()},
          os.path.join(d, "ref.safetensors"))
with open(os.path.join(d, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f)
total = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d))
print("testdata bytes", total)
