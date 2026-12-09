#!/usr/bin/env python3
"""Tiny-weight reference for Qwen2.5-Omni (models/qwen25_omni_test.go).

    python -I scripts/verify/ref_qwen25_omni.py models/testdata/qwen25-omni-tiny

Builds Qwen2_5OmniForConditionalGeneration from transformers' own classes
with a small random config (F32, CPU) and writes to the output folder:

  model/config.json        the composite config (transformers 5 layout)
  model/model.safetensors  the weights under the hub checkpoint's names
                     (thinker.audio_tower.*, thinker.visual.*, thinker.model.*,
                     thinker.lm_head, talker.*, token2wav.*)
  ref.safetensors    inputs and outputs of the cases below
  cases.json         token ids, grids and generated ids per case

Thinker cases: "audio" (two clips, text out), "vision" (image, video and
audio in one prompt), "avideo" (a video with its audio track interleaved,
use_audio_in_video). For each: the 3-stream positions, the merged audio /
image / video features, the prompt logits and 5 greedy tokens. "speech":
the full generate() on the audio case with a greedy talker (repetition
penalty 1.05), then token2wav on the codes with seeded noise (DiT mel and
BigVGAN waveform), plus the first talker logits and the first DiT output.
Front ends: the Whisper log-mel and the Qwen2-VL image processor.
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration

out = sys.argv[1] if len(sys.argv) > 1 else "models/testdata/qwen25-omni-tiny"
os.makedirs(os.path.join(out, "model"), exist_ok=True)
torch.manual_seed(0)

AUD, IMG, VID, ASTART, AEND, VSTART, VEND = 100, 101, 102, 103, 104, 105, 106
mrope = {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]}
ids_cfg = dict(audio_token_index=AUD, image_token_index=IMG, video_token_index=VID, audio_start_token_id=ASTART,
               audio_end_token_id=AEND, vision_start_token_id=VSTART, vision_end_token_id=VEND)
cfg = Qwen2_5OmniConfig(
    thinker_config=dict(
        audio_config=dict(num_mel_bins=16, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64, d_model=32,
                          n_window=4, output_dim=64, max_source_positions=64),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=2, in_channels=3, patch_size=4,
                           spatial_merge_size=2, temporal_patch_size=2, window_size=16, out_hidden_size=64,
                           fullatt_block_indexes=[1]),
        text_config=dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, rope_parameters=mrope, rms_norm_eps=1e-6,
                         tie_word_embeddings=False),
        **ids_cfg),
    talker_config=dict(vocab_size=48, embedding_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=1, head_dim=16, rope_parameters=mrope,
                       tts_codec_pad_token_id=40, tts_codec_start_token_id=41, tts_codec_end_token_id=42,
                       tts_codec_mask_token_id=43, tts_text_start_token_id=110, tts_text_end_token_id=111,
                       tts_text_pad_token_id=112, **ids_cfg),
    token2wav_config=dict(
        dit_config=dict(hidden_size=32, num_hidden_layers=3, num_attention_heads=2, head_dim=16, ff_mult=2, emb_dim=16,
                        block_size=4, look_ahead_layers=[1], look_backward_layers=[0, 2], repeats=2, num_embeds=48,
                        mel_dim=8, enc_emb_dim=12, enc_dim=8, enc_channels=[16, 16, 16, 16, 48],
                        enc_kernel_sizes=[5, 3, 3, 3, 1], enc_dilations=[1, 2, 3, 4, 1], enc_attention_channels=8,
                        enc_res2net_scale=2, enc_se_channels=8, dropout=0.0),
        bigvgan_config=dict(mel_dim=8, upsample_initial_channel=16, resblock_kernel_sizes=[3, 7],
                            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5]], upsample_rates=[3, 2],
                            upsample_kernel_sizes=[7, 4])),
)
cfg.thinker_config._attn_implementation = "eager"
model = Qwen2_5OmniForConditionalGeneration(cfg).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if p.dim() >= 2:
            fan = p[0].numel()
            p.copy_(torch.randn_like(p) / fan ** 0.5)
        elif name.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        else:
            p.copy_(0.1 * torch.randn_like(p))
    # Keep the tiny vocoder's output inside (-1, 1) so its clamp hides nothing.
    model.token2wav.code2wav_bigvgan_model.conv_post.weight.mul_(0.02)
spk ={"bos_token": 113, "cond": torch.randn(1, 12), "ref_mel": torch.randn(1, 20, 8)}
model.speaker_map = {"Tiny": spk}


def hub_name(k):
    for a, b in (("thinker.model.audio_tower.", "thinker.audio_tower."), ("thinker.model.visual.", "thinker.visual."),
                 ("thinker.model.language_model.", "thinker.model.")):
        if k.startswith(a):
            return b + k[len(a):]
    return k


sd = {hub_name(k): v.contiguous() for k, v in model.state_dict().items()
      if "inv_freq" not in k and not k.endswith(".filter") and "positional_embedding" not in k}
save_file(sd, os.path.join(out, "model", "model.safetensors"))
with open(os.path.join(out, "model", "config.json"), "w") as f:
    f.write(cfg.to_json_string())

thinker = model.thinker
ref, cases = {}, {}


def mel(frames):
    return torch.randn(16, frames)


def feats(mels):
    n = max(m.shape[1] for m in mels)
    x = torch.zeros(len(mels), 16, n)
    mask = torch.zeros(len(mels), n, dtype=torch.long)
    for i, m in enumerate(mels):
        x[i, :, : m.shape[1]] = m
        mask[i, : m.shape[1]] = 1
    return x, mask


def ntok(frames):
    return ((frames - 1) // 2 + 1 - 2) // 2 + 1


def run_case(name, ids, mels=None, image=None, video=None, sec=None, aiv=False):
    ids_t = torch.tensor([ids])
    kw = dict(input_ids=ids_t, attention_mask=torch.ones_like(ids_t))
    c = {"ids": ids}
    if mels:
        x, mask = feats(mels)
        kw.update(input_features=x, feature_attention_mask=mask)
        for i, m in enumerate(mels):
            ref[f"{name}.mel{i}"] = m.contiguous()
        c["mel_frames"] = [m.shape[1] for m in mels]
    if image is not None:
        px, grid = image
        kw.update(pixel_values=px, image_grid_thw=torch.tensor([grid]))
        ref[f"{name}.image"] = px.contiguous()
        c["image_grid"] = grid
    if video is not None:
        px, grid = video
        kw.update(pixel_values_videos=px, video_grid_thw=torch.tensor([grid]), video_second_per_grid=torch.tensor([sec]))
        ref[f"{name}.video"] = px.contiguous()
        c["video_grid"], c["second_per_grid"] = grid, sec
    if aiv:
        kw["use_audio_in_video"] = True
    c["use_audio_in_video"] = aiv
    with torch.no_grad():
        pos, delta = thinker.get_rope_index(
            ids_t, kw.get("image_grid_thw"), kw.get("video_grid_thw"), kw["attention_mask"], aiv,
            kw["feature_attention_mask"].sum(-1) if mels else None, kw.get("video_second_per_grid"))
        c["pos"] = pos[:, 0].tolist()
        c["delta"] = int(delta.reshape(-1)[0])
        if mels:
            ref[f"{name}.audio_feat"] = thinker.get_audio_features(kw["input_features"], kw["feature_attention_mask"]).last_hidden_state.contiguous()
        if image is not None:
            ref[f"{name}.image_feat"] = torch.cat(thinker.get_image_features(kw["pixel_values"], kw["image_grid_thw"]).pooler_output).contiguous()
        if video is not None:
            ref[f"{name}.video_feat"] = torch.cat(thinker.get_video_features(kw["pixel_values_videos"], kw["video_grid_thw"]).pooler_output).contiguous()
        thinker.model.rope_deltas = None
        logits = thinker(**kw).logits[0]
        ref[f"{name}.logits"] = logits.contiguous()
        thinker.model.rope_deltas = None
        gen = thinker.generate(**kw, max_new_tokens=5, do_sample=False)
        c["gen"] = gen[0, len(ids):].tolist()
    cases[name] = c
    return kw


# audio: two clips (27 and 16 mel frames: a partial last chunk, then whole chunks).
m0, m1 = mel(27), mel(16)
audio_ids = [1, 2, 3, ASTART] + [AUD] * ntok(27) + [AEND, 4, 5, ASTART] + [AUD] * ntok(16) + [AEND, 6, 7, 8]
kw_audio = run_case("audio", audio_ids, mels=[m0, m1])

# vision: an image (8 x 12 patches), a video (2 x 4 x 8 patches, 0.6 s a grid) and audio.
img = (torch.randn(1 * 8 * 12, 96), [1, 8, 12])
vid = (torch.randn(2 * 4 * 8, 96), [2, 4, 8])
m2 = mel(20)
vis_ids = ([9, 10, VSTART] + [IMG] * (8 * 12 // 4) + [VEND, 11, VSTART] + [VID] * (2 * 4 * 8 // 4) + [VEND, 12, ASTART]
           + [AUD] * ntok(20) + [AEND, 13, 14])
run_case("vision", vis_ids, mels=[m2], image=img, video=vid, sec=0.6)

# avideo: a 3 x 4 x 4 video (1 s a grid) with a 220-frame audio track (55 tokens), interleaved
# in 2-second chunks as the processor does: v(8) a(50) v(4) a(5).
vv = (torch.randn(3 * 4 * 4, 96), [3, 4, 4])
m3 = mel(220)
assert ntok(220) == 55
av_ids = [15, 16, VSTART, ASTART] + [VID] * 8 + [AUD] * 50 + [VID] * 4 + [AUD] * 5 + [AEND, VEND, 17, 18]
run_case("avideo", av_ids, mels=[m3], video=vv, sec=1.0, aiv=True)

# speech: the whole pipeline on the audio prompt.
# generate() hands the codes to token2wav, whose forward is swapped for one
# that records them; the talker's first logits and the first DiT and
# speaker-encoder outputs are read by hooks.
talker_logits, dit_out, spk_out, codes = [], [], [], []
h1 = model.talker.codec_head.register_forward_hook(lambda m, i, o: talker_logits.append(o.detach().clone()))
dit = model.token2wav.code2wav_dit_model
h2 = dit.register_forward_hook(lambda m, i, o: dit_out.append(o.detach().clone()))
h3 = dit.input_embed.spk_encoder.register_forward_hook(lambda m, i, o: spk_out.append(o.detach().clone()))


# transformers 5 generate() drops an all-ones attention mask, and the talker
# computes its MRoPE positions and adds the codec bos / pad embeddings only
# when it gets one: without it the talker runs on plain positions without
# them (its 4.x behaviour, and the port's, needs the mask). Give it back.
def talker_mask(m, args, kw):
    if kw.get("attention_mask") is None:
        x = kw["inputs_embeds"] if kw.get("inputs_embeds") is not None else kw["input_ids"]
        past = kw["past_key_values"].get_seq_length() if kw.get("past_key_values") is not None else 0
        kw["attention_mask"] = torch.ones(x.shape[0], past + x.shape[1], dtype=torch.long)
    return args, kw


h4 = model.talker.register_forward_pre_hook(talker_mask, with_kwargs=True)
orig = model.token2wav.forward
model.token2wav.forward = lambda code, conditioning, reference_mel, **kw: codes.append(code.clone()) or torch.zeros(1)
with torch.no_grad():
    thinker.model.rope_deltas = None
    model.talker.rope_deltas = None
    seqs, _ = model.generate(**kw_audio, speaker="Tiny", thinker_max_new_tokens=5, talker_max_new_tokens=12,
                             talker_do_sample=False, talker_eos_token_id=[42], thinker_do_sample=False)
model.token2wav.forward = orig
h1.remove()
h4.remove()
code = codes[0]
cases["speech"] = {"thinker_gen": seqs[0, len(audio_ids):].tolist(), "codes": code[0].tolist()}
ref["speech.talker_logits0"] = talker_logits[0][0, -1].contiguous()
cases["speech"]["bos_token"] = spk["bos_token"]
ref["speech.cond"] = spk["cond"].contiguous()
ref["speech.ref_mel"] = spk["ref_mel"].contiguous()
if code.shape[1] == 0:
    raise SystemExit("talker produced no codes; change the seed")
with torch.no_grad():
    L = code.shape[1] * 2
    torch.manual_seed(7)
    noise = torch.randn([1, L, 8])
    torch.manual_seed(7)
    mel_out = dit.sample(spk["cond"], spk["ref_mel"], code)
    wav = model.token2wav.code2wav_bigvgan_model(mel_out)
ref["speech.noise"] = noise.contiguous()
ref["speech.dit_out0"] = dit_out[0].contiguous()
ref["speech.spk_enc"] = spk_out[0].contiguous()
ref["speech.mel"] = mel_out.contiguous()
ref["speech.wav"] = wav.reshape(-1).contiguous()
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import kaiser_sinc_filter1d
ref["kaiser"] = kaiser_sinc_filter1d(0.25, 0.3, 12).reshape(-1).contiguous()

# The audio front end: the released preprocessor_config (WhisperFeatureExtractor,
# 128 bins, chunk_length 300) on 1.01 s of a tone in noise.
from transformers import WhisperFeatureExtractor
fe = WhisperFeatureExtractor(feature_size=128, chunk_length=300, hop_length=160, n_fft=400, sampling_rate=16000)
torch.manual_seed(3)
n = 16170
wav = (0.05 * torch.randn(n) + 0.3 * torch.sin(torch.arange(n) * 0.05)).float()
f = fe(wav.numpy(), sampling_rate=16000, padding="max_length", return_attention_mask=True, return_tensors="pt")
valid = int(f["attention_mask"].sum())
ref["frontend.wav"] = wav.contiguous()
ref["frontend.mel"] = f["input_features"][0, :, :valid].float().contiguous()
print("front end", tuple(f["input_features"].shape), "valid", valid)
h2.remove(); h3.remove()

# The image front end: the released preprocessor_config (Qwen2VLImageProcessor,
# transformers 5's torchvision backend: antialiased bicubic on uint8, CLIP
# mean / std) on 50 x 70 of noise, resized to 56 x 56 (up in x, down in y).
from transformers import Qwen2VLImageProcessor
ip = Qwen2VLImageProcessor(patch_size=14, temporal_patch_size=2, merge_size=2,
                           size={"shortest_edge": 3136, "longest_edge": 12845056},
                           image_mean=[0.48145466, 0.4578275, 0.40821073], image_std=[0.26862954, 0.26130258, 0.27577711])
torch.manual_seed(5)
img8 = torch.randint(0, 256, (3, 70, 50), dtype=torch.uint8)
o = ip(images=img8, return_tensors="pt")
assert o["image_grid_thw"].tolist() == [[1, 4, 4]], o["image_grid_thw"]
ref["frontend.image"] = img8.permute(1, 2, 0).float().contiguous()  # (H, W, 3) RGB levels
ref["frontend.pixel_values"] = o["pixel_values"].float().contiguous()

save_file(ref, os.path.join(out, "ref.safetensors"))
with open(os.path.join(out, "cases.json"), "w") as f:
    json.dump(cases, f)
for k, c in cases.items():
    print(k, {a: (b if not isinstance(b, list) or len(b) < 20 else f"[{len(b)}]") for a, b in c.items()})
print("talker codes", cases["speech"]["codes"])
print("wav", ref["speech.wav"].shape, float(ref["speech.wav"].abs().mean()))
