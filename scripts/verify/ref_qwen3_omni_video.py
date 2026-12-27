#!/usr/bin/env python3
"""Video input for the tiny random Qwen3-Omni (models/qwen3_omni_video_test.go),
from transformers' own code (F32, CPU, eager attention):

    python -I scripts/verify/ref_qwen3_omni_video.py models/testdata/qwen3-omni-tiny models/testdata/qwen3-omni-video

Reads the checkpoint scripts/verify/ref_qwen3_omni.py wrote and records:

  sampling   Qwen2VLVideoProcessor.sample_frames(fps=2) for a few clip lengths
             and frame rates;
  patches    the video processor (patch 4, merge 2, temporal 2, mean / std
             0.5, frames 256 to 768 pixels) on five drawn 30x45 frames: a
             downscale, an odd frame count;
  video      a prompt with that video alone: get_rope_index positions, the
             prefill logits and 4 greedy steps;
  av         the same video with its sound (use_audio_in_video): the
             processor's interleaved placeholder run
             (Qwen3OmniMoeProcessor.replace_video_with_audio_token), the
             positions, prefill logits and greedy steps; then the whole speech
             path on it (thinker, talker, code predictor, code2wav), greedy.

Writes <out>/ref.safetensors and <out>/ref.json.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Qwen3OmniMoeForConditionalGeneration
from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import Qwen3OmniMoeProcessor
from transformers.video_utils import VideoMetadata

src, d = sys.argv[1], sys.argv[2]
os.makedirs(d, exist_ok=True)
IM_START, IM_END, USER, ASSISTANT, NL = 500, 501, 503, 504, 10
AUDIO_START, AUDIO_END, AUDIO, IMAGE, VIDEO, VS, VE = 505, 506, 507, 508, 509, 510, 511
PPS, FPS = 13, 2.0

m = Qwen3OmniMoeForConditionalGeneration.from_pretrained(src, dtype=torch.float32).eval()
for c in [m.config] + [x.config for x in m.modules() if hasattr(x, "config")]:
    c._attn_implementation = "eager"
th = m.thinker
# transformers 5.27 reads audio_config.n_window from the talker's own config in its
# get_rope_index (the talker config has none): lend it the thinker's.
m.talker.config.audio_config = m.config.thinker_config.audio_config
out, meta = {}, {}

vp = Qwen2VLVideoProcessor(patch_size=4, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3,
                           image_std=[0.5] * 3, size={"shortest_edge": 256, "longest_edge": 768})

# 1. Frame sampling.
samples = []
for total, fps in [(90, 30.0), (100, 24.0), (7, 30.0), (301, 29.97), (3, 25.0), (2000, 30.0), (61, 23.976)]:
    idx = vp.sample_frames(VideoMetadata(total_num_frames=total, fps=fps), fps=FPS)
    samples.append({"total": total, "fps": fps, "indices": [int(i) for i in idx]})
meta["samples"] = samples
print("sampling", [len(s["indices"]) for s in samples])

# 2. Patches of five drawn frames (30x45 -> 16x32, padded to 6 frames).
T, H, W = 5, 30, 45
yy, xx = np.mgrid[0:H, 0:W]
frames = np.zeros((T, H, W, 3), np.uint8)
for t in range(T):
    frames[t, ..., 0] = (xx * 255 // (W - 1))
    frames[t, ..., 1] = (yy * 255 // (H - 1))
    frames[t, ..., 2] = ((xx + yy + 17 * t) * 37) % 256
    x0 = 3 + 7 * t
    frames[t, 8:20, x0:x0 + 10] = [250, 40, 30]
pv = vp(videos=[frames], do_sample_frames=False, return_tensors="pt", cap_pixels_per_frame=False)
pixels, grid = pv["pixel_values_videos"].float(), pv["video_grid_thw"]
out["frames"], out["pixels_video"] = torch.from_numpy(frames), pixels
spg = vp.temporal_patch_size / FPS
meta["video_grid"], meta["seconds_per_grid"] = grid[0].tolist(), spg
print("video grid", grid[0].tolist(), "pixels", tuple(pixels.shape))

g = torch.Generator().manual_seed(3)
mel = torch.randn((1, 32, 130), generator=g)
mask = torch.ones((1, 130), dtype=torch.long)
n_audio = int(th.get_audio_features(mel, mask, return_dict=True).last_hidden_state.shape[0])
out["mel"] = mel[0]
meta["audio_frames"], meta["audio_tokens"] = 130, n_audio

# The processor's interleaving, on a stand-in for its tokenizer.
stub = SimpleNamespace(audio_bos_token="<", audio_eos_token=">", video_token="V", audio_token="A",
                       video_processor=SimpleNamespace(merge_size=2))
run = Qwen3OmniMoeProcessor.replace_video_with_audio_token(
    stub, {"video_grid_thw": grid.numpy(), "video_second_per_grid": [spg]}, 0, {"num_audio_tokens": [n_audio]}, 0,
    position_id_per_seconds=PPS)
tok = {"<": AUDIO_START, ">": AUDIO_END, "V": VIDEO, "A": AUDIO}
av_run = [tok[ch] for ch in run]
n_video = int(grid[0].prod()) // 4
print("interleaved run", run)


def greedy(ids, n, **kw):
    ids_t = torch.tensor([ids])
    o = th(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), use_cache=True, **kw)
    last, past = o.logits[0, -1], o.past_key_values
    delta = int(th.model.rope_deltas[0, 0])
    gen, steps, nxt = [], [], int(last.argmax())
    for i in range(n):
        gen.append(nxt)
        p = torch.full((3, 1, 1), len(ids) + i + delta, dtype=torch.long)
        o2 = th(input_ids=torch.tensor([[nxt]]), past_key_values=past, position_ids=p, use_cache=True)
        past, lg = o2.past_key_values, o2.logits[0, -1]
        steps.append(lg)
        nxt = int(lg.argmax())
    return last, torch.stack(steps), gen, delta


head = [IM_START, USER, NL, VS]
tail = [VE, 32, IM_END, NL, IM_START, ASSISTANT, NL]
spg_t = torch.tensor([spg])
with torch.no_grad():
    # 3. Video alone.
    ids_v = head + [VIDEO] * n_video + tail
    t = torch.tensor([ids_v])
    pos, _ = th.model.get_rope_index(t, None, grid, torch.ones_like(t), False, None, spg_t)
    last, steps, gen, delta = greedy(ids_v, 4, pixel_values_videos=pixels, video_grid_thw=grid,
                                     video_second_per_grid=spg_t)
    out["video_last"], out["video_steps"] = last, steps
    meta["video"] = {"ids": ids_v, "positions": pos[:, 0].long().tolist(), "greedy": gen, "delta": delta}
    print("video prompt", len(ids_v), "delta", delta, "greedy", gen)

    # 4. Video with its sound.
    ids_av = head + av_run + tail
    t = torch.tensor([ids_av])
    pos, _ = th.model.get_rope_index(t, None, grid, torch.ones_like(t), True, torch.tensor([130]), spg_t)
    kw = dict(pixel_values_videos=pixels, video_grid_thw=grid, video_second_per_grid=spg_t, input_features=mel,
              feature_attention_mask=mask, use_audio_in_video=True)
    last, steps, gen, delta = greedy(ids_av, 4, **kw)
    out["av_last"], out["av_steps"] = last, steps
    meta["av"] = {"ids": ids_av, "positions": pos[:, 0].long().tolist(), "greedy": gen, "delta": delta}
    print("av prompt", len(ids_av), "delta", delta, "greedy", gen)

    # 5. Speech from that prompt (the talker's positions without use_audio_in_video, as generate passes them).
    seen = {}
    orig = m.code2wav.chunked_decode

    def rec(codes, **k):
        seen["codes"] = codes.clone()
        return orig(codes, **k)

    m.code2wav.chunked_decode = rec
    seq, wav = m.generate(input_ids=t, attention_mask=torch.ones_like(t), speaker="ethan", return_audio=True,
                          thinker_max_new_tokens=5, thinker_eos_token_id=IM_END, talker_max_new_tokens=8,
                          talker_do_sample=False, talker_repetition_penalty=1.05, **kw)
    out["av_speech_wav"] = wav.reshape(-1)
    meta["av_speech"] = {"sequence": seq[0].tolist(), "codes": seen["codes"][0].tolist(),
                         "talker_max_new_tokens": 8, "thinker_max_new_tokens": 5, "repetition_penalty": 1.05}
    print("av speech: thinker", seq[0, len(ids_av):].tolist(), "codes", tuple(seen["codes"].shape))

save_file({k: (v.float() if v.dtype.is_floating_point else v).contiguous() for k, v in out.items()},
          os.path.join(d, "ref.safetensors"))
meta["transformers"] = __import__("transformers").__version__
with open(os.path.join(d, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f)
print("testdata bytes", sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d)))
