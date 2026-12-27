#!/usr/bin/env python3
"""Real-weight Qwen3-Omni reference for models/qwen3_omni_real_test.go:
transformers' Qwen3OmniMoeForConditionalGeneration (eager attention, TF32
off) on Qwen/Qwen3-Omni-30B-A3B-Instruct.

    python -I scripts/verify/ref_qwen3_omni_real.py <out_dir> [repo]

Thinker cases (the processor's chat template, no system prompt, greedy):
  audio        a LibriSpeech clip (Qwen2-Audio's sample 1272-128104-0000.flac,
               16 kHz) and "Transcribe this audio."
  image        COCO val2017 000000039769.jpg and "Describe this image in one
               sentence."
  video        a drawn clip (shapes moving on a gradient, 640x360 at 30 fps,
               as long as the speech clip), frames sampled at 2 fps by the
               video processor's sample_frames, and "Describe what happens in
               this video."
  video_audio  the same clip with the speech clip as its sound track
               (use_audio_in_video) and "What happens in this video, and what
               is said?"
A synthetic chirp / gradient stands in when a download fails.
With SPEECH=1 (needs the talker: about 70 GB in BF16) the audio case is
also spoken: model.generate with a greedy talker (speaker Ethan), its
thinker tokens, the codec codes and the waveform.

Environment: DEVICE cpu (default) or cuda; DTYPE f32 (default) or bf16;
TOKENS greedy tokens per case (default 32); SPEECH 1 to speak; CASES a
comma-separated subset.

Writes <out_dir>/ref.safetensors: wav, frames (the drawn clip, uint8),
<case>.mel0 (128, frames), <case>.image / <case>.video (patches),
<case>.audio_feat / <case>.image_feat (the encoders' outputs, when a hook
caught them; image_feat is the video's for the video cases), <case>.logits
(the prompt's last-position logits), speech.wav; image.png; ref.json
(repo, dtype, per case the ids, mel frames, image / video grid, sampled
frame indices, seconds per grid, greedy ids and text, top-2 margin,
timings; speech: the thinker tokens and codes).
"""
import io
import json
import os
import sys
import time
import urllib.request

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3OmniMoeForConditionalGeneration
from transformers.video_utils import VideoMetadata

out = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-Omni-30B-A3B-Instruct"
os.makedirs(out, exist_ok=True)
dev = os.environ.get("DEVICE", "cpu")
DT = {"f32": torch.float32, "bf16": torch.bfloat16}[os.environ.get("DTYPE", "f32")]
N = int(os.environ.get("TOKENS", "32"))
SPEECH = os.environ.get("SPEECH") == "1"
ONLY = [c for c in os.environ.get("CASES", "").split(",") if c]
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

AUDIO_URL = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/1272-128104-0000.flac"
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
VIDEO_FPS, SAMPLE_FPS = 30.0, 2.0

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "light-verify"})
    return urllib.request.urlopen(req, timeout=60).read()


def load_audio():
    try:
        import librosa
        wav, _ = librosa.load(io.BytesIO(fetch(AUDIO_URL)), sr=16000, mono=True)
        return wav.astype(np.float32), AUDIO_URL
    except Exception as e:  # noqa: BLE001
        print("audio download failed, a chirp instead:", e)
        t = np.arange(16000 * 4) / 16000
        return (0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t)).astype(np.float32), "chirp"


def load_image():
    try:
        return Image.open(io.BytesIO(fetch(IMAGE_URL))).convert("RGB"), IMAGE_URL
    except Exception as e:  # noqa: BLE001
        print("image download failed, a gradient instead:", e)
        a = np.zeros((320, 480, 3), np.uint8)
        a[..., 0] = np.linspace(0, 255, 480)[None]
        a[..., 1] = np.linspace(0, 255, 320)[:, None]
        return Image.fromarray(a), "gradient"


def draw_clip(seconds):
    """A red ball rolling left to right and a blue square falling, on a
    gradient sky over green ground (640x360, 30 fps)."""
    T, H, W = int(round(seconds * VIDEO_FPS)), 360, 640
    yy, xx = np.mgrid[0:H, 0:W]
    bg = np.zeros((H, W, 3), np.uint8)
    bg[..., 0] = 120 + 60 * yy // H
    bg[..., 1] = 170 + 50 * yy // H
    bg[..., 2] = 250 - 40 * yy // H
    bg[yy > 270] = [60, 150, 60]
    frames = np.empty((T, H, W, 3), np.uint8)
    for t in range(T):
        f = bg.copy()
        cx, cy = 60 + (W - 120) * t / max(T - 1, 1), 240
        f[(xx - cx) ** 2 + (yy - cy) ** 2 < 30 ** 2] = [220, 30, 30]
        sy = int(20 + 200 * t / max(T - 1, 1))
        f[sy:sy + 50, 420:470] = [30, 40, 200]
        frames[t] = f
    return frames


t0 = time.time()
local = snapshot_download(repo, ignore_patterns=["*.bin"])  # spk_dict.pt: the processor loads it
processor = AutoProcessor.from_pretrained(local)
kw = dict(dtype=DT, attn_implementation="eager")
if dev == "cuda":
    kw["device_map"] = "cuda"  # straight to the card: the model in BF16 is about 70 GB
if not SPEECH:
    kw["enable_audio_output"] = False
try:
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(local, **kw)
except TypeError:
    kw.pop("enable_audio_output", None)
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(local, **kw)
if not SPEECH and hasattr(model, "disable_talker"):
    model.disable_talker()
model = model.to(dev).eval()
thinker = model.thinker
if SPEECH:
    # transformers 5.27 reads audio_config.n_window from the talker's own config in its
    # get_rope_index (the talker config has none): lend it the thinker's.
    model.talker.config.audio_config = model.config.thinker_config.audio_config
load_s = time.time() - t0
D = thinker.config.text_config.hidden_size if hasattr(thinker.config, "text_config") else thinker.config.hidden_size

caught = {}


def hook(key):
    def f(_mod, _inp, o):
        cands = [o] if torch.is_tensor(o) else []
        for name in ("pooler_output", "last_hidden_state"):
            v = getattr(o, name, None)
            if torch.is_tensor(v):
                cands.append(v)
        if isinstance(o, (tuple, list)):
            cands += [v for v in o if torch.is_tensor(v)]
        for v in cands:
            v = v.reshape(-1, v.shape[-1]) if v.dim() > 2 and v.shape[0] == 1 else v
            if v.dim() == 2 and v.shape[-1] == D:
                caught[key] = v.detach().float().cpu().contiguous()
                return
    return f


audio_tower = getattr(thinker, "audio_tower", None) or thinker.model.audio_tower
visual = getattr(thinker, "visual", None) or thinker.model.visual
audio_tower.register_forward_hook(hook("audio_feat"))
visual.register_forward_hook(hook("image_feat"))

wav, wav_src = load_audio()
img, img_src = load_image()
img.save(os.path.join(out, "image.png"))
clip = draw_clip(len(wav) / 16000)
vp = processor.video_processor
sampled = [int(i) for i in vp.sample_frames(VideoMetadata(total_num_frames=len(clip), fps=VIDEO_FPS), fps=SAMPLE_FPS)]
vkw = {"fps": SAMPLE_FPS, "do_sample_frames": False}
CASES = {
    "audio": dict(content=[{"type": "audio", "audio": "clip"}, {"type": "text", "text": "Transcribe this audio."}],
                  audio=[wav]),
    "image": dict(content=[{"type": "image", "image": "img"}, {"type": "text", "text": "Describe this image in one sentence."}],
                  images=[img]),
    "video": dict(content=[{"type": "video", "video": "clip"}, {"type": "text", "text": "Describe what happens in this video."}],
                  videos=[clip[sampled]], videos_kwargs=vkw),
    "video_audio": dict(content=[{"type": "video", "video": "clip"},
                                 {"type": "text", "text": "What happens in this video, and what is said?"}],
                        videos=[clip[sampled]], videos_kwargs=vkw, audio=[wav], audio_from_video_indices=[0],
                        use_audio_in_video=True),
}

tensors = {"wav": torch.from_numpy(wav), "frames": torch.from_numpy(clip)}
meta_cases = []
inputs_of = {}
for name, c in CASES.items():
    if ONLY and name not in ONLY:
        continue
    conv = [{"role": "user", "content": c["content"]}]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    kw = dict(text=[text], return_tensors="pt", padding=True)
    for k in ("audio", "images", "videos", "videos_kwargs", "audio_from_video_indices", "use_audio_in_video"):
        if k in c:
            kw[k] = c[k]
    inputs = processor(**kw)
    aiv = bool(c.get("use_audio_in_video"))
    case = dict(name=name, prompt=text, ids=inputs["input_ids"][0].tolist(), audio_in_video=aiv)
    if "input_features" in inputs:
        fr = int(inputs["feature_attention_mask"][0].sum())
        tensors[f"{name}.mel0"] = inputs["input_features"][0, :, :fr].float().contiguous()
        case["mel_frames"] = [fr]
    if "pixel_values" in inputs:
        tensors[f"{name}.image"] = inputs["pixel_values"].float().contiguous()
        case["image_grid"] = inputs["image_grid_thw"][0].tolist()
    if "pixel_values_videos" in inputs:
        tensors[f"{name}.video"] = inputs["pixel_values_videos"].float().contiguous()
        case["video_grid"] = inputs["video_grid_thw"][0].tolist()
        case["video_seconds_per_grid"] = float(inputs["video_second_per_grid"][0])
        case["video_indices"], case["video_fps"], case["sample_fps"] = sampled, VIDEO_FPS, SAMPLE_FPS
    inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    for k in ("input_features", "pixel_values", "pixel_values_videos"):
        if k in inputs:
            inputs[k] = inputs[k].to(DT)
    if "video_second_per_grid" in inputs and not torch.is_tensor(inputs["video_second_per_grid"]):
        inputs["video_second_per_grid"] = torch.tensor(inputs["video_second_per_grid"])
    if aiv:
        inputs["use_audio_in_video"] = True
    inputs_of[name] = inputs
    caught.clear()
    with torch.no_grad():
        logits = thinker(**inputs).logits[0, -1].float().cpu()
        for k, v in caught.items():
            tensors[f"{name}.{k}"] = v
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        gen = thinker.generate(**inputs, max_new_tokens=N, do_sample=False, num_beams=1, top_p=None, top_k=None,
                               temperature=None)
        if dev == "cuda":
            torch.cuda.synchronize()
        gen_s = time.time() - t1
    seq = gen.sequences if hasattr(gen, "sequences") else gen
    new = seq[0, inputs["input_ids"].shape[1]:].tolist()
    tensors[f"{name}.logits"] = logits.contiguous()
    top = logits.topk(2).values
    case.update(gen=new, gen_text=processor.batch_decode([new], skip_special_tokens=True)[0],
                first_margin=float(top[0] - top[1]), generate_s=gen_s, tokens_per_s=len(new) / gen_s,
                features=sorted(caught))
    meta_cases.append(case)
    print(f"{name}: {len(case['ids'])} prompt ids, {len(new)} tokens in {gen_s:.1f} s: {case['gen_text']!r}; "
          f"features {sorted(caught)}", flush=True)

meta = dict(model="qwen3_omni_moe", repo=repo, local=local, device=dev, dtype=str(DT).replace("torch.", ""), audio=wav_src, image=img_src,
            cases=meta_cases, load_s=load_s, torch=torch.__version__,
            transformers=__import__("transformers").__version__)

if SPEECH and "audio" in inputs_of:
    seen = {}
    orig = model.code2wav.chunked_decode

    def rec(codes, **k):
        seen["codes"] = codes.clone()
        return orig(codes, **k)

    model.code2wav.chunked_decode = rec
    inputs = inputs_of["audio"]
    with torch.no_grad():
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        seq, swav = model.generate(**inputs, speaker="Ethan", return_audio=True, thinker_max_new_tokens=N,
                                   thinker_do_sample=False, talker_do_sample=False, talker_max_new_tokens=400)
        if dev == "cuda":
            torch.cuda.synchronize()
        sp_s = time.time() - t1
    codes = seen["codes"][0].long().cpu()
    tensors["speech.wav"] = swav.reshape(-1).float().cpu().contiguous()
    new = seq[0, inputs["input_ids"].shape[1]:].tolist()
    meta["speech"] = dict(case="audio", speaker="ethan", gen=new, codes=codes.tolist(), seconds=sp_s,
                          wav_samples=int(swav.numel()),
                          text=processor.batch_decode([new], skip_special_tokens=True)[0])
    print(f"speech: {len(new)} thinker tokens, codes {tuple(codes.shape)}, {swav.numel() / 24000:.1f} s of audio "
          f"in {sp_s:.1f} s: {meta['speech']['text']!r}", flush=True)

if torch.cuda.is_available():
    meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
save_file(tensors, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
