#!/usr/bin/env python3
"""Real-weight Breeze TTS 2 reference for models/breeze_tts_real_test.go:
the official breeze-tts code (Apache 2.0) on BreezeBlue/Breeze-TTS-2
(weights: BreezeBlue Research and Non-Commercial License; 7.0 GB of BF16
safetensors plus the 0.7 GB Qwen3-TTS 12 Hz audio tokenizer) with greedy
decoding and breeze_infer's repetition penalty 1.1, and the audio tokenizer's
decoder (qwen-tts 0.1.1, Apache 2.0) in F32 on the CPU.

    python -I scripts/verify/ref_breeze_tts_real.py <out_dir> [repo]

Environment:
  BREEZE_CODE            a breeze-tts checkout (default: cloned at the
                         pinned commit into $LIGHT_SRC/breeze-tts)
  QWEN_TTS_CODE          a folder holding qwen_tts/ (default: the qwen-tts
                         0.1.1 wheel unpacked into $LIGHT_SRC/qwen-tts)
  TRANSFORMERS_PACKAGES  a folder put first on sys.path, with transformers
                         4.57.3 (the repo's pin; 4.57.1 fails in
                         check_model_inputs)
  DEVICE                 cuda (default when present) or cpu
  DTYPE                  bf16 (default, the released dtype) or f32
  FRAMES                 frames per prompt at most (default 120, 9.6 s)

Prompts (breeze_infer's templates): an English and a Chinese sentence
(tts_plain, speaker S0), and the English one with an instruction and CFG
scale 4 against the plain prompt (tts_instruction).

Writes <out_dir>/ref.safetensors, per prompt i: prompt.<i> (ids),
negative.<i> (the CFG prompt, when used), logits.<i> (the backbone's first
logits, F32), depth_logits.<i> (the depth decoder's logits for frame 0,
teacher forced on the generated codes), frames.<i> (greedy, (n, 16)) and
audio.<i> (the decoder's chunked_decode of frames.<i>); ref_<i>.wav and
ref.json (repo, prompts, dtype, frames per second, versions).
"""
import importlib
import json
import os
import subprocess
import sys
import time
import types
import wave

BREEZE_COMMIT = "a43d19e718b322e1cb3b2aa66f6d37d7945f4b21"

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "BreezeBlue/Breeze-TTS-2"
src = os.environ.get("LIGHT_SRC", os.path.join(out_dir, "_src"))
os.makedirs(out_dir, exist_ok=True)
os.makedirs(src, exist_ok=True)
if os.environ.get("TRANSFORMERS_PACKAGES"):
    sys.path.insert(0, os.environ["TRANSFORMERS_PACKAGES"])

breeze_src = os.environ.get("BREEZE_CODE")
if not breeze_src:
    breeze_src = os.path.join(src, "breeze-tts")
    if not os.path.isdir(os.path.join(breeze_src, ".git")):
        subprocess.run(["git", "clone", "-q", "https://github.com/breezeblue-ai/breeze-tts", breeze_src], check=True)
    subprocess.run(["git", "-C", breeze_src, "checkout", "-q", BREEZE_COMMIT], check=True)
qwen_src = os.environ.get("QWEN_TTS_CODE")
if not qwen_src:
    qwen_src = os.path.join(src, "qwen-tts")
    if not os.path.isdir(os.path.join(qwen_src, "qwen_tts")):
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "qwen-tts==0.1.1", "-d", qwen_src],
                       check=True)
        import zipfile
        whl = [f for f in os.listdir(qwen_src) if f.endswith(".whl")][0]
        zipfile.ZipFile(os.path.join(qwen_src, whl)).extractall(qwen_src)
sys.path.insert(0, breeze_src)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

# The 12 Hz tokenizer modules without qwen_tts/__init__ (the whole TTS stack).
pkg = types.ModuleType("qwen_tts_12hz")
pkg.__path__ = [os.path.join(qwen_src, "qwen_tts", "core", "tokenizer_12hz")]
sys.modules["qwen_tts_12hz"] = pkg
qcfg_mod = importlib.import_module("qwen_tts_12hz.configuration_qwen3_tts_tokenizer_v2")
qmod = importlib.import_module("qwen_tts_12hz.modeling_qwen3_tts_tokenizer_v2")

from models.breeze import BreezeForConditionalGeneration  # noqa: E402

dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
dt = {"bf16": torch.bfloat16, "f32": torch.float32}[os.environ.get("DTYPE", "bf16")]
FRAMES = int(os.environ.get("FRAMES", "120"))
PENALTY, CFG = 1.1, 4.0
torch.backends.cuda.matmul.allow_tf32 = False

t0 = time.time()
local = snapshot_download(repo)
tok = AutoTokenizer.from_pretrained(local)
model = BreezeForConditionalGeneration.from_pretrained(local, dtype=dt, attn_implementation="eager").to(dev).eval()
if dt == torch.float32:
    model = model.float()  # breeze.py builds its text encoder in BF16 whatever dtype is asked
with open(os.path.join(local, "audio_tokenizer", "config.json")) as f:
    acfg = json.load(f)
dconf = qcfg_mod.Qwen3TTSTokenizerV2DecoderConfig(**acfg["decoder_config"])
dconf._attn_implementation = "eager"
decoder = qmod.Qwen3TTSTokenizerV2Decoder(dconf).float().eval()
sd = load_file(os.path.join(local, "audio_tokenizer", "model.safetensors"))
missing, _ = decoder.load_state_dict({k[len("decoder."):]: v.float() for k, v in sd.items() if k.startswith("decoder.")},
                                     strict=False)
assert not missing, missing
load_s = time.time() - t0
K = model.config.num_codebooks

EN = "Today I learned about a new technology that can generate human-like speech."
ZH = "今天天氣很好，我們一起去公園散步吧。"
INSTR = "A warm, calm female voice speaking slowly and clearly."
REQUESTS = [dict(text=EN, speaker="S0"), dict(text=ZH, speaker="S0"),
            dict(text=EN, speaker="S0", instruction=INSTR, cfg_scale=CFG)]


def ids_of(text):
    """breeze_infer.templates: one text segment, tokenized with its <bos>."""
    return tok(text, add_special_tokens=True)["input_ids"]


def inputs(ids):
    t = torch.tensor([ids], device=dev)
    return dict(input_ids=t, attention_mask=torch.ones_like(t), text_ids_mask=torch.ones_like(t, dtype=torch.bool),
                text_ids_len=torch.tensor([len(ids)], device=dev))


def save_wav(path, audio):
    pcm = (np.clip(audio.numpy(), -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
        w.writeframes(pcm.tobytes())


gen_kw = dict(do_sample=False, depth_decoder_do_sample=False, max_new_tokens=FRAMES, repetition_penalty=PENALTY,
              top_k=None, top_p=None, temperature=None, depth_decoder_top_k=None, depth_decoder_top_p=None,
              depth_decoder_temperature=None)
tensors, runs = {}, []
for i, req in enumerate(REQUESTS):
    if req.get("instruction"):
        # tts_instruction, its negative the tts_plain prompt
        prompt = ids_of(f"[{req['speaker']}]<ins_bos>{req['instruction']}<ins_eos>{req['text']}")
        negative = ids_of(f"[{req['speaker']}]{req['text']}")
    else:
        prompt, negative = ids_of(f"[{req['speaker']}]{req['text']}"), None
    p = inputs(prompt)
    with torch.no_grad():
        logits = model(**p, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        kw = dict(gen_kw)
        if negative is not None:
            n = inputs(negative)
            kw.update(cfg_scale=req["cfg_scale"], cfg_negative_prompt_ids=n["input_ids"],
                      cfg_negative_prompt_attention_mask=n["attention_mask"],
                      cfg_negative_text_ids_mask=n["text_ids_mask"], cfg_negative_text_ids_len=n["text_ids_len"])
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        frames = model.generate(**p, **kw)
        if dev == "cuda":
            torch.cuda.synchronize()
        gen_s = time.time() - t1
        frames = frames[0] if not isinstance(frames, torch.Tensor) else frames
        frames = frames.reshape(-1, K).cpu()
        pad = (frames == model.config.codebook_pad_token_id).all(-1).nonzero()
        if pad.numel():
            frames = frames[: int(pad[0])]
        merged = model._merge_input_ids_with_input_values(**p)
        bh = model.backbone_model(inputs_embeds=merged["inputs_embeds"], attention_mask=p["attention_mask"]).last_hidden_state
        dd = model.depth_decoder(input_ids=torch.cat([torch.zeros(1, 1, dtype=torch.long), frames[:1, :K - 1]], 1).to(dev),
                                 backbone_last_hidden_state=bh[:, -1], use_cache=False)
        audio = decoder.chunked_decode(frames.T.unsqueeze(0).long()).reshape(-1).float()
    tensors[f"prompt.{i}"] = torch.tensor(prompt, dtype=torch.int64)
    if negative is not None:
        tensors[f"negative.{i}"] = torch.tensor(negative, dtype=torch.int64)
    tensors[f"logits.{i}"] = logits.contiguous()
    tensors[f"depth_logits.{i}"] = dd.logits[0].float().cpu().contiguous()
    tensors[f"frames.{i}"] = frames.to(torch.int64).contiguous()
    tensors[f"audio.{i}"] = audio.contiguous()
    save_wav(os.path.join(out_dir, f"ref_{i}.wav"), audio)
    top = logits[: model.config.codec_config.codebook_size].topk(2).values
    runs.append(dict(text=req["text"], instruction=req.get("instruction", ""), cfg_scale=req.get("cfg_scale", 1.0),
                     frames=int(frames.shape[0]), generate_s=gen_s, frames_per_s=frames.shape[0] / gen_s,
                     seconds=audio.numel() / 24000, first_margin=float(top[0] - top[1])))
    print(f"{i}: {frames.shape[0]} frames in {gen_s:.1f} s ({runs[-1]['frames_per_s']:.1f} frames/s), "
          f"{runs[-1]['seconds']:.2f} s of audio", flush=True)

meta = dict(model="breeze_tts", repo=repo, device=dev, dtype=str(dt).replace("torch.", ""), max_frames=FRAMES,
            repetition_penalty=PENALTY, runs=runs, load_s=load_s, torch=torch.__version__,
            transformers=__import__("transformers").__version__, breeze_commit=BREEZE_COMMIT)
if torch.cuda.is_available():
    meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out_dir)
