#!/usr/bin/env python3
"""Real-weight Veena reference for models/veena_real_test.go: the model
card's generate_speech on maya-research/Veena (Llama 3B, 7.6 GB of BF16
safetensors, Apache 2.0) with greedy decoding (do_sample=False; the card
samples at temperature 0.4, top_p 0.9), its repetition penalty 1.05, its
stop tokens and reply budget, then decode_snac_tokens through
hubertsiuzdak/snac_24khz (snac's own modules: pip install snac, or
SNAC_CODE=<a checkout>; F32 on the CPU) with the decoder noise recorded.

    python -I scripts/verify/ref_veena_real.py <out_dir> [repo]

Environment:
  TEXTS    "|"-separated sentences (default: a Hindi, an English and a
           code-mixed one from the card)
  SPEAKER  kavya (default), agastya, maitri or vinaya
  DEVICE   cuda (default) or cpu
  DTYPE    bf16 (default, the released dtype; 7.6 GB on the card) or f32
           (15 GB: CPU only on a 16 GB card)

Writes <out_dir>/ref.safetensors, per sentence i: prompt.<i> (the card's
prompt ids), logits.<i> (the prompt's last logits, F32), reply.<i> (the
generated tokens without the stop token), margin.<i> (the top-2 margin
of every step after the penalty), audio.<i> and noise.<i>.<block> (SNAC's
decoder noise); ref_<i>.wav (24 kHz) and ref.json (repo, speaker, texts,
dtype, tokens per second, peak memory, versions).
"""
import json, os, sys, time, wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import ref_snac  # noqa: E402

START_OF_SPEECH, END_OF_SPEECH, START_OF_HUMAN, END_OF_HUMAN = 128257, 128258, 128259, 128260
START_OF_AI, END_OF_AI, AUDIO_CODE_BASE_OFFSET = 128261, 128262, 128266
TEXTS = ["आज मैंने एक नई तकनीक के बारे में सीखा जो कृत्रिम बुद्धिमत्ता का उपयोग करके मानव जैसी आवाज़ उत्पन्न कर सकती है।",
         "Today I learned about a new technology that can generate human-like speech.",
         "मैं तो पूरा presentation prepare कर चुका हूं! कल रात को ही मैंने पूरा code base चेक किया।"]

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "maya-research/Veena"
texts = [s for s in os.environ.get("TEXTS", "").split("|") if s.strip()] or TEXTS
speaker = os.environ.get("SPEAKER", "kavya")
dev = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
dt = {"bf16": torch.bfloat16, "f32": torch.float32}[os.environ.get("DTYPE", "bf16")]
torch.backends.cuda.matmul.allow_tf32 = False
os.makedirs(out_dir, exist_ok=True)

t0 = time.time()
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dt).to(dev).eval()
load_s = time.time() - t0

root = os.environ.get("SNAC_CODE")
if not root:
    import snac as pkg
    root = os.path.dirname(os.path.dirname(os.path.abspath(pkg.__file__)))
mods = ref_snac.load_snac(root)
codec = mods["snac"].SNAC.from_pretrained("hubertsiuzdak/snac_24khz").float().eval()


def decode(tokens, seed):
    """decode_snac_tokens of the card, with the noise recorded."""
    snac_tokens = [t for t in tokens if AUDIO_CODE_BASE_OFFSET <= t < AUDIO_CODE_BASE_OFFSET + 7 * 4096]
    snac_tokens = snac_tokens[:len(snac_tokens) // 7 * 7]
    if not snac_tokens:
        return None, []
    lv = [[], [], []]
    off = [AUDIO_CODE_BASE_OFFSET + i * 4096 for i in range(7)]
    for i in range(0, len(snac_tokens), 7):
        lv[0].append(snac_tokens[i] - off[0])
        lv[1] += [snac_tokens[i + 1] - off[1], snac_tokens[i + 4] - off[4]]
        lv[2] += [snac_tokens[i + 2] - off[2], snac_tokens[i + 3] - off[3], snac_tokens[i + 5] - off[5],
                  snac_tokens[i + 6] - off[6]]
    rec = ref_snac.NoiseRecorder(mods["layers"], seed)
    with torch.no_grad():
        audio = codec.decode([torch.tensor(c, dtype=torch.int32)[None] for c in lv])
    return audio.squeeze().clamp(-1, 1).float(), rec.noise


def save_wav(path, audio):
    pcm = (np.clip(audio.numpy(), -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
        w.writeframes(pcm.tobytes())


tensors, runs = {}, []
for i, text in enumerate(texts):
    ids = tok.encode(f"<spk_{speaker}> {text}", add_special_tokens=False)
    prompt = [START_OF_HUMAN] + ids + [END_OF_HUMAN, START_OF_AI, START_OF_SPEECH]
    budget = min(int(len(text) * 1.3) * 7 + 21, 700)
    x = torch.tensor([prompt], device=dev)
    with torch.no_grad():
        logits = model(x).logits[0, -1].float().cpu()
        if dev == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        g = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=budget, do_sample=False,
                           repetition_penalty=1.05, eos_token_id=[END_OF_SPEECH, END_OF_AI], pad_token_id=tok.pad_token_id,
                           output_scores=True, return_dict_in_generate=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        gen_s = time.time() - t1
    reply = g.sequences[0, len(prompt):].tolist()
    if reply and reply[-1] in (END_OF_SPEECH, END_OF_AI):
        reply = reply[:-1]
    margins = []
    for s in g.scores:
        top = s[0].float().topk(2).values
        margins.append(float(top[0] - top[1]))
    audio, noise = decode(reply, 10 + i)
    tensors[f"prompt.{i}"] = torch.tensor(prompt, dtype=torch.int64)
    tensors[f"logits.{i}"] = logits.contiguous()
    tensors[f"reply.{i}"] = torch.tensor(reply, dtype=torch.int64)
    tensors[f"margin.{i}"] = torch.tensor(margins, dtype=torch.float32)
    if audio is not None:
        tensors[f"audio.{i}"] = audio.contiguous()
        for b, n in enumerate(noise):
            tensors[f"noise.{i}.{b}"] = n.contiguous()
        save_wav(os.path.join(out_dir, f"ref_{i}.wav"), audio)
    runs.append(dict(text=text, budget=budget, tokens=len(reply), generate_s=gen_s,
                     tokens_per_s=len(g.scores) / gen_s if gen_s else None,
                     seconds=(audio.numel() / 24000) if audio is not None else 0, min_margin=min(margins)))
    print(f"{i}: {len(reply)} tokens in {gen_s:.1f} s ({runs[-1]['tokens_per_s']:.1f} tok/s), "
          f"{runs[-1]['seconds']:.2f} s of audio, smallest margin {min(margins):.3f}", flush=True)

meta = dict(model="veena", repo=repo, speaker=speaker, texts=texts, device=dev, dtype=str(dt).replace("torch.", ""),
            repetition_penalty=1.05, runs=runs, load_s=load_s, torch=torch.__version__,
            transformers=__import__("transformers").__version__)
if torch.cuda.is_available():
    meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out_dir)
