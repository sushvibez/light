"""Reference outputs of a Kyutai STT release (kyutai/stt-1b-en_fr,
kyutai/stt-2.6b-en) on one audio file, from the release's own code:
delayed-streams-modeling scripts/stt_from_file_pytorch.py (imported from
DSM_SCRIPTS for tokens_to_timestamped_text) with the `moshi` package.

Two runs of the script's flow (sphn.read, julius.resample_frac to 24 kHz,
pad to whole frames, silence prefix and suffix chunks, streaming
mimi.encode + greedy LMGen.step per 80 ms chunk):
  bf16  the script as released (LM in bfloat16): tokens, text, word times
  f32   the LM in float32: tokens, word times and every step's text logits
        (for Light's teacher-forced comparison)

usage: python -I ref_kyutai_stt_real.py REPO_DIR AUDIO OUT DSM_SCRIPTS
Writes OUT/ref.json and OUT/ref.safetensors (audio24, codes, logits_f32).
"""
import itertools
import json
import math
import os
import sys
import time

import julius
import sphn
import torch
from safetensors.torch import save_file

import moshi.models

repo_dir, audio_path, out, dsm_scripts = sys.argv[1:5]
sys.path.insert(0, dsm_scripts)
import stt_from_file_pytorch  # noqa: E402
from stt_from_file_pytorch import tokens_to_timestamped_text  # noqa: E402


def patched_timestamps():
    """The script's function with its one crash fixed: when the last word
    has no closing token and more than 12.5 frames follow it, its bound
    start + frame_rate is a float tensor and the slice raises TypeError.
    Here the slice takes int(start):int(end); everything else (the times
    from the float bound included) is the release's code."""
    import inspect
    src = inspect.getsource(stt_from_file_pytorch.tokens_to_timestamped_text)
    old = "text = _decode(text_tokens[start:end])"
    assert old in src
    ns = dict(vars(stt_from_file_pytorch))
    exec(src.replace(old, "text = _decode(text_tokens[int(start):int(end)])"), ns)
    return ns["tokens_to_timestamped_text"]

os.makedirs(out, exist_ok=True)
torch.set_num_threads(os.cpu_count())
# from_hf_repo with local files: every path given, the repo is not contacted.
cfg = json.load(open(os.path.join(repo_dir, "config.json")))
info = moshi.models.loaders.CheckpointInfo.from_hf_repo(
    "kyutai/unused",
    moshi_weights=os.path.join(repo_dir, "model.safetensors"),
    mimi_weights=os.path.join(repo_dir, cfg["mimi_name"]),
    tokenizer=os.path.join(repo_dir, cfg["tokenizer_name"]),
    config_path=os.path.join(repo_dir, "config.json"),
)
mimi = info.get_mimi(device="cpu")
tokenizer = info.get_text_tokenizer()
audio_silence_prefix_seconds = info.stt_config.get("audio_silence_prefix_seconds", 1.0)
audio_delay_seconds = info.stt_config.get("audio_delay_seconds", 5.0)
padding_token_id = info.raw_config.get("text_padding_token_id", 3)

audio, input_sample_rate = sphn.read(audio_path)
audio = torch.from_numpy(audio)
audio = julius.resample_frac(audio, input_sample_rate, mimi.sample_rate)
audio24 = audio.clone()
if audio.shape[-1] % mimi.frame_size != 0:
    to_pad = mimi.frame_size - audio.shape[-1] % mimi.frame_size
    audio = torch.nn.functional.pad(audio, (0, to_pad))
n_prefix_chunks = math.ceil(audio_silence_prefix_seconds * mimi.frame_rate)
n_suffix_chunks = math.ceil(audio_delay_seconds * mimi.frame_rate)
offset_seconds = int(n_prefix_chunks / mimi.frame_rate) + audio_delay_seconds


def run(dtype, keep_logits):
    lm = info.get_moshi(device="cpu", dtype=dtype)
    rows = []
    hook = (lambda l: rows.append(l[0, 0, 0].float().clone())) if keep_logits else None
    lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0, on_text_logits_hook=hook)
    silence_chunk = torch.zeros((1, 1, mimi.frame_size), dtype=torch.float32)
    chunks = itertools.chain(
        itertools.repeat(silence_chunk, n_prefix_chunks),
        torch.split(audio[:, None], mimi.frame_size, dim=-1),
        itertools.repeat(silence_chunk, n_suffix_chunks),
    )
    acc, codes, pieces = [], [], []
    t0 = time.time()
    with torch.no_grad(), mimi.streaming(1), lm_gen.streaming(1):
        for chunk in chunks:
            audio_tokens = mimi.encode(chunk)
            text_tokens = lm_gen.step(audio_tokens)
            tok = text_tokens[0, 0, 0].item()
            if tok not in (0, 3):
                pieces.append(tokenizer.id_to_piece(tok).replace("▁", " "))
            acc.append(text_tokens)
            codes.append(audio_tokens[0, :, 0].clone())
    dt = time.time() - t0
    utt = torch.concat(acc, dim=-1)
    args = (utt, tokenizer, mimi.frame_rate)
    kw = dict(end_of_padding_id=0, padding_token_id=padding_token_id, offset_seconds=offset_seconds)
    patched = False
    try:
        timed = tokens_to_timestamped_text(*args, **kw)
    except TypeError as e:
        print("the release's tokens_to_timestamped_text failed:", e, "- using the int-slice fix")
        timed, patched = patched_timestamps()(*args, **kw), True
    del lm, lm_gen
    return {
        "tokens": utt.view(-1).tolist(),
        "text": "".join(pieces),
        "words": [{"text": w.text, "start": float(w.timestamp[0]), "end": float(w.timestamp[1])} for w in timed],
        "printed": " ".join(str(w) for w in timed),
        "timestamps_patched": patched,
        "seconds": dt,
        "steps_per_second": len(acc) / dt,
    }, torch.stack(codes), (torch.stack(rows) if keep_logits else None)


bf16, codes, _ = run(torch.bfloat16, False)
print("bf16:", bf16["text"])
print(bf16["printed"])
print(f"bf16 {len(bf16['tokens'])} steps in {bf16['seconds']:.1f}s ({bf16['steps_per_second']:.2f} steps/s)")
f32, codes32, logits = run(torch.float32, True)
print(f"f32  {len(f32['tokens'])} steps in {f32['seconds']:.1f}s; tokens equal bf16: {f32['tokens'] == bf16['tokens']}")
assert torch.equal(codes, codes32)
same = sum(a == b for a, b in zip(f32["tokens"], bf16["tokens"]))
print(f"f32 vs bf16 tokens: {same}/{len(bf16['tokens'])} equal; f32 text: {f32['text']}")

save_file({"audio24": audio24.float().contiguous(), "codes": codes.long().contiguous(),
           "logits_f32": logits.contiguous()}, os.path.join(out, "ref.safetensors"))
json.dump({
    "audio": os.path.basename(audio_path), "input_sample_rate": input_sample_rate,
    "audio24_samples": audio24.shape[-1], "n_prefix_chunks": n_prefix_chunks, "n_suffix_chunks": n_suffix_chunks,
    "offset_seconds": offset_seconds, "frame_rate": mimi.frame_rate, "bf16": bf16, "f32": f32,
    "torch": torch.__version__, "moshi": getattr(moshi, "__version__", ""),
}, open(os.path.join(out, "ref.json"), "w"), indent=1, ensure_ascii=False)
print("wrote", out)
