"""Real-weight reference for Cohere Transcribe 2 (models/cohere_asr_real_test.go).

Usage: python -I -X utf8 ref_cohere_asr_real.py <model dir> <out dir>

<model dir> is a snapshot of CohereLabs/cohere-transcribe-2.0 or
CohereLabs/cohere-transcribe-2.0-nano. Runs the release's own classes
(transformers >= 5.27, CohereAsrV2ForConditionalGeneration in F32 on the CPU)
on three short clips under open licences:

  rel_en     the release's tests/audio/en_us-1671__row_000110.wav (Apache 2.0)
  fleurs_en  FLEURS en_us test 0346 (CC BY 4.0), from
             hf-internal-testing/dummy-audio-samples
  fleurs_es  FLEURS Spanish sample (CC BY 4.0), same dataset

and saves, per clip, the 16 kHz samples, the dithered log-mel features, the
encoder output, the word timestamp head's logits (a subset of columns: the
CTC labels of every transcript, blank, and random ones) and the word boundary
logits; per request (clip, language or detection, verbatim or clean), the
prompt ids, the greedy sequence (generate with return_alignment_logits=True),
every step's logits (teacher-forced forward, a subset of columns), the decoded
text and align_word_timestamps on it, with and without the boundary logits.
With REF_BF16=1 it also runs the release in BF16 and records how far its
encoder and step logits are from F32, and its own greedy texts (meta "bf16").

torchaudio's forced_align / merge_tokens are used when torchaudio has them;
otherwise the transcription of its CPU kernel in ref_cohere_asr_tiny.py.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

import transformers.models.cohere_asr_v2.processing_cohere_asr_v2 as P
from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor
from transformers.audio_utils import load_audio

model_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
rng = np.random.default_rng(0)

aligner = "torchaudio"
try:
    from torchaudio.functional import forced_align, merge_tokens  # noqa: F401
    P.forced_align, P.merge_tokens = forced_align, merge_tokens
except Exception:  # no torchaudio, or a release without forced_align
    aligner = "python"
    sys.argv = [sys.argv[0]]
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "tinyref_kernels", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_cohere_asr_tiny.py"))
    src = open(spec.origin, encoding="utf-8").read()
    # only the two kernels (and their TokenSpan) from the tiny script
    start, end = src.index("def forced_align"), src.index("P.forced_align = forced_align")
    ns = {"np": np, "torch": torch}
    exec(src[start:end], ns)
    P.forced_align, P.merge_tokens = ns["forced_align"], ns["merge_tokens"]
    P.CohereAsrV2Processor.align_word_timestamps = P.CohereAsrV2Processor.align_word_timestamps.__wrapped__
print("aligner:", aligner)

CLIPS = {
    "rel_en": ("CohereLabs/cohere-transcribe-2.0", "model", "tests/audio/en_us-1671__row_000110.wav"),
    "fleurs_en": ("hf-internal-testing/dummy-audio-samples", "dataset", "fleurs_en_us_test_0346.wav"),
    "fleurs_es": ("hf-internal-testing/dummy-audio-samples", "dataset", "fleur_es_sample.wav"),
}
REQUESTS = [("rel_en", "en", "verbatim"), ("fleurs_en", "en", "verbatim"), ("fleurs_en", "en", "clean"),
            ("fleurs_es", "es", "verbatim"), ("fleurs_es", None, "verbatim")]

proc = CohereAsrV2Processor.from_pretrained(model_dir)
t0 = time.time()
model = CohereAsrV2ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
print(f"loaded in {time.time() - t0:.1f}s, {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")
SR = proc.feature_extractor.sampling_rate
Va = model.config.alignment_head_config.vocab_size
Vd = model.config.decoder_config.vocab_size

ref, meta = {}, {"model": os.path.basename(os.path.normpath(model_dir)), "aligner": aligner, "clips": {}, "requests": []}
enc_cache = {}
for name, (repo, kind, fname) in CLIPS.items():
    audio = load_audio(hf_hub_download(repo, fname, repo_type=kind), sampling_rate=SR).astype(np.float32)
    inputs = proc.apply_transcription_request(audio, language="en", sampling_rate=SR)
    assert inputs["input_features"].shape[0] == 1, "clip was split into chunks"
    feats = inputs["input_features"].float()
    mask = inputs["attention_mask"]
    t0 = time.time()
    with torch.no_grad():
        enc = model.model.encoder(feats, attention_mask=mask, output_hidden_states=True)
        align = model.get_alignment_logits(enc, feats, mask)
    enc_s = time.time() - t0
    frames = int(mask.sum())
    Te = -(-frames // 8)
    enc_cache[name] = (feats, mask, align)
    ref[name + ".audio"] = torch.from_numpy(audio)
    ref[name + ".features"] = feats[0, :frames].T.contiguous()  # (128, frames)
    ref[name + ".enc"] = enc.last_hidden_state[0, :Te]
    ref[name + ".boundary"] = align.word_boundary_logits[0, :frames]
    meta["clips"][name] = {"source": f"{repo}/{fname}", "seconds": len(audio) / SR, "frames": frames,
                           "enc_frames": Te, "encode_seconds": enc_s}
    print(name, meta["clips"][name])

labels_by_clip = {n: set() for n in CLIPS}
for i, (clip, lang, mode) in enumerate(REQUESTS):
    feats, mask, align = enc_cache[clip]
    audio = ref[clip + ".audio"].numpy()
    inputs = proc.apply_transcription_request(audio, language=lang, transcript_mode=mode, sampling_rate=SR)
    assert torch.equal(inputs["input_features"].float(), feats)
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(**inputs.to(dtype=torch.float32), max_new_tokens=256, do_sample=False,
                             return_alignment_logits=True)
    gen_s = time.time() - t0
    seq = gen.sequences
    n_prompt = inputs["decoder_input_ids"].shape[1]
    with torch.no_grad():
        fwd = model(input_features=feats, attention_mask=mask, decoder_input_ids=seq[:, :-1])
    assert torch.equal(fwd.logits.argmax(-1)[0, n_prompt - 1:], seq[0, n_prompt:])
    assert torch.equal(gen.alignment_logits.word_timestamp_logits, align.word_timestamp_logits)
    text = proc.decode(seq, skip_special_tokens=True)
    text = text[0] if isinstance(text, list) else text
    aligned = proc.align_word_timestamps([text], gen.alignment_logits, mask, language=lang)[0]
    aligned_ctc = proc.align_word_timestamps(
        [text], P.CohereAsrV2AlignmentLogits(word_timestamp_logits=align.word_timestamp_logits), mask,
        language=lang)[0]
    no_space = lang in ("zh", "ja") or (lang is None and P._is_chinese_or_japanese_script(text))
    for _, ls in proc._map_to_ctc_labels(text, no_space):
        labels_by_clip[clip] |= set(ls)
    step_cols = sorted(set(range(16)) | set(seq[0].tolist()) | set(rng.integers(0, Vd, 48).tolist()))
    ref[f"req{i}.steps"] = fwd.logits[0, n_prompt - 1:, step_cols].contiguous()
    meta["requests"].append({
        "clip": clip, "language": lang or "", "mode": mode, "prompt": inputs["decoder_input_ids"][0].tolist(),
        "sequence": seq[0].tolist(), "text": text, "step_cols": step_cols, "generate_seconds": gen_s,
        "aligned": aligned, "aligned_ctc": aligned_ctc,
    })
    print(i, clip, lang, mode, f"{gen_s:.1f}s", repr(text))
    print("  ", [(c["text"], c["timestamp"]) for c in aligned["chunks"][:6]])

meta["ctc_cols"] = {}
for clip, (feats, mask, align) in enc_cache.items():
    cols = sorted(set(range(32)) | labels_by_clip[clip] | {Va - 1} | set(rng.integers(0, Va, 64).tolist()))
    Te = meta["clips"][clip]["enc_frames"]
    ref[clip + ".ctc"] = align.word_timestamp_logits[0, :Te, cols].contiguous()
    meta["ctc_cols"][clip] = cols

save_file({k: v.float().contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


if os.environ.get("REF_BF16") == "1":
    # the release in BF16 (its checkpoint's dtype), the yardstick for Light's 16-bit weights: how far its encoder
    # and step logits (teacher-forced on the F32 run) are from F32, and its own greedy texts
    del model
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16).eval()
    meta["bf16"] = {"clips": {}, "requests": []}
    for name, (feats, mask, align) in enc_cache.items():
        with torch.no_grad():
            enc = model.model.encoder(feats.bfloat16(), attention_mask=mask)
        Te = meta["clips"][name]["enc_frames"]
        meta["bf16"]["clips"][name] = {"enc_rel": rel(enc.last_hidden_state[0, :Te].float(), ref[name + ".enc"])}
    for i, (clip, lang, mode) in enumerate(REQUESTS):
        r = meta["requests"][i]
        feats, mask, _ = enc_cache[clip]
        seq = torch.tensor([r["sequence"]])
        n_prompt = len(r["prompt"])
        with torch.no_grad():
            fwd = model(input_features=feats.bfloat16(), attention_mask=mask, decoder_input_ids=seq[:, :-1])
        steps = fwd.logits[0, n_prompt - 1:, r["step_cols"]].float()
        inputs = proc.apply_transcription_request(ref[clip + ".audio"].numpy(), language=lang, transcript_mode=mode,
                                                  sampling_rate=SR)
        with torch.no_grad():
            gen = model.generate(**inputs.to(dtype=torch.bfloat16), max_new_tokens=256, do_sample=False)
        gseq = gen[0].tolist() if not hasattr(gen, "sequences") else gen.sequences[0].tolist()
        text = proc.decode(torch.tensor([gseq]), skip_special_tokens=True)
        text = text[0] if isinstance(text, list) else text
        meta["bf16"]["requests"].append({"steps_rel": rel(steps, ref[f"req{i}.steps"]),
                                         "same_ids": gseq == r["sequence"], "text": text})
        print("bf16", i, meta["bf16"]["requests"][-1])
    print("bf16", meta["bf16"]["clips"])


def to_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x) if isinstance(x, tuple) else x


with open(os.path.join(out, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1, default=to_list)
print("saved", out)
