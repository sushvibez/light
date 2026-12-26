"""Real-weight reference for long audio in Cohere Transcribe 2
(models/cohere_asr_real_test.go, TestCohereASRLongRealMatchesReference).

Usage: python -I -X utf8 ref_cohere_asr_long_real.py <model dir> <out dir> [seconds]

<model dir> is a snapshot of CohereLabs/cohere-transcribe-2.0 or -nano. The
clip is consecutive LibriSpeech dev-clean utterances (CC BY 4.0, from
hf-internal-testing/librispeech_asr_dummy, config clean, split validation)
joined end to end, sorted by id, up to about [seconds] (default 150) s; their
transcripts joined with spaces are the reference text.

Runs the release's own classes (transformers >= 5.27,
CohereAsrV2ForConditionalGeneration in F32 on the CPU): the feature
extractor splits the clip into chunks of at most 35 s at its quietest
points; the chunks are one batch. Saves the clip, each chunk's length, its
features, encoder output, word timestamp logits (a subset of columns) and
word boundary logits; the greedy run (generate with
return_alignment_logits=True: each chunk's ids and text, decode's joined
text) and align_word_timestamps of its texts with audio_chunk_index (word
times shifted by each chunk's start), and of given texts aligned across the
chunks as one sequence (one text per audio): the LibriSpeech transcript and
the transcript followed by words not in the audio, and the transcript five
times over (more labels than frames: its end is unaligned). Each with and without
the boundary logits. A chunk padded in the batch also gets its encoder output
run alone (enc_alone): padding moves the last encoder layers' output by
about 5e-4 relative. The encoder is also run in F64 (enc64), the yardstick for
the few ill-conditioned frames where F32 itself is about 1e-4 off.
"""
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import save_file

import transformers.models.cohere_asr_v2.processing_cohere_asr_v2 as P
from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor

model_dir, out = sys.argv[1], sys.argv[2]
target = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
rng = np.random.default_rng(0)

from torchaudio.functional import forced_align, merge_tokens  # noqa: E402

P.forced_align, P.merge_tokens = forced_align, merge_tokens

DS = "hf-internal-testing/librispeech_asr_dummy"
files = sorted(f for f in HfApi().list_repo_files(DS, repo_type="dataset")
               if f.endswith(".parquet") and "clean" in f and "validation" in f)
df = pd.concat([pd.read_parquet(hf_hub_download(DS, f, repo_type="dataset")) for f in files])
df = df.sort_values("id")
pieces, texts, ids, total = [], [], [], 0.0
for _, row in df.iterrows():
    a, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    assert sr == 16000, sr
    pieces.append(a)
    texts.append(row["text"])
    ids.append(row["id"])
    total += len(a) / sr
    if total >= target:
        break
audio = np.concatenate(pieces).astype(np.float32)
reference = " ".join(texts)
print(f"clip: {len(ids)} utterances {ids[0]} .. {ids[-1]}, {len(audio) / 16000:.2f} s")

proc = CohereAsrV2Processor.from_pretrained(model_dir)
t0 = time.time()
model = CohereAsrV2ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
print(f"loaded in {time.time() - t0:.1f}s")
SR = proc.feature_extractor.sampling_rate
Va = model.config.alignment_head_config.vocab_size

chunk_audio = proc.feature_extractor._split_audio_chunks_energy(torch.from_numpy(audio))
chunk_lengths = [len(c) for c in chunk_audio]
inputs = proc.apply_transcription_request(audio, language="en", sampling_rate=SR)
chunk_index = inputs.pop("audio_chunk_index")
assert len(chunk_index) == len(chunk_lengths) > 1, (chunk_index, chunk_lengths)
feats, mask = inputs["input_features"].float(), inputs["attention_mask"]
n_prompt = inputs["decoder_input_ids"].shape[1]
t0 = time.time()
with torch.no_grad():
    gen = model.generate(**inputs.to(dtype=torch.float32), do_sample=False, return_alignment_logits=True)
gen_s = time.time() - t0
with torch.no_grad():
    enc = model.model.encoder(feats, attention_mask=mask, output_hidden_states=True)
    align = model.get_alignment_logits(enc, feats, mask)
assert torch.equal(gen.alignment_logits.word_timestamp_logits, align.word_timestamp_logits)
seq = gen.sequences
eos = model.generation_config.eos_token_id
eos = eos[0] if isinstance(eos, list) else eos
row_texts = proc.decode(seq, skip_special_tokens=True)
joined = proc.decode(seq, skip_special_tokens=True, audio_chunk_index=chunk_index)
joined = joined[0] if isinstance(joined, list) else joined
print(f"generate {gen_s:.1f}s:", repr(joined))
ctc_only = P.CohereAsrV2AlignmentLogits(word_timestamp_logits=align.word_timestamp_logits)

ref = {"audio": torch.from_numpy(audio)}
meta = {"model": os.path.basename(os.path.normpath(model_dir)), "source": f"{DS} clean/validation",
        "utterances": ids, "seconds": len(audio) / SR, "reference": reference,
        "chunk_samples": chunk_lengths, "prompt": inputs["decoder_input_ids"][0].tolist(),
        "generate_seconds": gen_s, "rows": [], "text": joined}
labels = set()
for r in range(len(chunk_lengths)):
    frames = int(mask[r].sum())
    Te = -(-frames // 8)
    s = seq[r, n_prompt:].tolist()
    if eos in s:
        s = s[: s.index(eos) + 1]
    meta["rows"].append({"frames": frames, "enc_frames": Te, "sequence": s, "text": row_texts[r]})
    ref[f"c{r}.features"] = feats[r, :frames].T.contiguous()
    ref[f"c{r}.enc"] = enc.last_hidden_state[r, :Te]
    if frames < mask.shape[1]:
        # a chunk shorter than the batch's longest is padded, which moves the last layers' output (the heads' layers
        # and the decoding don't change): its encoder alone, as Light runs each chunk
        with torch.no_grad():
            alone = model.model.encoder(feats[r : r + 1, :frames], attention_mask=mask[r : r + 1, :frames])
        ref[f"c{r}.enc_alone"] = alone.last_hidden_state[0, :Te]
        meta["rows_padded"] = meta.get("rows_padded", []) + [r]
    ref[f"c{r}.boundary"] = align.word_boundary_logits[r, :frames]
    for _, ls in proc._map_to_ctc_labels(row_texts[r], False):
        labels |= set(ls)
    print(r, chunk_lengths[r], frames, repr(row_texts[r][:80]))

extra = reference + " AND THEN THE STORY WENT ON FOR A LONG TIME WITH NOTHING MORE TO SAY"
overflow = " ".join([reference] * 5)  # more labels than the audio has frames: the end is unaligned
for text in (reference, extra):
    for _, ls in proc._map_to_ctc_labels(text, False):
        labels |= set(ls)
meta["aligns"] = []
for name, texts_, idx in (("transcript", row_texts, chunk_index), ("reference", [reference], chunk_index),
                          ("past_end", [extra], chunk_index), ("overflow", [overflow], chunk_index)):
    a = proc.align_word_timestamps(texts_, gen.alignment_logits, mask, language="en", audio_chunk_index=idx)[0]
    c = proc.align_word_timestamps(texts_, ctc_only, mask, language="en", audio_chunk_index=idx)[0]
    meta["aligns"].append({"name": name, "text": texts_[0] if len(texts_) == 1 else None, "aligned": a,
                           "aligned_ctc": c})
    print(name, len(a["chunks"]), "timed,", len(a["unaligned_words"]), "unaligned;", a["alignment_error"])
    print("  ", [(w["text"], w["timestamp"]) for w in a["chunks"][:4]], "...",
          [(w["text"], w["timestamp"]) for w in a["chunks"][-3:]])

cols = sorted(set(range(32)) | labels | {Va - 1} | set(rng.integers(0, Va, 64).tolist()))
meta["ctc_cols"] = cols
for r, row in enumerate(meta["rows"]):
    ref[f"c{r}.ctc"] = align.word_timestamp_logits[r, : row["enc_frames"], cols].contiguous()

# F64 yardstick of the encoder: a few frames of a chunk can be ill-conditioned (the residual stream nearly cancels
# before the final norm), where F32 itself is 1e-4 off
del model
model64 = CohereAsrV2ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float64).eval()
for r, row in enumerate(meta["rows"]):
    frames, Te = row["frames"], row["enc_frames"]
    with torch.no_grad():
        o64 = model64.model.encoder(feats[r : r + 1, :frames].double(),
                                    attention_mask=mask[r : r + 1, :frames]).last_hidden_state[0, :Te]
    o32 = ref.get(f"c{r}.enc_alone", ref[f"c{r}.enc"]).double()
    row["enc_f32_vs_f64"] = float((o32 - o64).norm() / o64.norm())
    ref[f"c{r}.enc64"] = o64
    print(r, "release encoder F32 vs F64: rel", row["enc_f32_vs_f64"])
del model64

save_file({k: v.float().contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
sf.write(os.path.join(out, "clip.wav"), audio, SR, subtype="FLOAT")


def to_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x) if isinstance(x, tuple) else x


with open(os.path.join(out, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1, default=to_list)
print("saved", out)
