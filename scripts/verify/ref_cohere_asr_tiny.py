"""Tiny-weight reference for Cohere Transcribe 2 (CohereAsrV2) in models/cohere_asr_test.go.

Usage: python -I -X utf8 ref_cohere_asr_tiny.py <release dir> <models/testdata>

<release dir> holds CohereLabs/cohere-transcribe-2.0's small files: config.json,
processor_config.json, chat_template.jinja, tokenizer.json, tokenizer_config.json,
special_tokens_map.json and alignment_tokenizer/ (no weights).

Builds a scaled-down CohereAsrV2ForConditionalGeneration with random weights
(rounded to BF16, run in F32), saves it under the release's checkpoint names
(encoder.pre_encode.conv.N, linear_q, transf_decoder._decoder.*, aux_ctc.*), and
runs transformers' own classes on it:

  features   CohereAsrFeatureExtractor as the release configures it (dither 1e-5
             seeded by the length, pre-emphasis, log-mel, per-feature norm), on
             1.6 s of synthetic audio, and once more with 0.6 s chunks to check
             the energy-based split of long audio;
  prompt     apply_transcription_request for (en, verbatim) and (None, clean);
  encoder    final output and the alignment heads' logits;
  generate   greedy decoding of 10 tokens with return_alignment_logits=True,
             then a teacher-forced forward for every step's logits;
  align      align_word_timestamps on given texts (en, de, zh), with and
             without the word boundary logits.

torchaudio has no build for this torch, so forced_align and merge_tokens are
transcribed below from torchaudio's CPU kernel (forced_align/cpu/compute.cpp)
and functional.merge_tokens, and injected into the processing module.

The tokenizers are trimmed to stay small: the main one keeps its whole vocab
(random weights emit any id) but only the merges the test texts use; the
alignment one keeps the pieces and merges of the test words. Both are checked
against the release's on every test string.
"""
import json
import os
import shutil
import sys
import unicodedata

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

import transformers.models.cohere_asr_v2.processing_cohere_asr_v2 as P
from transformers import CohereAsrV2Config, CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor
from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor

rel, td = sys.argv[1], sys.argv[2]
out = os.path.join(td, "cohere-asr-tiny")
os.makedirs(os.path.join(out, "alignment_tokenizer"), exist_ok=True)


# ---- torchaudio's forced_align (CPU) and merge_tokens -------------------------
def forced_align(log_probs, targets, blank=0):
    lp = log_probs[0].numpy().astype(np.float32)
    tg = targets[0].tolist()
    T, L = lp.shape[0], len(tg)
    S = 2 * L + 1
    ninf = np.float32(-np.inf)
    alphas = np.full((2, S), ninf, dtype=np.float32)
    back = np.full((T, S), -1, dtype=np.int8)
    R = sum(1 for i in range(1, L) if tg[i] == tg[i - 1])
    assert T >= L + R
    start = 0 if T - (L + R) > 0 else 1
    end = 1 if S == 1 else 2
    for i in range(start, end):
        lab = blank if i % 2 == 0 else tg[i // 2]
        alphas[0, i] = lp[0, lab]
    for t in range(1, T):
        if T - t <= L + R:
            if start % 2 == 1 and tg[start // 2] != tg[start // 2 + 1]:
                start += 1
            start += 1
        if t <= L + R:
            if end % 2 == 0 and end < 2 * L and tg[end // 2 - 1] != tg[end // 2]:
                end += 1
            end += 1
        startloop = start
        cur, prev = t % 2, (t - 1) % 2
        alphas[cur, :] = ninf
        if start == 0:
            alphas[cur, 0] = alphas[prev, 0] + lp[t, blank]
            back[t, 0] = 0
            startloop += 1
        for i in range(startloop, end):
            x0 = alphas[prev, i]
            x1 = alphas[prev, i - 1]
            x2 = ninf
            lab = blank if i % 2 == 0 else tg[i // 2]
            if i % 2 != 0 and i != 1 and tg[i // 2] != tg[i // 2 - 1]:
                x2 = alphas[prev, i - 2]
            if x2 > x1 and x2 > x0:
                res, back[t, i] = x2, 2
            elif x1 > x0 and x1 > x2:
                res, back[t, i] = x1, 1
            else:
                res, back[t, i] = x0, 0
            alphas[cur, i] = np.float32(res + lp[t, lab])
    idx1 = (T - 1) % 2
    ltr = S - 1 if alphas[idx1, S - 1] > alphas[idx1, S - 2] else S - 2
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = blank if ltr % 2 == 0 else tg[ltr // 2]
        ltr -= int(back[t, ltr])
    paths = torch.tensor([path])
    scores = log_probs[0, torch.arange(T), paths[0]][None]
    return paths, scores


class TokenSpan:
    def __init__(self, token, start, end, score):
        self.token, self.start, self.end, self.score = token, start, end, score


def merge_tokens(tokens, scores, blank=0):
    diff = torch.diff(tokens, prepend=torch.tensor([-1]), append=torch.tensor([-1]))
    changes = torch.nonzero(diff != 0).squeeze().tolist()
    toks = tokens.tolist()
    return [TokenSpan(toks[s], s, e, scores[s:e].mean().item()) for s, e in zip(changes[:-1], changes[1:]) if toks[s] != blank]


P.forced_align = forced_align
P.merge_tokens = merge_tokens
P.CohereAsrV2Processor.align_word_timestamps = P.CohereAsrV2Processor.align_word_timestamps.__wrapped__

# ---- trimmed tokenizers --------------------------------------------------------
TEXTS = {"en": "Hello world, it's 3.5 ok.", "de": "Die Straße ist schön", "zh": "你好世界"}
full_main = Tokenizer.from_file(os.path.join(rel, "tokenizer.json"))
full_align = Tokenizer.from_file(os.path.join(rel, "alignment_tokenizer", "tokenizer.json"))


def closure(tok_json, needed):
    merges = tok_json["model"]["merges"]
    by_result = {}
    for m in merges:
        a, b = m if isinstance(m, list) else m.split(" ", 1)
        by_result.setdefault(a + b, []).append((a, b))
    keep, stack = set(), list(needed)
    while stack:
        t = stack.pop()
        if t in keep:
            continue
        keep.add(t)
        for a, b in by_result.get(t, []):
            stack += [a, b]
    kept = [m for m in merges if "".join(m if isinstance(m, list) else m.split(" ", 1)) in keep]
    return keep, kept


align_words = []
for lang, text in TEXTS.items():
    norm = full_main.normalizer.normalize_str(text)
    if lang == "zh":
        words = full_main.encode(text, add_special_tokens=False).tokens
    else:
        words = [w for w in norm.split("\u2581") if w]
    align_words += [unicodedata.normalize("NFKC", w.replace("\u2581", " ").strip()).casefold() for w in words]

main_json = json.load(open(os.path.join(rel, "tokenizer.json"), encoding="utf-8"))
needed = set()
for text in TEXTS.values():
    needed |= set(full_main.encode(text, add_special_tokens=False).tokens)
_, main_json["model"]["merges"] = closure(main_json, needed)
with open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8") as f:
    json.dump(main_json, f, ensure_ascii=False, separators=(",", ":"))

align_json = json.load(open(os.path.join(rel, "alignment_tokenizer", "tokenizer.json"), encoding="utf-8"))
needed = {"\u2581", "<unk>"}
for w in align_words:
    needed |= set(full_align.encode(w, add_special_tokens=False).tokens)
keep, align_json["model"]["merges"] = closure(align_json, needed)
vocab = align_json["model"]["vocab"]
align_json["model"]["vocab"] = {k: v for k, v in vocab.items() if k in keep or k.startswith("<0x")}
with open(os.path.join(out, "alignment_tokenizer", "tokenizer.json"), "w", encoding="utf-8") as f:
    json.dump(align_json, f, ensure_ascii=False, separators=(",", ":"))
for name in ["tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "processor_config.json",
             "alignment_tokenizer/tokenizer_config.json"]:
    shutil.copy(os.path.join(rel, name), os.path.join(out, name))

tm = Tokenizer.from_file(os.path.join(out, "tokenizer.json"))
ta = Tokenizer.from_file(os.path.join(out, "alignment_tokenizer", "tokenizer.json"))
for text in TEXTS.values():
    assert tm.encode(text).ids == full_main.encode(text).ids, text
for w in align_words:
    assert ta.encode(w).ids == full_align.encode(w).ids, w

# ---- tiny model ------------------------------------------------------------------
torch.manual_seed(0)
rng = np.random.default_rng(0)
rope = {"rope_type": "default", "rope_theta": 10000.0}
cfg = CohereAsrV2Config(
    encoder_config=dict(hidden_size=8, num_hidden_layers=3, num_attention_heads=2, intermediate_size=16,
                        subsampling_conv_channels=4, num_mel_bins=128, conv_kernel_size=9, rope_parameters=rope,
                        rms_norm_eps=2.44140625e-10),
    decoder_config=dict(vocab_size=16384, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=8, rope_parameters=rope,
                        rms_norm_eps=2.44140625e-10),
    alignment_head_config=dict(word_timestamp_layer=1, vocab_size=14965, word_boundary_layer=2, hidden_size=8,
                               kernel_size=5, word_boundary_dilations=[1, 2, 4, 8]),
)
model = CohereAsrV2ForConditionalGeneration(cfg).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name == "proj_out.weight":
            continue
        if name.endswith("norm.weight") or name.endswith("q_norm.weight") or name.endswith("k_norm.weight"):
            v = 1 + 0.2 * torch.randn_like(p)
        else:
            v = torch.randn_like(p) * (0.5 / max(1, p.shape[-1]) ** 0.5 if p.dim() > 1 else 0.1)
        p.copy_(v.to(torch.bfloat16).float())
    for name, b in model.named_buffers():
        if "running_mean" in name:
            b.copy_((0.1 * torch.randn_like(b)).to(torch.bfloat16).float())
        elif "running_var" in name:
            b.copy_((0.5 + torch.rand_like(b)).to(torch.bfloat16).float())
model.tie_weights()

RENAMES = [
    ("model.encoder.subsampler.layers.", "encoder.pre_encode.conv."),
    ("model.encoder.subsampler.linear.", "encoder.pre_encode.out."),
    ("model.encoder.out_norm.", "encoder.final_norm."),
    (".self_attn.q_proj.", ".self_attn.linear_q."),
    (".self_attn.k_proj.", ".self_attn.linear_k."),
    (".self_attn.v_proj.", ".self_attn.linear_v."),
    (".self_attn.o_proj.", ".self_attn.linear_out."),
    (".conv.norm.", ".conv.batch_norm."),
]
DEC_RENAMES = [
    ("model.decoder.embed_tokens.", "transf_decoder._decoder.embedding.token_embedding."),
    ("model.multi_modal_projector.linear.", "transf_decoder._decoder.encoder_bridge."),
    ("model.decoder.norm.", "transf_decoder._decoder.final_norm."),
    ("model.decoder.layers.", "transf_decoder._decoder.layers."),
    (".input_layernorm.", ".self_norm."),
    (".self_attn.", ".self_attention."),
    (".post_attention_layernorm.", ".cross_norm."),
    (".encoder_attn.", ".cross_attention."),
    (".final_layernorm.", ".ffn_norm."),
    (".mlp.", ".ffn."),
]
AUX = [
    ("alignment_head.word_timestamp_head.1.", "aux_ctc.heads.1.net.1."),
    ("alignment_head.projector.encoder_projection.", "aux_ctc.boundary_head.enc_proj."),
    ("alignment_head.projector.subframe_embeddings", "aux_ctc.boundary_head.sub"),
    ("alignment_head.projector.mel_projection.", "aux_ctc.boundary_head.mel_proj."),
    ("alignment_head.word_boundary_head.classifier.", "aux_ctc.boundary_head.out."),
    ("alignment_head.word_boundary_head.blocks.", "aux_ctc.boundary_head.blocks."),
    (".pointwise_conv.", ".pw."),
]
state = {}
for name, v in model.state_dict().items():
    if name == "proj_out.weight" or name.endswith("num_batches_tracked"):
        continue
    new = name
    if new.startswith("model.encoder."):
        for a, b in RENAMES:
            new = new.replace(a, b)
        new = new.replace("model.encoder.", "encoder.")
    elif new.startswith("model."):
        for a, b in DEC_RENAMES:
            new = new.replace(a, b)
    else:
        for a, b in AUX:
            new = new.replace(a, b)
    state[new] = v.detach().to(torch.bfloat16).contiguous()
save_file(state, os.path.join(out, "model.safetensors"), metadata={"format": "pt", "residual_stream_scale": "64"})
cfg_json = cfg.to_dict()
cfg_json["architectures"] = ["CohereAsrV2ForConditionalGeneration"]
cfg_json["dtype"] = "bfloat16"
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(cfg_json, f, indent=1)
with open(os.path.join(out, "generation_config.json"), "w") as f:
    json.dump({"bos_token_id": 4, "decoder_start_token_id": 13764, "eos_token_id": 3, "pad_token_id": 2,
               "max_length": 512}, f)

# the saved checkpoint, loaded through transformers' own renames, is the model
loaded = CohereAsrV2ForConditionalGeneration.from_pretrained(out, dtype=torch.float32).eval()
for (n1, a), (n2, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
    assert n1 == n2 and torch.equal(a, b), n1
model = loaded

# ---- audio, features, prompts -----------------------------------------------------
SR = 16000
n = 25600  # 1.6 s
t = np.arange(n) / SR
f0 = 160 + 300 * t
audio = (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / SR) + 0.1 * np.sin(2 * np.pi * 900 * t)
         + 0.02 * rng.standard_normal(n)) * np.hanning(n) ** 0.25
audio[9000:11000] *= 0.05  # a quiet stretch for the chunk split
audio = audio.astype(np.float32)

proc = CohereAsrV2Processor.from_pretrained(out)
inputs = proc.apply_transcription_request(audio, language="en", transcript_mode="verbatim", sampling_rate=SR)
clean = proc.apply_transcription_request(audio, language=None, transcript_mode="clean", sampling_rate=SR)
feats = inputs["input_features"].float()
mask = inputs["attention_mask"]

fe_chunk = CohereAsrFeatureExtractor(max_audio_clip_s=0.6, overlap_chunk_second=0.2)
chunked = fe_chunk(audio, sampling_rate=SR, return_tensors="pt")

# ---- model --------------------------------------------------------------------------
ac = cfg.alignment_head_config
with torch.no_grad():
    enc = model.model.encoder(feats, attention_mask=mask, output_hidden_states=True)
    align = model.get_alignment_logits(enc, feats, mask)
    gen = model.generate(**inputs, max_new_tokens=10, do_sample=False, return_alignment_logits=True)
    seq = gen.sequences
    fwd = model(input_features=feats, attention_mask=mask, decoder_input_ids=seq[:, :-1])
    assert torch.equal(fwd.logits.argmax(-1)[0, inputs["decoder_input_ids"].shape[1] - 1:], seq[0, inputs["decoder_input_ids"].shape[1]:])
    assert torch.equal(gen.alignment_logits.word_timestamp_logits, align.word_timestamp_logits)

ctc = align.word_timestamp_logits[0]  # (frames, 14965)
aligned = {}
for lang, text in TEXTS.items():
    aligned[lang] = proc.align_word_timestamps(text, align, mask, language=lang)
    aligned[lang + "_ctc"] = proc.align_word_timestamps(
        text, P.CohereAsrV2AlignmentLogits(word_timestamp_logits=align.word_timestamp_logits), mask, language=lang)
aligned["auto"] = proc.align_word_timestamps(TEXTS["zh"], align, mask, language=None)
generated = proc.decode(seq, skip_special_tokens=True)
generated = generated[0] if isinstance(generated, list) else generated
aligned["generated"] = proc.align_word_timestamps(generated, align, mask, language="en")
words = {lang: proc._map_to_ctc_labels(text, lang == "zh") for lang, text in TEXTS.items()}

# normalizers of both tokenizers (the full release ones) on harder strings
NORM_CASES = ["\uff21\uff22\uff43 \ufb01ne cafe\u0301 \u00bd x\u3000y", "tab\there  two\nlines\r\n", "\u039f\u0394\u039f\u03a3 \u03b4\u03c1\u03cc\u03bc\u03bf\u03c2 \u0390",
              "\u0663\u066b\u0665 \u0661\u066b x\u066b1 3.5. .5 a.b", "\u304c\u304b\u3099 \uff76\uff9e \ud55c\uad6d\uc5b4 \u1100\u1161\u11a8",
              "\U0001f44d\U0001f3fd \U0001f468\u200d\U0001f469 \U0001f1eb\U0001f1f7 \u00a9\u2122 \u2460", "Stra\u00dfe \u1e9e \u0130stanbul \u017f",
              "\u200bzero\u200dwidth\u00adsoft \x07bell", "Vi\u1ec7t Nam \u0111\u1eb9p", "\u0645\u0631\u062d\u0628\u0627\u060c \u0643\u064a\u0641\u061f"]
norm_cases = [{"text": c, "main": full_main.normalizer.normalize_str(c),
               "align": full_align.normalizer.normalize_str(c),
               "casefold": c.casefold()} for c in NORM_CASES]

n_prompt = inputs["decoder_input_ids"].shape[1]
# logits are compared on a subset of columns to keep the fixture small
labels = sorted({l for v in words.values() for _, ls in v for l in ls})
ctc_cols = sorted(set(range(48)) | set(labels) | {14964} | set(rng.integers(0, 14965, 48).tolist()))
step_cols = sorted(set(range(48)) | set(seq[0].tolist()) | set(rng.integers(0, 16384, 48).tolist()))
ref = {
    "audio": torch.from_numpy(audio),
    "features": feats[0].T.contiguous(),  # (128, frames)
    "enc": enc.last_hidden_state[0],
    "hidden_ts": enc.hidden_states[ac.word_timestamp_layer + 1][0],
    "hidden_wb": enc.hidden_states[ac.word_boundary_layer + 1][0],
    "ctc_logits": ctc[:, ctc_cols].contiguous(),
    "boundary_logits": align.word_boundary_logits[0],
    "step_logits": fwd.logits[0, n_prompt - 1:, step_cols].contiguous(),
}
for i, c in enumerate(chunked["input_features"]):
    ref[f"chunk{i}"] = c.T.contiguous()
save_file({k: v.float().contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))


def to_list(x):
    return x.tolist() if hasattr(x, "tolist") else x


meta = {
    "frames": int(mask.sum()),
    "feature_frames_total": feats.shape[1],
    "prompt_en_verbatim": inputs["decoder_input_ids"][0].tolist(),
    "prompt_auto_clean": clean["decoder_input_ids"][0].tolist(),
    "sequence": seq[0].tolist(),
    "text": proc.decode(seq, skip_special_tokens=True)[0] if isinstance(proc.decode(seq, skip_special_tokens=True), list) else proc.decode(seq, skip_special_tokens=True),
    "ctc_cols": ctc_cols,
    "step_cols": step_cols,
    "chunk_index": [list(x) for x in chunked["audio_chunk_index"]],
    "chunk_frames": chunked["attention_mask"].sum(-1).tolist(),
    "texts": TEXTS,
    "words": {k: [[w, l] for w, l in v] for k, v in words.items()},
    "aligned": aligned,
    "norm_cases": norm_cases,
}
with open(os.path.join(out, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1, default=to_list)
print(json.dumps({k: meta[k] for k in ["frames", "prompt_en_verbatim", "prompt_auto_clean", "sequence", "text", "chunk_index", "chunk_frames"]}, ensure_ascii=False))
print(json.dumps(meta["aligned"]["en"], ensure_ascii=False))
print(json.dumps(meta["words"], ensure_ascii=False))
