"""Tiny-weight reference for IndicWhisper checkpoints in models/indicwhisper_test.go.

Usage: python -I ref_indicwhisper.py <models/testdata>

AI4Bharat's IndicWhisper (Vistaar, MIT) models are transformers
WhisperForConditionalGeneration fine-tunes of whisper-medium / -large,
released as zips of HF folders that differ from openai/whisper-* in what
Light's Whisper path reads:
  - weights in pytorch_model.bin (FP16 for the medium models), no
    safetensors;
  - vocab.json + merges.txt + added_tokens.json, no tokenizer.json;
  - the whisper-large ones have a generation_config.json without
    lang_to_id / task_to_id / no_timestamps_token_id;
  - Odia has no Whisper language token: the Vistaar README decodes it with
    get_decoder_prompt_ids(language=None), i.e. <|sot|><|transcribe|>
    <|notimestamps|>.
This fixture has the same layout with random weights and a 272-token
vocabulary: the 256 GPT-2 byte symbols in GPT-2's order (so the space
symbol is 220, as begin_suppress_tokens expects), three merges,
<|endoftext|> 259 and the added tokens 260-271 (sot, en hi ta bn sa,
translate, transcribe, startoflm, startofprev, nocaptions, notimestamps).

The features are WhisperFeatureExtractor (80 bins, 30 s), the ids a greedy
loop on WhisperForConditionalGeneration (begin_suppress_tokens on the
first step, EOS stops) for: Hindi (<|sot|><|hi|><|transcribe|>
<|notimestamps|>), Odia (no language token), and language detection (the
best language token after <|sot|> alone, then the same loop). The text of
each run is WhisperTokenizer (slow, from the same files) on its
non-special ids, and a short sentence is encoded for the tokenizer check.

Writes indicwhisper-tiny/: config.json, generation_config.json,
preprocessor_config.json, pytorch_model.bin (FP16), vocab.json,
merges.txt, added_tokens.json, special_tokens_map.json,
tokenizer_config.json; ref.safetensors (audio; mel_head: the first 128 of
the 80 x 3000 feature frames, mel_pad: the constant value of the rest;
enc_head: the first 200 encoder rows; logits_hi: the Hindi prompt's
next-token logits; all from the FP16-rounded weights in F32) and ref.json.
EMB_SCALE, LN_BIAS and POS_SCALE tune the random weights (the defaults
give a varied greedy run).
"""
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

out = os.path.join(sys.argv[1], "indicwhisper-tiny")
EMB_SCALE = float(os.environ.get("EMB_SCALE", "1"))  # token embedding scale (tied head): a varied greedy run
LN_BIAS = float(os.environ.get("LN_BIAS", "0.1"))
POS_SCALE = float(os.environ.get("POS_SCALE", "6"))  # decoder positions: steps differ
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
rng = np.random.default_rng(0)

SR = 16000
n = 19360
t = np.arange(n) / SR
f0 = 180 + 220 * t
audio = (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / SR) + 0.15 * np.sin(2 * np.pi * 1250 * t)
         + 0.02 * rng.standard_normal(n)) * np.hanning(n) ** 0.25
audio = audio.astype(np.float32)


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    k = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + k)
            k += 1
    return [chr(c) for c in cs]


syms = bytes_to_unicode()
vocab = {s: i for i, s in enumerate(syms)}
merges = ["Ġ t", "h e", "Ġt he"]
for m in merges:
    vocab[m.replace(" ", "")] = len(vocab)
EOT = len(vocab)
vocab["<|endoftext|>"] = EOT
assert vocab["Ġ"] == 220 and EOT == 259
specials = ["<|startoftranscript|>", "<|en|>", "<|hi|>", "<|ta|>", "<|bn|>", "<|sa|>", "<|translate|>",
            "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>"]
added = {s: EOT + 1 + i for i, s in enumerate(specials)}
V = EOT + 1 + len(specials)
SOT, TRANSCRIBE, NOTS = added["<|startoftranscript|>"], added["<|transcribe|>"], added["<|notimestamps|>"]
LANGS = {s.strip("<|>"): i for s, i in added.items() if s in specials[1:6]}

with open(os.path.join(out, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)
with open(os.path.join(out, "merges.txt"), "w", encoding="utf-8") as f:
    f.write("#version: 0.2\n" + "\n".join(merges) + "\n")
with open(os.path.join(out, "added_tokens.json"), "w", encoding="utf-8") as f:
    json.dump(added, f, indent=1)
with open(os.path.join(out, "special_tokens_map.json"), "w") as f:
    json.dump({"additional_special_tokens": specials, "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
               "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>"}, f, indent=1)
with open(os.path.join(out, "tokenizer_config.json"), "w") as f:
    json.dump({"add_bos_token": False, "add_prefix_space": False, "bos_token": "<|endoftext|>",
               "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>", "errors": "replace",
               "model_max_length": 1024, "processor_class": "WhisperProcessor",
               "tokenizer_class": "WhisperTokenizer"}, f, indent=1)
with open(os.path.join(out, "preprocessor_config.json"), "w") as f:
    json.dump({"chunk_length": 30, "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 80,
               "hop_length": 160, "n_fft": 400, "n_samples": 480000, "nb_max_frames": 3000,
               "padding_side": "right", "padding_value": 0.0, "processor_class": "WhisperProcessor",
               "return_attention_mask": False, "sampling_rate": 16000}, f, indent=1)

cfg = WhisperConfig(vocab_size=V, num_mel_bins=80, d_model=32, encoder_layers=2, encoder_attention_heads=4,
                    decoder_layers=2, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
                    max_source_positions=1500, max_target_positions=64, decoder_start_token_id=SOT,
                    eos_token_id=EOT, pad_token_id=EOT, bos_token_id=EOT, begin_suppress_tokens=[220, EOT],
                    suppress_tokens=None, forced_decoder_ids=None, dropout=0.0, attention_dropout=0.0,
                    activation_dropout=0.0)
model = WhisperForConditionalGeneration(cfg).eval()
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for name, p in model.named_parameters():
        if "embed_positions" in name and "encoder" in name:
            continue  # sinusoids, as the checkpoint stores them
        if p.dim() >= 2:
            p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p[0].numel()))
        elif "layer_norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
        elif "layer_norm" in name:
            p.copy_(LN_BIAS * torch.randn(p.shape, generator=g))
        else:
            p.copy_(0.1 * torch.randn(p.shape, generator=g))
    model.model.decoder.embed_tokens.weight.mul_(EMB_SCALE)
    model.model.decoder.embed_positions.weight.mul_(POS_SCALE)
    for p in model.parameters():
        p.copy_(p.half().float())  # what the FP16 checkpoint holds
model.tie_weights()
cfg.save_pretrained(out)
for f in ("generation_config.json",):
    if os.path.exists(os.path.join(out, f)):
        os.remove(os.path.join(out, f))
# whisper-large-hi-noldcil style: no lang_to_id / task_to_id / no_timestamps_token_id.
with open(os.path.join(out, "generation_config.json"), "w") as f:
    json.dump({"begin_suppress_tokens": [220, EOT], "bos_token_id": EOT, "decoder_start_token_id": SOT,
               "eos_token_id": EOT, "max_length": 64, "pad_token_id": EOT}, f, indent=1)
sd = {k: v.half().contiguous() for k, v in model.state_dict().items()}
torch.save(sd, os.path.join(out, "pytorch_model.bin"))

fe = WhisperFeatureExtractor(feature_size=80)
mel = fe(audio, sampling_rate=SR, return_tensors="pt").input_features  # (1, 80, 3000)
MAX_NEW = 20


def greedy(prefix, enc_out):
    ids = list(prefix)
    new = []
    with torch.no_grad():
        for step in range(MAX_NEW):
            logits = model(encoder_outputs=(enc_out,), decoder_input_ids=torch.tensor([ids])).logits[0, -1]
            if step == 0:
                logits[[220, EOT]] = -math.inf
            k = int(logits.argmax())
            if k == EOT:
                break
            new.append(k)
            ids.append(k)
    return new


with torch.no_grad():
    enc = model.model.encoder(mel).last_hidden_state
    lang_logits = model(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([[SOT]])).logits[0, -1]
    logits_hi = model(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([[SOT, LANGS["hi"], TRANSCRIBE, NOTS]])
                      ).logits[0, -1]
detected = max(LANGS, key=lambda c: float(lang_logits[LANGS[c]]))
runs = {
    "hi": greedy([SOT, LANGS["hi"], TRANSCRIBE, NOTS], enc),
    "or": greedy([SOT, TRANSCRIBE, NOTS], enc),
    "auto": greedy([SOT, LANGS[detected], TRANSCRIBE, NOTS], enc),
}
tok = WhisperTokenizer(os.path.join(out, "vocab.json"), os.path.join(out, "merges.txt"))
for k in runs:
    print(k, runs[k])
# Random ids decode to stray bytes; the tokenizer check is a round trip of a sentence.
sentence = "the hat, then the end"
enc_ids = tok.encode(sentence, add_special_tokens=False)
assert tok.decode(enc_ids) == sentence
print("detected", detected, "encode", enc_ids)
# Past the audio the features are one constant (silence, clamped to max - 8): store the head and that value.
HEAD = 128
pad = mel[0, :, HEAD:]
assert torch.all(pad == pad[0, 0]), "features past the audio are not constant"
# The reference goes in a subfolder: the model folder must hold no other
# .safetensors file, since the loader prefers safetensors to pytorch_model.bin.
refdir = os.path.join(out, "ref")
os.makedirs(refdir, exist_ok=True)
save_file({"audio": torch.from_numpy(audio), "mel_head": mel[0, :, :HEAD].contiguous(), "mel_pad": pad[0, :1].clone(),
           "enc_head": enc[0, :200].contiguous(), "logits_hi": logits_hi.contiguous()},
          os.path.join(refdir, "ref.safetensors"))
with open(os.path.join(refdir, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(dict(ids_hi=runs["hi"], ids_or=runs["or"], ids_auto=runs["auto"], detected=detected,
                   max_new_tokens=MAX_NEW, sentence=sentence, sentence_ids=enc_ids, langs=LANGS,
                   notimestamps=NOTS, transcribe=TRANSCRIBE), f, ensure_ascii=False, indent=1)
print("wrote", out)
