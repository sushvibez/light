#!/usr/bin/env python3
"""Real Indic Parler-TTS reference for models/parler_real_test.go (run on a
Colab CPU runtime: pip install git+https://github.com/huggingface/parler-tts).

For each sentence it saves, under OUT/<name>/: ref.json (description and
prompt ids, the greedy delayed sequence, the undelayed codes), enc.npy (the
description encoder states after enc_to_dec_proj), tf_logits.npy (the
decoder's logits teacher-forced over the first TF steps of that sequence,
(steps, codebooks, vocab)), audio.npy (the greedy audio) and sampled.wav (the
package's default sampling, for listening).

    python ref_parler_real.py REPO OUT [MAX_LENGTH]

REPO is ai4bharat/indic-parler-tts or a byte-identical mirror.
"""
import json, os, sys, time

import numpy as np
import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from parler_tts.modeling_parler_tts import apply_delay_pattern_mask, build_delay_pattern_mask
from transformers import AutoTokenizer

repo, out = sys.argv[1], sys.argv[2]
max_length = int(sys.argv[3]) if len(sys.argv) > 3 else 400
TF = 96
torch.set_num_threads(os.cpu_count())
model = ParlerTTSForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained(repo)
dtok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
cfg = model.config
NCB = cfg.decoder.num_codebooks
BOS, PAD = cfg.decoder_start_token_id, cfg.pad_token_id

DESC = "A calm female speaker with a clear voice speaks at a moderate pace. The recording is very clear audio with no background noise."
SENTENCES = {
    "hindi": "नमस्ते, आज मौसम बहुत अच्छा है। चलिए बाहर घूमने चलते हैं।",
    "tamil": "வணக்கம், இன்று வானிலை மிகவும் நன்றாக இருக்கிறது.",
}

captured = {}
orig_sample = model._sample


def sample_hook(*a, **k):
    o = orig_sample(*a, **k)
    captured["seq"] = o.clone()
    return o


model._sample = sample_hook
orig_decode = model.audio_encoder.decode


def decode_hook(audio_codes=None, **k):
    captured["codes"] = audio_codes.clone()
    return orig_decode(audio_codes=audio_codes, **k)


model.audio_encoder.decode = decode_hook

for name, text in SENTENCES.items():
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    di = dtok(DESC, return_tensors="pt")
    pi = tok(text, return_tensors="pt")
    with torch.no_grad():
        enc = model.text_encoder(input_ids=di.input_ids).last_hidden_state
        if getattr(model, "enc_to_dec_proj", None) is not None:
            enc = model.enc_to_dec_proj(enc)
    np.save(os.path.join(d, "enc.npy"), enc[0].numpy().astype(np.float32))
    t0 = time.time()
    with torch.no_grad():
        audio = model.generate(input_ids=di.input_ids, attention_mask=di.attention_mask, prompt_input_ids=pi.input_ids,
                               prompt_attention_mask=pi.attention_mask, do_sample=False, max_length=max_length)
    greedy_s = time.time() - t0
    seq = captured["seq"].reshape(NCB, -1)
    codes = captured["codes"].reshape(NCB, -1)
    audio = audio.reshape(-1).numpy().astype(np.float32)
    np.save(os.path.join(d, "audio.npy"), audio)
    _, mask = build_delay_pattern_mask(torch.full((NCB, 1), BOS), BOS, PAD, max_length, NCB)
    dec_in = apply_delay_pattern_mask(seq, mask)[:, :TF]
    with torch.no_grad():
        o = model(input_ids=di.input_ids, attention_mask=di.attention_mask, prompt_input_ids=pi.input_ids,
                  prompt_attention_mask=pi.attention_mask, decoder_input_ids=dec_in.reshape(NCB, -1))
    P = pi.input_ids.shape[1]
    lg = o.logits.reshape(NCB, -1, o.logits.shape[-1])[:, P:, :].permute(1, 0, 2)  # (TF, NCB, V)
    np.save(os.path.join(d, "tf_logits.npy"), lg.numpy().astype(np.float32))
    torch.manual_seed(0)
    t0 = time.time()
    with torch.no_grad():
        sampled = model.generate(input_ids=di.input_ids, attention_mask=di.attention_mask,
                                 prompt_input_ids=pi.input_ids, prompt_attention_mask=pi.attention_mask)
    sample_s = time.time() - t0
    sampled = sampled.reshape(-1).numpy()
    sf.write(os.path.join(d, "sampled.wav"), sampled, cfg.sampling_rate)
    json.dump({"text": text, "description": DESC, "desc_ids": di.input_ids[0].tolist(), "prompt_ids": pi.input_ids[0].tolist(),
               "max_length": max_length, "seq": seq.tolist(), "codes": codes.tolist(), "greedy_s": greedy_s,
               "greedy_audio_s": len(audio) / cfg.sampling_rate, "sampled_s": sample_s,
               "sampled_audio_s": len(sampled) / cfg.sampling_rate},
              open(os.path.join(d, "ref.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(name, "greedy", seq.shape, f"{greedy_s:.1f}s for {len(audio) / cfg.sampling_rate:.2f}s audio;",
          f"sampled {sample_s:.1f}s for {len(sampled) / cfg.sampling_rate:.2f}s audio", flush=True)
