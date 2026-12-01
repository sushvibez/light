#!/usr/bin/env python3
"""Tiny random-weight Parler-TTS reference for models/parler_test.go, built
with the parler_tts package (0.2.2, Apache-2.0) on transformers 4.46 and run
through ParlerTTSForConditionalGeneration.generate on CPU, F32.

The tiny model has every part of Indic Parler-TTS: a T5 description
encoder (gated-GELU, here narrower than the decoder so enc_to_dec_proj is
used), a prompt embedding table prepended to the decoder input, a decoder
LM over 4 delayed codebooks with fused heads and sinusoidal positions, and a
DAC decoder. Ids past EOS (BOS and the unused tail of the vocabulary) are
suppressed in both runs (random weights favour them). Greedy decoding runs twice: plain (no EOS within the budget,
so it stops at max_length) and with an extra logits processor that adds
+50 to the EOS logit from step 10 on, which exercises the per-codebook EOS
bookkeeping (ParlerTTSLogitsProcessor, rows finishing one after another,
padding, the frame filter before DAC decoding). Go replays the same bias.

    python scripts/verify/ref_parler.py PARLER_SRC models/testdata/parler-tiny models/testdata/parler-tiny.json

PARLER_SRC is a checkout of github.com/huggingface/parler-tts (only its
parler_tts package is imported; descript's `dac` module, which the wrapper
imports but this model does not use, is stubbed).
"""
import json, os, sys, types

import numpy as np
import torch

src, out_dir, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
dac_stub = types.ModuleType("dac")
dac_model = types.ModuleType("dac.model")
dac_model.DAC = object
dac_stub.model = dac_model
sys.modules["dac"], sys.modules["dac.model"] = dac_stub, dac_model
sys.path.insert(0, src)

from transformers import LogitsProcessor, LogitsProcessorList
from parler_tts import ParlerTTSConfig, ParlerTTSForConditionalGeneration
from parler_tts.logits_processors import ParlerTTSLogitsProcessor

torch.manual_seed(11)
NCB, CB, EOS, BOS = 4, 32, 32, 33
cfg = ParlerTTSConfig(
    vocab_size=50,
    text_encoder=dict(model_type="t5", vocab_size=64, d_model=24, d_kv=6, d_ff=40, num_layers=2, num_heads=4,
                      relative_attention_num_buckets=8, relative_attention_max_distance=20,
                      feed_forward_proj="gated-gelu", is_gated_act=True, dense_act_fn="gelu_new", dropout_rate=0.0),
    audio_encoder=dict(model_type="dac", encoder_hidden_size=4, downsampling_ratios=[2, 4], decoder_hidden_size=32,
                       n_codebooks=NCB, codebook_size=CB, codebook_dim=4, sampling_rate=16000),
    decoder=dict(model_type="parler_tts_decoder", vocab_size=40, max_position_embeddings=128, num_hidden_layers=2,
                 ffn_dim=48, num_attention_heads=4, hidden_size=32, num_codebooks=NCB, pad_token_id=EOS,
                 bos_token_id=BOS, eos_token_id=EOS, dropout=0.0, use_fused_lm_heads=True, activation_function="gelu"),
    decoder_start_token_id=BOS, pad_token_id=EOS,
)
model = ParlerTTSForConditionalGeneration(cfg).eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        if n.endswith("alpha"):
            p.copy_(0.5 + torch.rand_like(p))
        elif "audio_encoder" in n and n.endswith("weight") and p.dim() == 3:
            fan = p.shape[0] * p.shape[2] // 2 if "conv_t" in n else p.shape[1] * p.shape[2]
            p.normal_(0, 0.7 / fan ** 0.5)  # keeps the tanh output off its rails
        elif "audio_encoder" in n and n.endswith("bias"):
            p.normal_(0, 0.05)
        elif "layer_norm" in n and n.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif "layer_norm" in n and n.endswith("bias"):
            p.normal_(0, 0.1)
        elif "embed_positions" in n:
            pass
        else:
            p.normal_(0, 0.2 if p.dim() > 1 else 0.05)

os.makedirs(out_dir, exist_ok=True)
model.save_pretrained(out_dir, safe_serialization=True)

desc = torch.tensor([[5, 17, 33, 8, 41, 2, 1]])
prompt = torch.tensor([[1, 9, 22, 47, 3]])


class Suppress(LogitsProcessor):
    """Random weights favour ids past the codebook (bos, unused): keep them
    out so every frame decodes."""

    def __call__(self, input_ids, scores):
        scores[:, EOS + 1:] = -float("inf")
        return scores


class EosBoost(LogitsProcessor):
    def __init__(self, start):
        self.start = start

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] >= self.start:
            scores[:, EOS] += 50.0
        return scores


captured = {}
orig_sample = model._sample


def sample_hook(*a, **k):
    out = orig_sample(*a, **k)
    captured["seq"] = out.clone()
    return out


model._sample = sample_hook
orig_decode = model.audio_encoder.decode


def decode_hook(audio_codes=None, **k):
    captured.setdefault("codes", []).append(audio_codes.clone())
    return orig_decode(audio_codes=audio_codes, **k)


model.audio_encoder.decode = decode_hook


def run(max_length, boost):
    captured.clear()
    procs = [Suppress(), ParlerTTSLogitsProcessor(EOS, NCB, 1, "cpu")]
    if boost:
        procs = [Suppress(), EosBoost(boost), procs[1]]
    with torch.no_grad():
        audio = model.generate(input_ids=desc, attention_mask=torch.ones_like(desc), prompt_input_ids=prompt,
                               prompt_attention_mask=torch.ones_like(prompt), do_sample=False,
                               max_length=max_length, logits_processor=LogitsProcessorList(procs))
    seq = captured["seq"].reshape(NCB, -1)
    codes = captured["codes"][-1].reshape(NCB, -1)
    return seq, codes, audio.reshape(-1)


ref = {}
with torch.no_grad():
    enc = model.text_encoder(input_ids=desc).last_hidden_state
    ref["enc"] = enc.flatten().tolist()
    ref["enc_proj"] = model.enc_to_dec_proj(enc).flatten().tolist()

seq, codes, audio = run(24, 0)
ref["greedy_seq"] = seq.flatten().tolist()
ref["greedy_codes"] = codes.flatten().tolist()
ref["greedy_audio"] = audio.tolist()
seq2, codes2, audio2 = run(40, 10)
ref["eos_seq"] = seq2.flatten().tolist()
ref["eos_codes"] = codes2.flatten().tolist()
ref["eos_audio"] = audio2.tolist()

# Teacher-forced logits of the decoder over the delayed greedy sequence (the
# delay mask applied, as generation feeds it), prompt prepended.
from parler_tts.modeling_parler_tts import build_delay_pattern_mask, apply_delay_pattern_mask
_, mask = build_delay_pattern_mask(torch.full((NCB, 1), BOS), BOS, EOS, 24, NCB)
dec_in = apply_delay_pattern_mask(seq, mask)
with torch.no_grad():
    o = model(input_ids=desc, attention_mask=torch.ones_like(desc), prompt_input_ids=prompt,
              prompt_attention_mask=torch.ones_like(prompt), decoder_input_ids=dec_in[:, :-1].reshape(NCB, -1))
lg = o.logits  # (1, NCB, T, V) or with the prompt positions
ref["tf_logits_shape"] = list(lg.shape)
ref["tf_logits"] = lg.flatten().tolist()
ref["dec_in"] = dec_in.flatten().tolist()

# DAC decode of fixed codes on its own.
g = torch.Generator().manual_seed(3)
fixed = torch.randint(0, CB, (1, NCB, 9), generator=g)
with torch.no_grad():
    dac_audio = orig_decode(audio_codes=fixed).audio_values
ref["dac_codes"] = fixed.flatten().tolist()
ref["dac_audio"] = dac_audio.flatten().tolist()
ref["desc"], ref["prompt"] = desc.flatten().tolist(), prompt.flatten().tolist()
json.dump(ref, open(out_json, "w"))
print("seq", seq.shape, "codes", codes.shape, "audio", audio.shape, "eos seq", seq2.shape, "eos codes", codes2.shape,
      "audio", audio2.shape, "tf", lg.shape, "dac", dac_audio.shape)
print(seq)
print(seq2)
