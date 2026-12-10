"""Tiny-weight references for Parakeet (TDT, RNN-T, CTC) and IndicConformer.

Usage: python -I ref_parakeet.py <models/testdata> [indic preprocessor.ts]

Parakeet: transformers' own ParakeetForTDT / ParakeetForRNNT / ParakeetForCTC
(transformers 5.21) with random weights, scaled down. The features are
transformers' ParakeetFeatureExtractor code (copied below: the class wants
librosa for its filterbank; transformers.audio_utils.mel_filter_bank gives
the same slaney filters), the encoder runs with the extractor's attention
mask (the last STFT frame is padding), and the ids come from
model.generate. TDT ids are also checked against NeMo's greedy TDT loop
(GreedyTDTInfer: durations, at most max_symbols tokens per frame).

IndicConformer (ai4bharat/indic-conformer-600m-multilingual): the official
model_onnx.py pipeline transcribed onto torch modules. The encoder is
transformers' ParakeetEncoder (the same FastConformer as the ONNX export,
with xscaling), the CTC head a linear over every language's tokens plus a
shared blank, the RNN-T an LSTM prediction network over the same rows with
one joint output layer per language. Decoding is model_onnx.py's
_ctc_decode (language columns, argmax, unique_consecutive, drop blank) and
_rnnt_decode (SOS from config, local ids fed back, at most
RNNT_MAX_SYMBOLS per frame). The features are preprocessor.ts transcribed
to torch; given the real preprocessor.ts (80 bins), its output on the same
audio is stored too and checked against the transcription.

Writes:
  parakeet-tiny/{tdt,rnnt,ctc}/config.json, model.safetensors
  parakeet-tiny/ref.safetensors: audio, mel16 (16-bin features, valid
      frames), mel128 (the 128-bin front end of parakeet-tdt-0.6b-v3),
      enc_{tdt,rnnt,ctc} (encoder output, valid rows)
  parakeet-tiny/ref.json: ids_{tdt,rnnt,ctc}
  indicconformer-tiny/config.json, model.safetensors, vocab.json
  indicconformer-tiny/ref.safetensors: audio, mel (16 bins), mel80 (80-bin
      front end, from preprocessor.ts when given), enc
  indicconformer-tiny/ref.json: ctc / rnnt ids and texts per language
Everything F32 on the CPU.
"""
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import (ParakeetCTCConfig, ParakeetEncoderConfig, ParakeetForCTC, ParakeetForRNNT,
                          ParakeetForTDT, ParakeetRNNTConfig, ParakeetTDTConfig)
from transformers.audio_utils import mel_filter_bank
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder

out_root = sys.argv[1]
pre_ts = sys.argv[2] if len(sys.argv) > 2 else None
torch.manual_seed(0)
rng = np.random.default_rng(0)

# 1.21 s of a gliding two-tone signal with noise at 16 kHz.
SR = 16000
n = 19360
t = np.arange(n) / SR
f0 = 180 + 220 * t
audio = (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / SR) + 0.15 * np.sin(2 * np.pi * 1250 * t)
         + 0.02 * rng.standard_normal(n)) * np.hanning(n) ** 0.25
audio = audio.astype(np.float32)


def filters(n_mels):
    fb = mel_filter_bank(num_frequency_bins=257, num_mel_filters=n_mels, min_frequency=0.0, max_frequency=SR / 2,
                         sampling_rate=SR, norm="slaney", mel_scale="slaney")
    return torch.from_numpy(fb.T.astype(np.float32))  # (n_mels, 257)


def parakeet_features(wave, n_mels):
    """ParakeetFeatureExtractor.__call__ for one clip (no padding)."""
    x = torch.from_numpy(wave)[None]
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], dim=1)
    window = torch.hann_window(400, periodic=False)
    stft = torch.stft(x, 512, hop_length=160, win_length=400, window=window, return_complex=True, pad_mode="constant")
    mag = torch.view_as_real(stft)
    mag = torch.sqrt(mag.pow(2).sum(-1)).pow(2)
    mel = torch.log(filters(n_mels) @ mag + 2 ** -24).permute(0, 2, 1)  # (1, frames, n_mels)
    length = torch.tensor([len(wave) // 160])
    mask = torch.arange(mel.shape[1])[None, :] < length[:, None]
    m = mask.unsqueeze(-1)
    xm = mel * m
    mean = (xm.sum(dim=1) / length.unsqueeze(-1)).unsqueeze(1)
    var = ((xm - mean) ** 2 * m).sum(dim=1) / (length - 1).unsqueeze(-1)
    std = torch.sqrt(var).unsqueeze(1)
    mel = (mel - mean) / (std + 1e-5) * m
    return mel, mask.long(), int(length[0])


def indic_features(wave, fb):
    """preprocessor.ts (AudioToMelSpectrogramPreprocessor) for one clip."""
    x = torch.from_numpy(wave)[None]
    lengths = torch.tensor([x.shape[1] // 160 + 1])
    padded = torch.nn.functional.pad(x, [1, 0])
    x = x - padded[:, :-1] * 0.97
    x = torch.nn.functional.pad(x.view(1, 1, -1), [256, 256], "reflect").view(1, -1)
    window = torch.hann_window(400, periodic=False)
    spec = torch.stft(x, 512, 160, 400, window, center=False, normalized=False, onesided=True,
                      return_complex=True)
    power = torch.abs(spec) ** 2
    feats = torch.log(torch.matmul(power.transpose(-1, -2), fb).transpose(-1, -2) + 5.960464477539063e-08)
    T = feats.shape[-1]
    mask = ~(torch.arange(T)[None] < lengths[:, None]).unsqueeze(1)
    feats = feats.masked_fill(mask, 0.0)
    mean = feats.sum(2, keepdim=True) / lengths.view(-1, 1, 1)
    d = feats - mean
    var = torch.clamp((d.masked_fill(mask, 0.0) ** 2).sum(2, keepdim=True) / (lengths.view(-1, 1, 1) - 1),
                      5.960464477539063e-08)
    out = (d / (torch.sqrt(var) + 1e-5)).masked_fill(mask, 0.0)
    return out, int(lengths[0])  # (1, n_mels, frames)


def randomize(model, blank_rows=()):
    """Overwrite every parameter and BatchNorm buffer with O(1)-scale values."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                fan_in = p[0].numel()
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(fan_in))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(0.1 * torch.randn(b.shape, generator=g))
            elif name.endswith("running_var"):
                b.copy_(0.5 + torch.rand(b.shape, generator=g))
        for p, row, v in blank_rows:
            p[row] += v


def encoder_config(n_mels, scale_input):
    return dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                conv_kernel_size=9, subsampling_factor=8, subsampling_conv_channels=8, num_mel_bins=n_mels,
                subsampling_conv_kernel_size=3, subsampling_conv_stride=2, scale_input=scale_input,
                attention_bias=True, convolution_bias=True, dropout=0.0, attention_dropout=0.0,
                activation_dropout=0.0, layerdrop=0.0)


def valid_len(frames):
    for _ in range(3):
        frames = (frames + 2 - 3) // 2 + 1
    return frames


def save(model, d):
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(d, safe_serialization=True)
    for f in os.listdir(d):
        if f not in ("config.json", "model.safetensors"):
            os.remove(os.path.join(d, f))


def nemo_tdt(model, enc_proj, blank, vocab, durations, max_symbols):
    """NeMo GreedyTDTInfer over projected encoder rows (T, J)."""
    dec, joint = model.decoder, model.joint
    with torch.no_grad():
        def pred(tok, state):
            e = dec.embedding(torch.tensor([[tok]]))
            o, st = dec.lstm(e, state)
            return dec.decoder_projector(o)[0, 0], st
        g, state = pred(blank, None)
        ids, T, f = [], enc_proj.shape[0], 0
        while f < T:
            symbols = 0
            while True:
                logits = joint.head(torch.relu(enc_proj[f] + g))
                k = int(logits[:vocab].argmax())
                d = durations[int(logits[vocab:].argmax())]
                if k == blank:
                    f += max(d, 1)
                    break
                ids.append(k)
                g, state = pred(k, state)
                symbols += 1
                if d > 0:
                    f += d
                    break
                if symbols >= max_symbols:
                    f += 1
                    break
    return ids


# ---------------------------------------------------------------- Parakeet
pk = os.path.join(out_root, "parakeet-tiny")
os.makedirs(pk, exist_ok=True)
N_MELS, V = 16, 41  # 40 tokens + blank
mel, mask, valid = parakeet_features(audio, N_MELS)
mel128, _, _ = parakeet_features(audio, 128)
T_enc = valid_len(valid)
tensors = {"audio": torch.from_numpy(audio), "mel16": mel[0, :valid].T.contiguous(),
           "mel128": mel128[0, :valid].T.contiguous()}
ids = {}

# TDT
cfg = ParakeetTDTConfig(encoder_config=encoder_config(N_MELS, False), vocab_size=V, decoder_hidden_size=24,
                        num_decoder_layers=2, durations=[0, 1, 2, 3, 4], blank_token_id=V - 1, pad_token_id=V - 1,
                        max_symbols_per_step=10)
tdt = ParakeetForTDT(cfg).eval()
randomize(tdt)
with torch.no_grad():
    tdt.encoder_projector.weight.mul_(4.0)  # both the audio and the emitted tokens move the joint
    tdt.decoder.decoder_projector.weight.mul_(25.0)
    tdt.joint.head.bias[V:] += torch.tensor([0.0, 1.0, 0.5, 0.0, 0.0])
    out = tdt.get_audio_features(input_features=mel, attention_mask=mask)
    enc = out.last_hidden_state[0, :T_enc]
for bias in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:  # blank bias: a varied transcript
    with torch.no_grad():
        tdt.joint.head.bias[V - 1] += bias
        gen = tdt.generate(input_features=mel, attention_mask=mask, decoder_start_token_id=V - 1,
                           pad_token_id=V - 1, eos_token_id=None,
                           suppress_tokens=list(range(V, V + 5)))  # the duration columns
    seq = [int(x) for x in gen.sequences[0, 1:] if int(x) != V - 1]
    nemo = nemo_tdt(tdt, out.pooler_output[0, :T_enc], V - 1, V, [0, 1, 2, 3, 4], 10)
    if seq == nemo and 6 <= len(seq) <= 40 and len(set(seq)) >= 4:
        break
    with torch.no_grad():
        tdt.joint.head.bias[V - 1] -= bias
assert seq == nemo, f"HF generate {seq} != NeMo loop {nemo}"
print("tdt ids", seq)
tensors["enc_tdt"] = enc.contiguous()
ids["ids_tdt"] = seq
save(tdt, os.path.join(pk, "tdt"))

# RNN-T
cfg = ParakeetRNNTConfig(encoder_config=encoder_config(N_MELS, False), vocab_size=V, decoder_hidden_size=24,
                         num_decoder_layers=2, blank_token_id=V - 1, pad_token_id=V - 1, max_symbols_per_step=3)
rnnt = ParakeetForRNNT(cfg).eval()
randomize(rnnt)
with torch.no_grad():
    rnnt.encoder_projector.weight.mul_(4.0)
    rnnt.decoder.decoder_projector.weight.mul_(25.0)
    out = rnnt.get_audio_features(input_features=mel, attention_mask=mask)
for bias in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    with torch.no_grad():
        rnnt.joint.head.bias[V - 1] += bias
        gen = rnnt.generate(input_features=mel, attention_mask=mask, decoder_start_token_id=V - 1,
                            pad_token_id=V - 1, eos_token_id=None)
    seq = [int(x) for x in gen.sequences[0, 1:] if int(x) != V - 1]
    if 6 <= len(seq) <= 40 and len(set(seq)) >= 4 or bias == 3.0:
        break  # the last try keeps its bias, so the saved head matches the ids
    with torch.no_grad():
        rnnt.joint.head.bias[V - 1] -= bias
print("rnnt ids", seq)
tensors["enc_rnnt"] = out.last_hidden_state[0, :T_enc].contiguous()
ids["ids_rnnt"] = seq
save(rnnt, os.path.join(pk, "rnnt"))

# CTC
cfg = ParakeetCTCConfig(encoder_config=encoder_config(N_MELS, True), vocab_size=V, pad_token_id=V - 1)
ctc = ParakeetForCTC(cfg).eval()
randomize(ctc)
with torch.no_grad():
    o = ctc(input_features=mel, attention_mask=mask, output_hidden_states=True)
    seqs = ctc.generate(input_features=mel, attention_mask=mask)
    hs = ctc.encoder(input_features=mel, attention_mask=mask).last_hidden_state
path = [int(x) for x in seqs[0, :T_enc]]
seq, prev = [], -1
for k in path:
    if k != prev and k != V - 1:
        seq.append(k)
    prev = k
print("ctc ids", seq)
tensors["enc_ctc"] = hs[0, :T_enc].contiguous()
ids["ids_ctc"] = seq
save(ctc, os.path.join(pk, "ctc"))

save_file({k: v.float().contiguous() for k, v in tensors.items()}, os.path.join(pk, "ref.safetensors"))
with open(os.path.join(pk, "ref.json"), "w") as f:
    json.dump(dict(ids, valid_frames=valid, encoder_frames=T_enc), f, indent=1)

# ----------------------------------------------------------- IndicConformer
ic = os.path.join(out_root, "indicconformer-tiny")
os.makedirs(ic, exist_ok=True)
LANGS = ["hi", "ta", "bn"]  # CTC column order: hi 0.., ta 12.., bn 24..
OFFS = {"hi": 0, "ta": 12, "bn": 24}
LV = 12                      # tokens per language
CTCV = LV * len(LANGS) + 1   # + shared blank
H, LAYERS, MAX_SYM = 24, 2, 10
SOS = LV                     # model_onnx config: SOS = BLANK_ID (local blank)

ecfg = ParakeetEncoderConfig(**encoder_config(N_MELS, True))
encoder = ParakeetEncoder(ecfg).eval()
ctc_head = torch.nn.Linear(32, CTCV)
embedding = torch.nn.Embedding(CTCV, H)
lstm = torch.nn.LSTM(H, H, num_layers=LAYERS, batch_first=True)
pred_proj = torch.nn.Linear(H, H)
enc_proj = torch.nn.Linear(32, H)
heads = {l: torch.nn.Linear(H, LV + 1) for l in LANGS}
parts = torch.nn.ModuleDict(dict(encoder=encoder, ctc=ctc_head, emb=embedding, lstm=lstm, pp=pred_proj, ep=enc_proj,
                                 **{"h_" + k: v for k, v in heads.items()}))
randomize(parts)
with torch.no_grad():
    enc_proj.weight.mul_(4.0)
    pred_proj.weight.mul_(25.0)

fb16 = filters(N_MELS).T.contiguous()  # (257, n_mels), as preprocessor.ts stores it
feats, frames = indic_features(audio, fb16)
with torch.no_grad():
    enc = encoder(input_features=feats.transpose(1, 2)).last_hidden_state  # (1, T, D)
    logits = ctc_head(enc)[0]
    proj = enc_proj(enc)[0]

pieces = ["<unk>"] + [("▁" if i % 3 == 0 else "") + chr(0x900 + 5 * i % 120 + 5) for i in range(1, LV)] + ["<b>"]
vocab = {l: [p if j == 0 else p + str(LANGS.index(l)) for j, p in enumerate(pieces)] for l in LANGS}


def ctc_decode(lang):
    cols = list(range(OFFS[lang], OFFS[lang] + LV)) + [CTCV - 1]
    lp = torch.log_softmax(logits[:, cols], dim=-1)
    coll = torch.unique_consecutive(lp.argmax(-1))
    out_ids = [int(x) for x in coll if int(x) != LV]
    return out_ids, "".join(vocab[lang][x] for x in out_ids).replace("▁", " ").strip()


def rnnt_decode(lang):
    hyp = [SOS]
    state = None
    with torch.no_grad():
        for t_ in range(proj.shape[0]):
            f = proj[t_]
            not_blank, symbols = True, 0
            while not_blank and symbols < MAX_SYM:
                o, st = lstm(embedding(torch.tensor([[hyp[-1]]])), state)
                g = pred_proj(o)[0, 0]
                k = int(torch.log_softmax(heads[lang](torch.relu(f + g)), -1).argmax())
                if k == LV:
                    not_blank = False
                else:
                    hyp.append(k)
                    state = st
                symbols += 1
    out_ids = hyp[1:]
    return out_ids, "".join(vocab[lang][x] for x in out_ids).replace("▁", " ").strip()


ref = {}
for l in LANGS:
    ref["ctc_" + l], ref["ctc_text_" + l] = ctc_decode(l)
    for bias in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:  # blank bias of this language's head
        with torch.no_grad():
            heads[l].bias[LV] += bias
        ids_, text_ = rnnt_decode(l)
        if 4 <= len(ids_) <= 40 and len(set(ids_)) >= 3 or bias == 3.0:
            break  # the last try keeps its bias, so the saved head matches the ids
        with torch.no_grad():
            heads[l].bias[LV] -= bias
    ref["rnnt_" + l], ref["rnnt_text_" + l] = ids_, text_
    print(l, "ctc", ref["ctc_" + l], "rnnt", ref["rnnt_" + l])

fb80 = filters(80).T.contiguous()
mel80, _ = indic_features(audio, fb80)
itensors = {"audio": torch.from_numpy(audio), "mel": feats[0].contiguous(), "mel80": mel80[0].contiguous(),
            "enc": enc[0].contiguous()}
if pre_ts:
    pre = torch.jit.load(pre_ts, map_location="cpu")
    with torch.no_grad():
        real, rl = pre(input_signal=torch.from_numpy(audio)[None], length=torch.tensor([n]))
    diff = float((real[0] - mel80[0]).abs().max())
    print("preprocessor.ts vs transcription: max diff", diff, "frames", int(rl[0]))
    assert diff < 1e-3
    itensors["mel80"] = real[0].contiguous()

sd = {}
for k, v in encoder.state_dict().items():
    sd["encoder." + k] = v
sd["ctc_head.weight"] = ctc_head.weight[:, :, None]  # Conv1d (V, D, 1), as the export
sd["ctc_head.bias"] = ctc_head.bias
sd["decoder.embedding.weight"] = embedding.weight
for k, v in lstm.state_dict().items():
    sd["decoder.lstm." + k] = v
sd["decoder.decoder_projector.weight"], sd["decoder.decoder_projector.bias"] = pred_proj.weight, pred_proj.bias
sd["encoder_projector.weight"], sd["encoder_projector.bias"] = enc_proj.weight, enc_proj.bias
for l in LANGS:
    sd[f"joint.heads.{l}.weight"], sd[f"joint.heads.{l}.bias"] = heads[l].weight, heads[l].bias
save_file({k: v.detach().float().contiguous() for k, v in sd.items() if v.dtype.is_floating_point},
          os.path.join(ic, "model.safetensors"))
config = dict(model_type="indicconformer", encoder_config=encoder_config(N_MELS, True), languages=LANGS,
              language_offsets=OFFS, lang_vocab_size=LV, ctc_vocab_size=CTCV, blank_token_id=CTCV - 1,
              pred_vocab_size=CTCV, decoder_hidden_size=H, num_decoder_layers=LAYERS, sos_token_id=SOS,
              max_symbols_per_step=MAX_SYM, hidden_act="relu")
with open(os.path.join(ic, "config.json"), "w") as f:
    json.dump(config, f, indent=1)
with open(os.path.join(ic, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=1)
save_file({k: v.float().contiguous() for k, v in itensors.items()}, os.path.join(ic, "ref.safetensors"))
with open(os.path.join(ic, "ref.json"), "w", encoding="utf-8") as f:
    json.dump(dict(ref, frames=frames, encoder_frames=int(enc.shape[1])), f, ensure_ascii=False, indent=1)
print("wrote", pk, ic)
