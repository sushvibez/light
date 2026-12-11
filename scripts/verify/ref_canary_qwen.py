"""Tiny-weight reference for Canary-Qwen (NeMo SALM) in models/canary_qwen_test.go.

Usage: python -I ref_canary_qwen.py <models/testdata>

nvidia/canary-qwen-2.5b is a NeMo SALM: AudioToMelSpectrogramPreprocessor,
a FastConformer ConformerEncoder (canary-1b-flash), an IdentityConnector,
a linear projection, and Qwen3-1.7B with a PEFT LoRA on q_proj / v_proj.
NeMo itself is not needed here: the pieces are transformers' equivalents
with random weights, scaled down, saved under NeMo's names:

  features   NeMo's featurizer (pre-emphasis, centred zero-padded STFT of
             the stored window, power, stored filterbank, log(x + 2^-24),
             per-feature normalisation over len // hop frames), with the
             window and filterbank rounded to BF16 as the real checkpoint
             stores them;
  encoder    transformers' ParakeetEncoder (NeMo's ConformerEncoder with
             xscaling off), run with the feature mask; its weights are
             renamed to NeMo's (pre_encode.conv.N, linear_q, linear_pos,
             pos_bias_u, conv.batch_norm, ...);
  proj       torch.nn.Linear;
  LLM        transformers' Qwen3ForCausalLM wrapped by peft (r 8, alpha 16,
             q_proj / v_proj, random lora_B), the embedding table moved to
             the top level as SALM does (embed_tokens.weight), the rest
             under llm.base_model.model.model.*;
  generate   SALM.generate: the prompt ids embedded with the audio tag as
             token 0, the tag's row replaced by the projected frames,
             greedy decoding (peft model, LoRA unmerged) until EOS.

Writes canary-qwen-tiny/: config.json (NeMo layout), llm/config.json,
model.safetensors, ref.safetensors (audio, mel: 16 bins x valid frames,
enc: encoder output, audio_emb: projected rows, logits0: first-step
logits) and ref.json (prompt ids, tag id, EOS, greedy ids, frame counts).
Everything F32 on the CPU except the BF16 window and filterbank.
"""
import json
import math
import os
import sys

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import ParakeetEncoderConfig, Qwen3Config, Qwen3ForCausalLM
from transformers.audio_utils import mel_filter_bank
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder

out = os.path.join(sys.argv[1], "canary-qwen-tiny")
os.makedirs(os.path.join(out, "llm"), exist_ok=True)
torch.manual_seed(0)
rng = np.random.default_rng(0)

# 1.21 s of a gliding two-tone signal with noise (as ref_parakeet.py).
SR = 16000
n = 19360
t = np.arange(n) / SR
f0 = 180 + 220 * t
audio = (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / SR) + 0.15 * np.sin(2 * np.pi * 1250 * t)
         + 0.02 * rng.standard_normal(n)) * np.hanning(n) ** 0.25
audio = audio.astype(np.float32)

N_MELS, D_ENC, D_LM, V = 16, 32, 64, 320
window = torch.hann_window(400, periodic=False).to(torch.bfloat16)
fb = mel_filter_bank(num_frequency_bins=257, num_mel_filters=N_MELS, min_frequency=0.0, max_frequency=SR / 2,
                     sampling_rate=SR, norm="slaney", mel_scale="slaney")
fb = torch.from_numpy(fb.T.astype(np.float32)).to(torch.bfloat16)  # (n_mels, 257)


def features(wave):
    """NeMo FilterbankFeatures (eval, no dither) for one clip."""
    x = torch.from_numpy(wave)[None]
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], dim=1)
    stft = torch.stft(x, 512, hop_length=160, win_length=400, window=window.float(), center=True,
                      return_complex=True, pad_mode="constant")
    mag = torch.view_as_real(stft)
    mag = torch.sqrt(mag.pow(2).sum(-1)).pow(2)
    mel = torch.log(fb.float() @ mag + 2 ** -24).permute(0, 2, 1)  # (1, frames, n_mels)
    length = torch.tensor([len(wave) // 160])
    mask = torch.arange(mel.shape[1])[None, :] < length[:, None]
    m = mask.unsqueeze(-1)
    xm = mel * m
    mean = (xm.sum(dim=1) / length.unsqueeze(-1)).unsqueeze(1)
    var = ((xm - mean) ** 2 * m).sum(dim=1) / (length - 1).unsqueeze(-1)
    mel = (mel - mean) / (torch.sqrt(var).unsqueeze(1) + 1e-5) * m
    return mel, mask.long(), int(length[0])


def randomize(model, g):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p[0].numel()))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(0.1 * torch.randn(b.shape, generator=g))
            elif name.endswith("running_var"):
                b.copy_(0.5 + torch.rand(b.shape, generator=g))


g = torch.Generator().manual_seed(1)
mel, mask, valid = features(audio)

# Encoder (NeMo ConformerEncoder == transformers' ParakeetEncoder).
ecfg = ParakeetEncoderConfig(hidden_size=D_ENC, num_hidden_layers=2, num_attention_heads=4, intermediate_size=4 * D_ENC,
                             conv_kernel_size=9, subsampling_factor=8, subsampling_conv_channels=8,
                             num_mel_bins=N_MELS, subsampling_conv_kernel_size=3, subsampling_conv_stride=2,
                             scale_input=False, attention_bias=True, convolution_bias=True, dropout=0.0,
                             attention_dropout=0.0, activation_dropout=0.0, layerdrop=0.0)
enc_model = ParakeetEncoder(ecfg).eval()
randomize(enc_model, g)
proj = torch.nn.Linear(D_ENC, D_LM)
randomize(proj, g)
with torch.no_grad():
    eo = enc_model(input_features=mel, attention_mask=mask)
    n_enc = int(eo.attention_mask.sum()) if getattr(eo, "attention_mask", None) is not None else None
    T_enc = valid
    for _ in range(3):
        T_enc = (T_enc + 2 - 3) // 2 + 1
    assert n_enc in (None, T_enc), (n_enc, T_enc)
    enc = eo.last_hidden_state[0, :T_enc]
    audio_emb = proj(enc)

# LLM with LoRA.
qcfg = Qwen3Config(vocab_size=V, hidden_size=D_LM, intermediate_size=2 * D_LM, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True,
                   max_position_embeddings=256, rms_norm_eps=1e-6,
                   rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
llm = Qwen3ForCausalLM(qcfg).eval()
randomize(llm, g)
llm.tie_weights()
lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0, task_type="CAUSAL_LM")
peft_llm = get_peft_model(llm, lcfg).eval()
with torch.no_grad():
    for name, p in peft_llm.named_parameters():
        if "lora_B" in name:
            p.copy_(0.2 * torch.randn(p.shape, generator=g))

# Prompt: "<|im_start|>user\nTranscribe ...: <tag><|im_end|>\n<|im_start|>assistant\n" with tiny ids.
IM_START, IM_END, NL, TAG = 300, 301, 7, 310
prompt = [IM_START, 20, NL, 21, 22, 23, 24, 25, TAG, IM_END, NL, IM_START, 26, NL]
at = prompt.index(TAG)


def generate(eos, max_new):
    emb = peft_llm.get_input_embeddings()
    ids = torch.tensor([[0 if v == TAG else v for v in prompt]])
    with torch.no_grad():
        e = emb(ids)
        x = torch.cat([e[:, :at], audio_emb[None], e[:, at + 1:]], dim=1)
        first = peft_llm(inputs_embeds=x).logits[0, -1]
        gen = peft_llm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long),
                                max_new_tokens=max_new, do_sample=False, eos_token_id=eos, pad_token_id=0)
    seq = gen[0].tolist()
    if eos is not None and eos in seq:
        seq = seq[:seq.index(eos)]
    return seq, first


free, logits0 = generate(None, 16)
# An EOS that greedy reaches after a few tokens, to check the stop.
eos = next(v for i, v in enumerate(free) if i >= 6 and v not in free[:i])
ids, _ = generate(eos, 24)
assert ids == free[:free.index(eos)], (ids, free)
print("free run", free)
print("ids", ids, "eos", eos)

# Checkpoint under NeMo / SALM names.
nemo = {
    "pre_encode.conv.": "subsampling.layers.", "pre_encode.out.": "subsampling.linear.",
    ".self_attn.linear_q.": ".self_attn.q_proj.", ".self_attn.linear_k.": ".self_attn.k_proj.",
    ".self_attn.linear_v.": ".self_attn.v_proj.", ".self_attn.linear_out.": ".self_attn.o_proj.",
    ".self_attn.linear_pos.": ".self_attn.relative_k_proj.", ".self_attn.pos_bias_u": ".self_attn.bias_u",
    ".self_attn.pos_bias_v": ".self_attn.bias_v", ".conv.batch_norm.": ".conv.norm.",
}
w = {"perception.preprocessor.featurizer.fb": fb[None].contiguous(),
     "perception.preprocessor.featurizer.window": window.contiguous()}
for k, v in enc_model.state_dict().items():
    name = k
    for a, b in nemo.items():
        name = name.replace(b, a)
    w["perception.encoder." + name] = v.contiguous()
w["perception.proj.weight"] = proj.weight.detach().contiguous()
w["perception.proj.bias"] = proj.bias.detach().contiguous()
for k, v in peft_llm.state_dict().items():
    if k.endswith("embed_tokens.weight"):
        w["embed_tokens.weight"] = v.contiguous()
    elif k.endswith("lm_head.weight"):
        continue  # tied: SALM's checkpoint aliases it to embed_tokens.weight
    else:
        w["llm." + k] = v.contiguous()
assert any(".lora_A.default." in k for k in w) and any(".base_layer." in k for k in w), sorted(w)[:20]
save_file({k: v.clone() for k, v in w.items()}, os.path.join(out, "model.safetensors"),
          metadata={"llm.base_model.model.lm_head.weight": "embed_tokens.weight"})
config = {
    "audio_locator_tag": "<|audioplaceholder|>",
    "lora": {"lora_alpha": 16, "lora_dropout": 0.0, "r": 8, "target_modules": ["q_proj", "v_proj"],
             "task_type": "CAUSAL_LM"},
    "perception": {
        "encoder": {"_target_": "nemo.collections.asr.modules.ConformerEncoder", "att_context_size": [-1, -1],
                    "conv_kernel_size": 9, "conv_norm_type": "batch_norm", "d_model": D_ENC, "feat_in": N_MELS,
                    "feat_out": -1, "ff_expansion_factor": 4, "n_heads": 4, "n_layers": 2,
                    "self_attention_model": "rel_pos", "subsampling": "dw_striding",
                    "subsampling_conv_channels": 8, "subsampling_factor": 8, "untie_biases": True,
                    "xscaling": False},
        "modality_adapter": {"_target_": "nemo.collections.speechlm2.modules.perception.IdentityConnector",
                             "d_model": D_ENC},
        "output_dim": D_LM,
        "preprocessor": {"_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
                         "dither": 1e-05, "features": N_MELS, "log": True, "n_fft": 512,
                         "normalize": "per_feature", "sample_rate": 16000, "window": "hann",
                         "window_size": 0.025, "window_stride": 0.01},
    },
    "pretrained_llm": "Qwen/Qwen3-1.7B",
    "prompt_format": "qwen",
    "torch_dtype": "float32",
}
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(config, f, indent=1)
with open(os.path.join(out, "llm", "config.json"), "w") as f:
    f.write(qcfg.to_json_string())
save_file({"audio": torch.from_numpy(audio), "mel": mel[0, :valid].T.contiguous(), "enc": enc.contiguous(),
           "audio_emb": audio_emb.detach().contiguous(), "logits0": logits0.contiguous()},
          os.path.join(out, "ref.safetensors"))
with open(os.path.join(out, "ref.json"), "w") as f:
    json.dump(dict(prompt=prompt, audio_tag=TAG, eos=eos, ids=ids, valid_frames=valid, encoder_frames=T_enc), f)
print("wrote", out)
