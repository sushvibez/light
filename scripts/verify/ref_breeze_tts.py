"""Tiny-weight reference for Breeze TTS 2 (BreezeBlue/Breeze-TTS-2).

Usage: python -I ref_breeze_tts.py <out dir> <breeze-tts checkout> <qwen_tts folder> [packages]

  <breeze-tts checkout>  https://github.com/breezeblue-ai/breeze-tts (Apache 2.0)
  <qwen_tts folder>      the unpacked qwen-tts 0.1.1 wheel (the folder holding
                         qwen_tts/; its 12 Hz audio tokenizer decodes the codes)
  [packages]             optional folder put first on sys.path: transformers
                         4.57.3 (the repo's pin; pip install --target)

Builds a random BreezeForConditionalGeneration with the official classes
(T5Gemma 2 text encoder, Qwen3 backbone, Llama depth decoder with llama3
RoPE scaling and per-codebook heads), scaled down (4 codebooks of 32 codes,
audio vocabulary 35, three reserved ids), and a random
Qwen3TTSTokenizerV2Decoder with head_dim * heads != hidden as the real one.
Writes to <out dir> (models/testdata/breeze-tts-tiny):
  config.json, generation_config.json, model.safetensors  checkpoint layout
  audio_tokenizer/config.json, audio_tokenizer/model.safetensors
  ref.json, ref.safetensors:
    text_hidden     the text encoder's last hidden state for the plain prompt
    embeds          the backbone input (text_encoder_proj of it)
    logits0         the backbone's first logits (audio vocab + EOS)
    depth_logits0   the depth decoder's logits for frame 0 (teacher forced)
    frames          model.generate, greedy, repetition penalty 1.1
    frames_cfg      the same with an instruction prompt and CFG (negative:
                    the plain prompt), as breeze_infer's tts_instruction
    audio           Qwen3TTSTokenizerV2Decoder on frames (one pass)
    codec_codes, audio_chunked  chunked_decode(chunk 3, left context 2)
Everything in F32 on the CPU.
"""
import importlib
import json
import os
import sys
import types

out, breeze_src, qwen_src = sys.argv[1], sys.argv[2], sys.argv[3]
if len(sys.argv) > 4:
    sys.path.insert(0, sys.argv[4])
sys.path.insert(0, breeze_src)

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

torch.manual_seed(0)

# The 12 Hz tokenizer modules without qwen_tts/__init__ (which pulls in the
# whole TTS stack): a stand-in package over their folder.
pkg = types.ModuleType("qwen_tts_12hz")
pkg.__path__ = [os.path.join(qwen_src, "qwen_tts", "core", "tokenizer_12hz")]
sys.modules["qwen_tts_12hz"] = pkg
qcfg_mod = importlib.import_module("qwen_tts_12hz.configuration_qwen3_tts_tokenizer_v2")
qmod = importlib.import_module("qwen_tts_12hz.modeling_qwen3_tts_tokenizer_v2")

from models import breeze as breeze_mod  # noqa: E402
from models.breeze import BreezeForConditionalGeneration  # noqa: E402
from models.breeze_config import BreezeConfig  # noqa: E402

K, CODEBOOK, AV = 4, 32, 35  # codebooks, codec codes, audio vocab (3 reserved)
TEXT_VOCAB = 300
SPEAKER, INS_BOS, INS_EOS = 280, 297, 298
PENALTY = 1.1
FRAMES = 8
CFG = 2.5

cfg = dict(
    architectures=["BreezeForConditionalGeneration"], model_type="breeze",
    num_codebooks=K, vocab_size=AV, audio_embed_size=64, audio_token_id=290, audio_eos_token_id=291,
    codebook_eos_token_id=0, codebook_pad_token_id=AV - 1, bos_token_id=2, eos_token_id=1, pad_token_id=0,
    hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, max_position_embeddings=256, rms_norm_eps=1e-5,
    rope_theta=500000, text_vocab_size=TEXT_VOCAB, tie_codebooks_embeddings=True,
    backbone_model_type="qwen3",
    backbone_config=dict(
        architectures=["Qwen3ForCausalLM"], model_type="qwen3", hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        rms_norm_eps=1e-6, rope_theta=1000000, max_position_embeddings=256, vocab_size=100,
        tie_word_embeddings=True, attention_bias=False, rope_scaling=None, use_sliding_window=False,
        sliding_window=None, hidden_act="silu"),
    depth_decoder_config=dict(
        model_type="breeze_depth_decoder_model", num_codebooks=K, backbone_hidden_size=64,
        audio_embed_size=64, vocab_size=AV, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=K + 1,
        rms_norm_eps=1e-5, rope_theta=500000, hidden_act="silu",
        rope_scaling=dict(rope_type="llama3", factor=32.0, high_freq_factor=0.0078125,
                          low_freq_factor=0.001953125, original_max_position_embeddings=16)),
    codec_config=dict(model_type="mimi", codebook_size=CODEBOOK, sampling_rate=24000),
    text_encoder_config=dict(
        model_type="t5gemma2_text", vocab_size=TEXT_VOCAB, hidden_size=32, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        query_pre_attn_scalar=16, sliding_window=6,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        rope_parameters={"full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1000000},
                         "sliding_attention": {"rope_type": "default", "rope_theta": 10000}},
        rms_norm_eps=1e-6, hidden_activation="gelu_pytorch_tanh", eoi_token_index=299,
        max_position_embeddings=512, dropout_rate=0.0, attention_dropout=0.0,
        attn_logit_softcapping=None, final_logit_softcapping=None,
        preferred_attn_implementation="eager", bos_token_id=2, eos_token_id=1, pad_token_id=0),
    text_encoder_proj_type="linear",
)

config = BreezeConfig(**cfg)
config._attn_implementation = "eager"

# The Mimi codec_model is only Breeze's training-time audio encoder; a
# placeholder keeps the tiny model from building one.
_from_config = breeze_mod.AutoModel.from_config


def _no_mimi(c, *a, **kw):
    if getattr(c, "model_type", "") == "mimi":
        return torch.nn.Module()
    return _from_config(c, *a, **kw)


breeze_mod.AutoModel.from_config = _no_mimi
model = BreezeForConditionalGeneration(config)
breeze_mod.AutoModel.from_config = _from_config
model = model.float().eval()


def randomize(module, gemma_norm_prefix=None):
    """Random weights with O(1) activations (the default init is near zero)."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.dim() == 1:
                if "norm" in name:
                    one = 0.0 if (gemma_norm_prefix and name.startswith(gemma_norm_prefix)) else 1.0
                    p.copy_(one + 0.1 * torch.randn_like(p))
                elif "cluster_usage" in name:
                    p.copy_(torch.rand_like(p) * 1.5 + 0.5)
                elif "scale" in name or "gamma" in name:
                    p.copy_(0.3 + 0.1 * torch.randn_like(p))
                else:
                    p.copy_(0.3 * torch.randn_like(p))
            elif "embed" in name and "projector" not in name or "embedding_sum" in name:
                p.copy_(torch.randn_like(p))
            elif "codebooks_head" in name:
                p.copy_(torch.randn_like(p) / p.shape[1] ** 0.5)
            else:
                fan_in = 1
                for d in p.shape[1:]:
                    fan_in *= d
                p.copy_(torch.randn_like(p) / fan_in ** 0.5)


randomize(model, gemma_norm_prefix="text_encoder.")
model.tie_weights()
assert model.backbone_model.embed_tokens.embed_audio_tokens.weight.data_ptr() == \
    model.depth_decoder.model.embed_tokens.weight.data_ptr()

# Audio tokenizer decoder (Qwen3TTSTokenizerV2Decoder).
dcfg = dict(codebook_size=CODEBOOK, hidden_size=16, latent_dim=24, codebook_dim=16, head_dim=8,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=32, num_hidden_layers=2,
            num_quantizers=K, sliding_window=3, rope_theta=10000, rms_norm_eps=1e-5,
            layer_scale_initial_scale=0.01, upsample_rates=[2, 3], upsampling_ratios=[2],
            decoder_dim=32, max_position_embeddings=8000, attention_bias=False, hidden_act="silu")
dconf = qcfg_mod.Qwen3TTSTokenizerV2DecoderConfig(**dcfg)
dconf._attn_implementation = "eager"
decoder = qmod.Qwen3TTSTokenizerV2Decoder(dconf).float().eval()
randomize(decoder)
with torch.no_grad():  # keep most samples inside the final clamp to [-1, 1]
    decoder.decoder[-1].conv.weight.mul_(0.1)
    decoder.decoder[-1].conv.bias.zero_()

os.makedirs(os.path.join(out, "audio_tokenizer"), exist_ok=True)
cfg_out = dict(cfg)
cfg_out["transformers_version"] = "4.57.3"
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(cfg_out, f, indent=1)
with open(os.path.join(out, "generation_config.json"), "w") as f:
    json.dump(dict(bos_token_id=2, eos_token_id=[1], pad_token_id=0, do_sample=True, temperature=0.9,
                   depth_decoder_do_sample=True, depth_decoder_temperature=0.9, max_new_tokens=750), f, indent=1)
sd = {k: v.contiguous() for k, v in model.state_dict().items()
      if not k.startswith("codec_model.") and not k.startswith("embed_text_tokens.")
      and k != "backbone_model.embed_tokens.embed_audio_tokens.weight"}  # tied: not in the checkpoint
save_file(sd, os.path.join(out, "model.safetensors"))
with open(os.path.join(out, "audio_tokenizer", "config.json"), "w") as f:
    json.dump(dict(architectures=["Qwen3TTSTokenizerV2Model"], model_type="qwen3_tts_tokenizer_12hz",
                   encoder_valid_num_quantizers=K, input_sample_rate=24000, output_sample_rate=24000,
                   decode_upsample_rate=12, encode_downsample_rate=12, decoder_config=dcfg), f, indent=1)
save_file({"decoder." + k: v.contiguous() for k, v in decoder.state_dict().items()},
          os.path.join(out, "audio_tokenizer", "model.safetensors"))

# Prompts as breeze_infer.templates builds them: one text segment
# "<bos>[S0]text" (instruction: "<bos>[S0]<ins_bos>instr<ins_eos>text").
g = torch.Generator().manual_seed(1)
text = torch.randint(3, 270, (9,), generator=g).tolist()
instr = torch.randint(3, 270, (4,), generator=g).tolist()
plain = [2, SPEAKER] + text
withins = [2, SPEAKER, INS_BOS] + instr + [INS_EOS] + text


def inputs(ids):
    t = torch.tensor([ids])
    return dict(input_ids=t, attention_mask=torch.ones_like(t), text_ids_mask=torch.ones_like(t, dtype=torch.bool),
                text_ids_len=torch.tensor([len(ids)]))


ref = {}
with torch.no_grad():
    p = inputs(plain)
    te = model.text_encoder(input_ids=p["input_ids"], attention_mask=p["attention_mask"])
    ref["text_hidden"] = te.last_hidden_state[0]
    merged = model._merge_input_ids_with_input_values(**p)
    ref["embeds"] = merged["inputs_embeds"][0]
    out0 = model(**p, use_cache=False, logits_to_keep=1)
    ref["logits0"] = out0.logits[0, -1]

    gen_kw = dict(do_sample=False, depth_decoder_do_sample=False, max_new_tokens=FRAMES,
                  repetition_penalty=PENALTY, top_k=None, top_p=None, temperature=None,
                  depth_decoder_top_k=None, depth_decoder_top_p=None, depth_decoder_temperature=None)
    frames = model.generate(**p, **gen_kw)
    frames = frames[0] if not isinstance(frames, torch.Tensor) else frames
    frames = frames.reshape(-1, K)
    ref["frames"] = frames.to(torch.int64)

    # Depth decoder logits for frame 0, teacher forced on the generated codes.
    bh = model.backbone_model(inputs_embeds=merged["inputs_embeds"], attention_mask=p["attention_mask"]).last_hidden_state
    dd = model.depth_decoder(input_ids=torch.cat([torch.zeros(1, 1, dtype=torch.long), frames[:1, :K - 1]], 1),
                             backbone_last_hidden_state=bh[:, -1], use_cache=False)
    ref["depth_logits0"] = dd.logits[0]

    c = inputs(withins)
    n = inputs(plain)
    frames_cfg = model.generate(**c, cfg_scale=CFG, cfg_negative_prompt_ids=n["input_ids"],
                                cfg_negative_prompt_attention_mask=n["attention_mask"],
                                cfg_negative_text_ids_mask=n["text_ids_mask"],
                                cfg_negative_text_ids_len=n["text_ids_len"], **gen_kw)
    frames_cfg = frames_cfg[0] if not isinstance(frames_cfg, torch.Tensor) else frames_cfg
    ref["frames_cfg"] = frames_cfg.reshape(-1, K).to(torch.int64)

    # Codec: the generated frames up to the first all-pad (EOS) frame.
    keep = frames
    pad = (keep == AV - 1).all(-1).nonzero()
    if pad.numel():
        keep = keep[: int(pad[0])]
    assert keep.shape[0] >= 2, "too few frames before EOS; change the seed"
    ref["audio"] = decoder(keep.T.unsqueeze(0)).reshape(-1)
    codes = torch.randint(0, CODEBOOK, (1, K, 7), generator=g)
    ref["codec_codes"] = codes[0]
    ref["audio_chunked"] = decoder.chunked_decode(codes, chunk_size=3, left_context_size=2).reshape(-1)

meta = dict(plain=plain, instruction=withins, frames=FRAMES, repetition_penalty=PENALTY, cfg_scale=CFG,
            codebook_size=CODEBOOK, num_codebooks=K, chunk=3, left_context=2,
            frames_list=ref["frames"].tolist(), frames_cfg_list=ref["frames_cfg"].tolist())
with open(os.path.join(out, "ref.json"), "w") as f:
    json.dump(meta, f, indent=1)
save_file({k: v.contiguous().float() if v.is_floating_point() else v.contiguous() for k, v in ref.items()},
          os.path.join(out, "ref.safetensors"))
print("frames", ref["frames"].tolist())
print("frames_cfg", ref["frames_cfg"].tolist())
print("audio", ref["audio"].shape, "chunked", ref["audio_chunked"].shape)
