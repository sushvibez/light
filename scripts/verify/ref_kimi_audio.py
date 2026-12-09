"""Tiny-weight reference for Kimi-Audio (moonshotai/Kimi-Audio-7B-Instruct).

Usage: python -I ref_kimi_audio.py <light testdata dir> <Kimi-Audio checkout>
           <GLM-4-Voice checkout> <HF repo dir with modeling_moonshot_kimia.py> <wav 16 kHz>

Builds Kimi-Audio's audio-in path from its own classes with small random
configs (F32, CPU): the GLM-4-Voice WhisperVQ tokenizer (discrete 12.5 Hz
tokens), Kimi's Whisper encoder (continuous features, 4 frames stacked),
MoonshotKimiaForCausalLM (Qwen2 decoder, VQ adaptor, MIMO audio branch and
the text / audio heads), KimiAPromptManager.get_prompt and
KimiAudio._generate_loop (greedy); then the speech output:
KimiAudio.detokenize_audio with PrefixStreamingFlowMatchingDetokenizer
(the DiTPrefix flow model, look-ahead streaming, a KV cache trimmed to
MAX_KV frames) and the BigVGAN vocoder. Saves weights, inputs and outputs
to <testdata>/kimi-audio-tiny/.

Shims, so that the GPU-only code runs on a CPU without the CUDA packages:
flash_attn (also the varlen form) is replaced by
scaled_dot_product_attention in F32 (causal aligned to the bottom right,
as flash-attn does); the F32 -> F16 casts around flash attention, the
unused position_ids argument of apply_rotary_pos_emb (gone in
transformers 5) and the BF16 casts (mel, detokenizer) are removed, so
everything runs in F32; torch.cuda.current_device returns "cpu";
librosa.load reads the 16-bit WAV with the wave module; torchaudio is a
stub (16 kHz input needs no resampling); kimia.py is run without its
detokenizer import; timm's Mlp is fc1 / GELU / fc2; torchdyn's Euler
NeuralODE is the same Euler loop on the time grid; the vocoder uses the
torch Activation1d (the release fuses it in a CUDA kernel).
"""
import importlib.util
import json
import math
import os
import sys
import types
import wave

import numpy as np
import torch
import torch.nn.functional as F
import transformers.utils as tu
from safetensors.torch import save_file
from transformers import WhisperConfig, WhisperFeatureExtractor

OUT, KIMI, GLM, HF, WAV = sys.argv[1:6]
OUT = os.path.join(OUT, "kimi-audio-tiny")
os.makedirs(OUT, exist_ok=True)
torch.cuda.current_device = lambda: "cpu"


# --- shims -------------------------------------------------------------------

def _flash(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
    dt = q.dtype
    q, k, v = [t.float().transpose(1, 2) for t in (q, k, v)]
    H, KH = q.shape[1], k.shape[1]
    if KH != H:
        k = k.repeat_interleave(H // KH, 1)
        v = v.repeat_interleave(H // KH, 1)
    mask = None
    if causal:
        Tq, Tk = q.shape[2], k.shape[2]
        mask = torch.arange(Tk)[None, :] <= (torch.arange(Tq)[:, None] + (Tk - Tq))
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=softmax_scale)
    return o.transpose(1, 2).to(dt)


def _unsupported(*a, **k):
    raise NotImplementedError("not shimmed")


def _flash_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, dropout_p=0.0,
                  softmax_scale=None, causal=False, **kw):
    """flash_attn_varlen_func: (total, H, hd) packed sequences."""
    outs = []
    for b in range(len(cu_seqlens_q) - 1):
        qs, qe, ks, ke = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1]), int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
        outs.append(_flash(q[None, qs:qe], k[None, ks:ke], v[None, ks:ke], softmax_scale=softmax_scale, causal=causal)[0])
    assert int(cu_seqlens_k[-1]) == k.shape[0], "keys beyond cu_seqlens_k"
    return torch.cat(outs, 0)


fa = types.ModuleType("flash_attn")
fa.flash_attn_func = _flash
fa.flash_attn_varlen_func = _flash_varlen
fa.flash_attn_qkvpacked_func = _unsupported
fa.flash_attn_varlen_qkvpacked_func = _unsupported
fa.bert_padding = types.ModuleType("flash_attn.bert_padding")
fa.bert_padding.index_first_axis = fa.bert_padding.pad_input = fa.bert_padding.unpad_input = _unsupported
sys.modules["flash_attn"] = fa
sys.modules["flash_attn.bert_padding"] = fa.bert_padding


def read_wav(path, sr=16000):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == sr and w.getsampwidth() == 2 and w.getnchannels() == 1
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0, sr


lr = types.ModuleType("librosa")
lr.load = lambda path, sr=16000: read_wav(path, sr)
lr.filters = types.ModuleType("librosa.filters")
lr.filters.mel = _unsupported  # only the vocoder's training mel uses it
sys.modules["librosa"] = lr
sys.modules["librosa.filters"] = lr.filters


class _Mlp(torch.nn.Module):
    """timm.models.vision_transformer.Mlp (no dropout, no norm)."""

    def __init__(self, in_features, hidden_features, act_layer, drop=0):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = torch.nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


for _n in ("timm", "timm.models", "timm.models.vision_transformer"):
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["timm.models.vision_transformer"].Mlp = _Mlp
ta = types.ModuleType("torchaudio")
ta.transforms = types.SimpleNamespace(Resample=_unsupported)
ta.load = _unsupported
sys.modules["torchaudio"] = ta


def load_source(name, path, patches=(), package=None):
    src = open(path, encoding="utf-8").read()
    for old, new, count in patches:
        assert src.count(old) == count, (path, old, src.count(old))
        src = src.replace(old, new)
    mod = types.ModuleType(name)
    mod.__file__ = path
    mod.__package__ = package if package is not None else name.rpartition(".")[0]
    sys.modules[name] = mod
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def package(name, path):
    p = types.ModuleType(name)
    p.__path__ = [path]
    sys.modules[name] = p
    return p


# --- Kimi-Audio modules -----------------------------------------------------

tu.is_flash_attn_2_available = lambda: True
package("kimia_hf", HF)
kcfg = load_source("kimia_hf.configuration_moonshot_kimia", os.path.join(HF, "configuration_moonshot_kimia.py"))
kmod = load_source("kimia_hf.modeling_moonshot_kimia", os.path.join(HF, "modeling_moonshot_kimia.py"),
                   [("if input_dtype == torch.float32:", "if False:", 2),
                    # transformers 4.44's 5th argument (position_ids) was unused and is gone in 5.x
                    ("query_states, key_states, cos, sin, position_ids\n", "query_states, key_states, cos, sin\n", 1)])
tu.is_flash_attn_2_available = lambda: False  # GLM-4-Voice then keeps to its eager / SDPA attention

package("kimia_infer", os.path.join(KIMI, "kimia_infer"))
package("kimia_infer.models", os.path.join(KIMI, "kimia_infer", "models"))
package("kimia_infer.models.tokenizer", os.path.join(KIMI, "kimia_infer", "models", "tokenizer"))
package("kimia_infer.models.tokenizer.glm4", GLM)
package("kimia_infer.models.tokenizer.whisper_Lv3", os.path.join(KIMI, "kimia_infer", "models", "tokenizer", "whisper_Lv3"))
package("kimia_infer.api", os.path.join(KIMI, "kimia_infer", "api"))
package("kimia_infer.utils", os.path.join(KIMI, "kimia_infer", "utils"))
wdir = os.path.join(KIMI, "kimia_infer", "models", "tokenizer", "whisper_Lv3")
kwm = load_source("kimia_infer.models.tokenizer.whisper_Lv3.modeling_whisper", os.path.join(wdir, "modeling_whisper.py"))
kw = load_source("kimia_infer.models.tokenizer.whisper_Lv3.whisper", os.path.join(wdir, "whisper.py"),
                 [(".to(torch.bfloat16)", "", 2)])
from kimia_infer.models.tokenizer.glm4.speech_tokenizer.configuration_whisper import WhisperVQConfig
from kimia_infer.models.tokenizer.glm4.speech_tokenizer import modeling_whisper as glm_mw
from kimia_infer.models.tokenizer.glm4.speech_tokenizer.modeling_whisper import WhisperVQEncoder
from kimia_infer.models.tokenizer.glm4_tokenizer import Glm4Tokenizer
from kimia_infer.api.prompt_manager import KimiAPromptManager
from kimia_infer.utils.special_tokens import ExtraTokens
kapi = load_source("kimia_infer.api.kimia", os.path.join(KIMI, "kimia_infer", "api", "kimia.py"),
                   [("from kimia_infer.models.detokenizer import get_audio_detokenizer\n", "", 1)])


# --- tiny configs -----------------------------------------------------------

BASE = 200          # num_base_tokens: text ids 0..199
OFFSET = 256        # kimia_token_offset: audio token id = OFFSET + code
CODES = 64          # quantize_vocab_size
SPEC = dict(msg_end=2, user_msg_start=3, assistant_msg_start=4, media_begin=18, media_end=20,
            kimia_text_blank=23, kimia_text_eos=24, kimia_user_msg_start=27, kimia_assistant_msg_start=28,
            kimia_speech_ct_id=32, kimia_speech_ctd_id=33)
tok_ids = {k: BASE + v for k, v in SPEC.items()}
DELAY = 2
CODEBOOK_SCALE = 1.0

kimia_cfg = dict(vocab_size=OFFSET + CODES, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                 num_attention_heads=4, num_key_value_heads=2, rope_theta=10000.0, max_position_embeddings=256,
                 rms_norm_eps=1e-6, kimia_mimo_layers=2, kimia_mimo_audiodelaytokens=DELAY,
                 kimia_mimo_transformer_from_layer_index=1, kimia_audio_output_vocab=CODES,
                 kimia_text_output_vocab=OFFSET, num_audio_special_tokens=0, num_base_tokens=BASE,
                 kimia_token_offset=OFFSET, use_whisper_feature=True, kimia_adaptor_input_dim=4 * 32,
                 kimia_media_begin=tok_ids["media_begin"], kimia_media_end=tok_ids["media_end"],
                 pad_token_id=BASE + 55, tie_word_embeddings=False)
whisper_cfg = dict(num_mel_bins=128, d_model=32, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=64,
                   decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=64, vocab_size=64,
                   pad_token_id=0, bos_token_id=1, eos_token_id=1, decoder_start_token_id=2,
                   max_source_positions=1500, max_target_positions=8)
vq_cfg = dict(num_mel_bins=128, d_model=32, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=64,
              decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=64, vocab_size=64,
              pad_token_id=0, bos_token_id=1, eos_token_id=1, decoder_start_token_id=2,
              max_source_positions=1500, max_target_positions=8, encoder_causal_attention=False,
              encoder_causal_convolution=True, pooling_kernel_size=4, pooling_position=2, pooling_type="avg",
              quantize_causal_block_size=200, quantize_causal_encoder=False, quantize_encoder_only=True,
              quantize_position=2, quantize_vocab_size=CODES)


def reinit(m, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if name.endswith("bias"):
                p.copy_(0.05 * r)
            elif "norm" in name:
                p.copy_(1 + 0.1 * r)
            elif "codebook" in name:
                p.copy_(CODEBOOK_SCALE * r)
            elif "embed_positions" in name:
                p.copy_(0.5 * r)
            elif p.dim() == 1:
                p.copy_(r)
            else:
                p.copy_(r / math.sqrt(p[0].numel()))


torch.manual_seed(0)
kc = kcfg.KimiAudioConfig(**kimia_cfg)
kc.rope_theta = kimia_cfg["rope_theta"]
kc._attn_implementation = "eager"
alm = kmod.MoonshotKimiaForCausalLM(kc).float().eval()
reinit(alm, 1)

wc = WhisperConfig(**whisper_cfg)
wc._attn_implementation = "eager"
wenc = kwm.WhisperEncoder(wc).float().eval()  # WhisperModel(...).encoder
reinit(wenc, 2)
whisper = kw.WhisperEncoder.__new__(kw.WhisperEncoder)
torch.nn.Module.__init__(whisper)
whisper.speech_encoder, whisper.unfreeze_online_whisper_model, whisper.mel_batch_size = wenc, False, 20

vc = WhisperVQConfig(**vq_cfg)
vc._attn_implementation = "eager"
vq = WhisperVQEncoder(vc).float().eval()
reinit(vq, 3)
with torch.no_grad():
    vq.embed_positions2.weight.copy_(vq.embed_positions.weight[: vq.embed_positions2.weight.shape[0]])
glm = Glm4Tokenizer.__new__(Glm4Tokenizer)
torch.nn.Module.__init__(glm)
glm.whisper_model, glm.feature_extractor = vq, WhisperFeatureExtractor(feature_size=128)


class TextTok:
    """Stands in for the tiktoken tokenizer: one id per character."""
    pad_id = BASE + 55
    special_tokens = {}

    def encode(self, text, bos=False, eos=False):
        return [ord(c) % 190 + 3 for c in text]


tt = TextTok()
names = {"msg_end": "<|im_msg_end|>", "user_msg_start": "<|im_user_msg_start|>",
         "assistant_msg_start": "<|im_assistant_msg_start|>", "media_begin": "<|im_media_begin|>",
         "media_end": "<|im_media_end|>", "kimia_text_blank": "<|im_kimia_text_blank|>",
         "kimia_text_eos": "<|im_kimia_text_eos|>", "kimia_user_msg_start": "<|im_kimia_user_msg_start|>",
         "kimia_assistant_msg_start": "<|im_kimia_assistant_msg_start|>",
         "kimia_speech_ct_id": "<|im_kimia_speech_ct_id|>", "kimia_speech_ctd_id": "<|im_kimia_speech_ctd_id|>"}
tt.special_tokens = {names[k]: v for k, v in tok_ids.items()}

pm = KimiAPromptManager.__new__(KimiAPromptManager)
pm.audio_tokenizer, pm.whisper_model, pm.text_tokenizer = glm, whisper, tt
from kimia_infer.utils.special_tokens import instantiate_extra_tokens
pm.extra_tokens = instantiate_extra_tokens(tt)
pm.kimia_text_audiodelaytokens, pm.kimia_token_offset = DELAY, OFFSET

kimi = kapi.KimiAudio.__new__(kapi.KimiAudio)
kimi.alm, kimi.kimia_text_audiodelaytokens, kimi.kimia_token_offset = alm, DELAY, OFFSET
kimi.prompt_manager, kimi.detokenizer, kimi.extra_tokens = pm, None, pm.extra_tokens
kimi.eod_ids = [pm.extra_tokens.msg_end, pm.extra_tokens.media_end]


# The VQ argmin margins (second-best minus best distance), to see that the
# codes are not near ties.
vq_margins = []
_vq = glm_mw.vector_quantize


def _vq_logged(inputs, codebook):
    codes, idx, dist = _vq(inputs, codebook)
    top2 = dist.topk(2, dim=1, largest=False).values
    vq_margins.append(float((top2[:, 1] - top2[:, 0]).min()))
    return codes, idx, dist


glm_mw.vector_quantize = _vq_logged

# The same for the greedy picks of _generate_loop.
pick_margins = []


def _margin_logged(f):
    def g(self, scores, recent_tokens=None):
        top2 = scores.reshape(-1, scores.shape[-1])[-1].topk(2).values
        pick_margins.append(float(top2[0] - top2[1]))
        return f(self, scores, recent_tokens)
    return g


for _m in ("sample_text_logits", "sample_audio_logits"):
    setattr(kapi.KimiASampler, _m, _margin_logged(getattr(kapi.KimiASampler, _m)))

# --- run ---------------------------------------------------------------------

def c(t):
    return t.detach().float().contiguous().cpu()


save_file({k: c(v) for k, v in alm.state_dict().items()}, os.path.join(OUT, "lm.safetensors"))
save_file({"model.encoder." + k: c(v) for k, v in wenc.state_dict().items()}, os.path.join(OUT, "whisper.safetensors"))
save_file({"model.encoder." + k: c(v) for k, v in vq.state_dict().items()
           if not k.startswith("ema_")}, os.path.join(OUT, "vq.safetensors"))
for name, cfg in (("lm_config.json", kimia_cfg), ("whisper_config.json", whisper_cfg), ("vq_config.json", vq_cfg)):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)

wav, _ = read_wav(WAV)
ref = {}
with torch.no_grad():
    # Discrete tokens: the feature extractor's mel and the VQ ids.
    fe = glm.feature_extractor
    stride = 1 * 2 * 4 * fe.hop_length
    feats = fe([wav], sampling_rate=16000, return_attention_mask=True, return_tensors="pt",
               padding="longest", pad_to_multiple_of=stride)
    ref["vq_mel"] = c(feats["input_features"][0])
    ref["vq_mask"] = feats["attention_mask"][0].to(torch.int64)
    codes = glm.tokenize(speech=torch.tensor(wav)[None], sr=16000)[0]
    ref["vq_codes"] = codes.to(torch.int64)
    # Continuous features: the 30 s mel (first frames) and the stacked encoder output.
    mel = kw.log_mel_spectrogram(kw.pad_or_trim(torch.tensor(wav)))
    ref["whisper_mel_head"] = c(mel[:, :200])
    ref["whisper_feature"] = c(pm.extract_whisper_feat(torch.tensor(wav)[None])[0])
    print("codes", codes.tolist(), "min VQ margin %.4f" % min(vq_margins), "feature", tuple(ref["whisper_feature"].shape))

    cases = {
        "asr_text": ([{"role": "user", "message_type": "text", "content": "transcribe"},
                      {"role": "user", "message_type": "audio", "content": WAV}], "text", 12),
        "qa_both": ([{"role": "user", "message_type": "audio", "content": WAV}], "both", 10),
    }
    meta = {"tokens": tok_ids, "delay": DELAY, "offset": OFFSET, "text_prompt": "transcribe", "cases": {}}
    for name, (chats, otype, steps) in cases.items():
        hist = pm.get_prompt(chats, output_type=otype)
        a_ids, t_ids, cmask, _, _ = hist.to_tensor()
        out = alm(input_ids=a_ids, text_input_ids=t_ids, whisper_input_feature=hist.continuous_feature,
                  is_continuous_mask=cmask, position_ids=torch.arange(a_ids.shape[1])[None], return_dict=False)
        ref[name + "_audio_logits"] = c(out[0][0])
        ref[name + "_text_logits"] = c(out[1][0])
        audio_gen, text_gen = kimi._generate_loop(
            audio_input_ids=a_ids, text_input_ids=t_ids, max_new_tokens=steps, audio_top_k=5, audio_temperature=0.0,
            text_top_k=5, text_temperature=0.0, is_continuous_mask=cmask, continous_feature=hist.continuous_feature,
            output_type=otype)
        meta["cases"][name] = {"output": otype, "steps": steps, "audio_ids": a_ids[0].tolist(),
                               "text_ids": t_ids[0].tolist(), "continuous": cmask[0].int().tolist(),
                               "gen_audio": audio_gen, "gen_text": text_gen}
        print(name, "min pick margin %.4f" % min(pick_margins), "prompt", a_ids.shape[1], "text", text_gen, "audio", audio_gen)


# --- speech out: the flow-matching detokenizer and the BigVGAN vocoder -------

ddir = os.path.join(KIMI, "kimia_infer", "models", "detokenizer")
dpkg = package("kimia_infer.models.detokenizer", ddir)
load_source("kimia_infer.models.detokenizer.semantic_fm_prefix_streaming",
            os.path.join(ddir, "semantic_fm_prefix_streaming.py"),
            [("self.dtype = torch.bfloat16", "self.dtype = torch.float32", 1)])
dpkg.__file__ = os.path.join(ddir, "__init__.py")
_src = open(dpkg.__file__, encoding="utf-8").read()
assert _src.count("self.dtype = torch.bfloat16") == 1
exec(compile(_src.replace("self.dtype = torch.bfloat16", "self.dtype = torch.float32"), dpkg.__file__, "exec"), dpkg.__dict__)
from kimia_infer.models.detokenizer.flow_matching.model import DiTPrefix
from kimia_infer.models.detokenizer.flow_matching.scheduler import StreamingFlowMatchingScheduler
from kimia_infer.models.detokenizer.semantic_fm_prefix_streaming import StreamingSemanticFMWrapper
from kimia_infer.models.detokenizer.bigvgan_wrapper import BigVGANWrapper
from kimia_infer.models.detokenizer.vocoder.bigvgan import BigVGAN
from kimia_infer.models.detokenizer.vocoder.utils import AttrDict
import yaml


def _euler(self, ode_wrapper, time_steps, xt, verbose=False, x0=None):
    """torchdyn's NeuralODE(solver="euler") on the time_steps grid."""
    for k in range(len(time_steps) - 1):
        xt = xt + (time_steps[k + 1] - time_steps[k]) * ode_wrapper(time_steps[k], xt)
    return xt


StreamingFlowMatchingScheduler.sample_by_neuralode = _euler

MAX_KV = 200  # the release uses 900; smaller here so that the cache is trimmed
dit_cfg = dict(input_size=80, semantic_vocab_size=CODES, hidden_size=64, depth=2, num_heads=4, mlp_ratio=2.0,
               ffn_type="vanilla_mlp", ffn_gated_glu=False, ffn_act_layer="gleu_tanh", ffn_conv_kernel_size=5,
               use_rope=True, position_embedding_type="skip", max_seq_len=4096,
               rope_params={"max_position_embeddings": 4096, "rope_base": 10000.0, "rope_interpolation_factor": 1.0})
detok_cfg = {"model": {"dit": dit_cfg}, "normalize_mel": True, "mel_mean": -4.479605, "mel_std": 3.4584913}
voc_cfg = {"resblock": "1", "upsample_rates": [8, 6, 10], "upsample_kernel_sizes": [16, 12, 20],
           "upsample_initial_channel": 16, "resblock_kernel_sizes": [3, 7], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
           "use_tanh_at_final": False, "use_bias_at_final": False, "activation": "snakebeta", "snake_logscale": True,
           "num_mels": 80, "n_fft": 1024, "hop_size": 480, "win_size": 1024, "sampling_rate": 24000, "fmin": 0, "fmax": None}
d = dit_cfg
dit = DiTPrefix(input_size=d["input_size"], semantic_vocab_size=d["semantic_vocab_size"] + 1, hidden_size=d["hidden_size"],
                depth=d["depth"], num_heads=d["num_heads"], mlp_ratio=d["mlp_ratio"], ffn_type=d["ffn_type"],
                ffn_gated_glu=d["ffn_gated_glu"], ffn_act_layer=d["ffn_act_layer"],
                ffn_conv_kernel_size=d["ffn_conv_kernel_size"], use_rope=d["use_rope"], rope_params=d["rope_params"],
                position_embedding_type=d["position_embedding_type"], max_seq_len=d["max_seq_len"],
                output_size=d["input_size"], prompt_cfg_dropout=0).float().eval()
reinit(dit, 4)
voc = BigVGAN(AttrDict(dict(voc_cfg)), False).float().eval()  # the torch Activation1d (the release fuses it in CUDA)
reinit(voc, 5)
with torch.no_grad():
    voc.conv_post.weight_g.mul_(0.2)  # keep most samples inside the final clamp
fm = StreamingSemanticFMWrapper(speech_model=dit, max_kv_cache_tokens=MAX_KV, max_prompt_chunk=10, use_cfg=False,
                                cfg_token_id=CODES, normalize_mel=True, mel_mean=detok_cfg["mel_mean"],
                                mel_std=detok_cfg["mel_std"], device="cpu")
kimi.detokenizer = dpkg.PrefixStreamingFlowMatchingDetokenizer(BigVGANWrapper(voc, "cpu", AttrDict(dict(voc_cfg))), fm,
                                                               look_ahead_tokens=12)

save_file({"speech_model." + k: c(v) for k, v in dit.state_dict().items()}, os.path.join(OUT, "detok.safetensors"))
save_file({k: c(v) for k, v in voc.state_dict().items()}, os.path.join(OUT, "vocoder.safetensors"))
with open(os.path.join(OUT, "detok_config.yaml"), "w", encoding="utf-8") as f:
    yaml.safe_dump(detok_cfg, f)
with open(os.path.join(OUT, "vocoder_config.json"), "w", encoding="utf-8") as f:
    json.dump(voc_cfg, f, indent=1)

g = torch.Generator().manual_seed(6)
speech = torch.randint(0, CODES, (1, 105), generator=g)  # chunks of 30, 30, 30 and 15 tokens
noises, mels = [], []
_randn, _infer = torch.randn, fm.infer_chunk


def _randn_logged(*a, **k):
    x = _randn(*a, **k)
    noises.append(x.clone())
    return x


def _infer_logged(*a, **k):
    m = _infer(*a, **k)
    mels.append(m.clone())
    return m


torch.manual_seed(7)
torch.randn, fm.infer_chunk = _randn_logged, _infer_logged
with torch.no_grad():
    speech_wav = kimi.detokenize_audio(speech)
    torch.randn, fm.infer_chunk = _randn, _infer
    ref["voc_wav0"] = c(voc(mels[0].T[None])[0, 0])
ref["detok_codes"] = speech[0].to(torch.int64)
ref["detok_wav"] = c(speech_wav[0])
for i, (n, m) in enumerate(zip(noises, mels)):
    ref[f"detok_noise{i}"] = c(n)
    ref[f"detok_mel{i}"] = c(m)
meta["detok"] = {"chunks": len(noises), "max_kv_tokens": MAX_KV, "look_ahead": 12, "ode_steps": 30, "upsample": 4,
                 "chunk": 30}
print("detok", [tuple(n.shape) for n in noises], [tuple(m.shape) for m in mels], "wav", tuple(speech_wav.shape),
      "absmean %.4f" % float(speech_wav.abs().mean()))

save_file(ref, os.path.join(OUT, "ref.safetensors"))
with open(os.path.join(OUT, "cases.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=1)
