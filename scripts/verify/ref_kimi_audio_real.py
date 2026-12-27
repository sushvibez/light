#!/usr/bin/env python3
"""Real-weight Kimi-Audio reference for models/kimi_audio_real_test.go:
Kimi-Audio's own code (github.com/MoonshotAI/Kimi-Audio, with its
GLM-4-Voice submodule) on moonshotai/Kimi-Audio-7B-Instruct and
THUDM/glm-4-voice-tokenizer, on a GPU.

    python -I scripts/verify/ref_kimi_audio_real.py <out_dir> <Kimi-Audio checkout> <model dir> <glm-4-voice-tokenizer dir>

Clips: the repo's test_audios/asr_example.wav and qa_example.wav (16 kHz),
and with LONG_CLIP=<16 kHz wav> a clip over 30 s ("long": several Whisper
and tokenizer segments).
Cases, as the repo's infer.py but greedy in both streams:
  asr_text    the README's transcription instruction + asr_example.wav,
              output "text"
  qa_both     qa_example.wav alone, output "both" (text and audio tokens)
  multi_turn  qa_example.wav; an assistant turn spoken ("audio-text":
              asr_example.wav's tokens with its transcript); a user text
              turn; output "both"
  long_text   (LONG_CLIP) the instruction + the long clip, output "text"
Each case's messages are in ref.json (role, type, clip, text and its ids).

Stages saved (ref.safetensors, ref.json):
  per clip  <clip>.wav (the 16 kHz samples librosa.load gives); per
            30-second segment s (as both tokenizers cut the audio)
            <clip>.vq_mel.<s> (the GLM-4-Voice feature extractor on the
            segment alone) and <clip>.whisper_mel.<s> (128 x 3000);
            <clip>.vq_codes from Glm4Tokenizer.tokenize on the whole clip
            (F32, its segments batched as the release does, with each
            code's VQ margin), <clip>.feat_f32 (Kimi's Whisper encoder in
            F32, all segments) and <clip>.feat_bf16 (in BF16, as the release
            runs it; these go into the decoder)
  per case  the prompt ids (both streams, the continuous mask), the
            prefill's last 8 rows of text and audio logits, then
            KimiAudio._generate_loop greedy with the decoder in BF16 (as the
            release runs it): each step's text and audio logits
            (.step_text / .step_audio), the tokens fed back, the returned
            text and audio tokens and the top-2 margin of each pick; the
            same in F32 (<case>.f32.*, meta "f32"), and one F32 forward over
            the BF16 run's prompt and fed-back tokens (<case>.f32tf.*), to
            measure BF16 logits against F32 on the same inputs
  detok     the DiT (F32, and BF16 for comparison) on one teacher-forced
            input (noise, the first 30 codes of asr_example upsampled 4x,
            t = 500, positions from 0), then KimiAudio.detokenize_audio on
            asr_example's codes in F32 with each chunk's starting noise and
            mel logged, the vocoder on the first mel and the speech
            (skipped with SKIP_DETOK=1: then the detokenizer's 19 GB
            checkpoint is not needed)

Shims, so that no CUDA extension needs building: flash_attn (also the
varlen form) is scaled_dot_product_attention in the input dtype (the mask
aligned to the bottom right, as flash-attn does); torchdyn's Euler
NeuralODE is the same Euler loop on the time grid; the vocoder is BigVGAN
with the torch Activation1d (the release fuses it in a CUDA kernel);
torchaudio is a stub when it is not installed (16 kHz clips need no
resampling). The models are built from the release's classes and their
checkpoints loaded strictly by their names (the decoder's stored rotary
inv_freq buffers skipped, as from_pretrained does; mmap for the 19 GB
detokenizer checkpoint, of which only speech_model.* is read). For the
F32 runs the BF16 casts of whisper.py and the detokenizer are switched to
the encoder's / F32 dtype; the F32 decoder is the BF16 one widened, its
rotary tables rebuilt in F32 and the F32 -> F16 casts in front of flash
attention removed; TF32 is off. Transformers 5 needs two edits: the
unused position_ids argument of apply_rotary_pos_emb, and the text
tokenizer (TikTokenTokenizer) built as a plain class.
"""
import copy
import glob
import json
import os
import subprocess
import sys
import time
import types

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # BF16 -> F32 in place

import numpy as np
import torch
import torch.nn.functional as F
import transformers
import transformers.utils as tu
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import WhisperConfig

OUT, KIMI, MODEL, GLM = sys.argv[1:5]
LONG_CLIP = os.environ.get("LONG_CLIP")
SKIP_DETOK = os.environ.get("SKIP_DETOK") == "1"
os.makedirs(OUT, exist_ok=True)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
t_start = time.time()


# --- shims -------------------------------------------------------------------

def _flash(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
    """flash_attn_func: (B, T, H, hd), grouped keys and values."""
    q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
    H, KH = q.shape[1], k.shape[1]
    if KH != H:
        k = k.repeat_interleave(H // KH, 1)
        v = v.repeat_interleave(H // KH, 1)
    mask = None
    if causal:
        Tq, Tk = q.shape[2], k.shape[2]
        mask = torch.arange(Tk, device=q.device)[None, :] <= (torch.arange(Tq, device=q.device)[:, None] + (Tk - Tq))
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=softmax_scale)
    return o.transpose(1, 2)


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

try:
    import torchaudio  # noqa: F401
except Exception:  # noqa: BLE001
    ta = types.ModuleType("torchaudio")
    ta.transforms = types.SimpleNamespace(Resample=_unsupported)
    ta.load = _unsupported
    sys.modules["torchaudio"] = ta

import librosa  # noqa: E402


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


def c(t):
    return t.detach().float().contiguous().cpu()


# --- Kimi-Audio modules -----------------------------------------------------

tu.is_flash_attn_2_available = lambda: True
package("kimia_hf", MODEL)
kcfg = load_source("kimia_hf.configuration_moonshot_kimia", os.path.join(MODEL, "configuration_moonshot_kimia.py"))
kmod = load_source("kimia_hf.modeling_moonshot_kimia", os.path.join(MODEL, "modeling_moonshot_kimia.py"),
                   [("query_states, key_states, cos, sin, position_ids\n", "query_states, key_states, cos, sin\n", 1),
                    # the F32 -> F16 casts in front of flash attention (it has no F32); BF16 never takes them
                    ("if input_dtype == torch.float32:", "if False:", 2)])
tu.is_flash_attn_2_available = lambda: False  # GLM-4-Voice then keeps to its eager attention

K = os.path.join(KIMI, "kimia_infer")
package("kimia_infer", K)
package("kimia_infer.models", os.path.join(K, "models"))
package("kimia_infer.models.tokenizer", os.path.join(K, "models", "tokenizer"))
package("kimia_infer.models.tokenizer.glm4", os.path.join(K, "models", "tokenizer", "glm4"))
package("kimia_infer.models.tokenizer.whisper_Lv3", os.path.join(K, "models", "tokenizer", "whisper_Lv3"))
package("kimia_infer.api", os.path.join(K, "api"))
package("kimia_infer.utils", os.path.join(K, "utils"))
wdir = os.path.join(K, "models", "tokenizer", "whisper_Lv3")
kwm = load_source("kimia_infer.models.tokenizer.whisper_Lv3.modeling_whisper", os.path.join(wdir, "modeling_whisper.py"))
kw = load_source("kimia_infer.models.tokenizer.whisper_Lv3.whisper", os.path.join(wdir, "whisper.py"),
                 [(".to(torch.bfloat16)", ".to(next(self.speech_encoder.parameters()).dtype)", 2)])
from kimia_infer.models.tokenizer.glm4.speech_tokenizer.configuration_whisper import WhisperVQConfig  # noqa: E402
from kimia_infer.models.tokenizer.glm4.speech_tokenizer import modeling_whisper as glm_mw  # noqa: E402
from kimia_infer.models.tokenizer.glm4.speech_tokenizer.modeling_whisper import WhisperVQEncoder  # noqa: E402
from kimia_infer.models.tokenizer.glm4_tokenizer import Glm4Tokenizer  # noqa: E402
from kimia_infer.api.prompt_manager import KimiAPromptManager  # noqa: E402
from kimia_infer.utils.special_tokens import instantiate_extra_tokens  # noqa: E402
from transformers import WhisperFeatureExtractor  # noqa: E402

kapi = load_source("kimia_infer.api.kimia", os.path.join(K, "api", "kimia.py"),
                   [("from kimia_infer.models.detokenizer import get_audio_detokenizer\n", "", 1)])


def git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


# --- the models --------------------------------------------------------------

t0 = time.time()
cfg_json = json.load(open(os.path.join(MODEL, "config.json"), encoding="utf-8"))
kc = kcfg.KimiAudioConfig(**cfg_json)
kc.rope_theta = cfg_json["rope_theta"]
kc._attn_implementation = "eager"
torch.set_default_dtype(torch.bfloat16)  # as from_pretrained(torch_dtype=torch.bfloat16)
with torch.device(dev):
    alm = kmod.MoonshotKimiaForCausalLM(kc)
torch.set_default_dtype(torch.float32)
sd = alm.state_dict()
missing, unexpected = set(sd), []
with torch.no_grad():
    for f in sorted(glob.glob(os.path.join(MODEL, "model-*.safetensors"))):
        with safe_open(f, "pt", device=dev) as g:
            for k in g.keys():
                if k not in sd:
                    if not k.endswith("rotary_emb.inv_freq"):  # a buffer the model computes (not loaded by from_pretrained)
                        unexpected.append(k)
                    continue
                sd[k].copy_(g.get_tensor(k))
                missing.discard(k)
assert not missing and not unexpected, (sorted(missing)[:8], unexpected[:8])
alm.eval()
print(f"decoder loaded in {time.time() - t0:.0f} s, {sum(p.numel() for p in alm.parameters()) / 1e9:.2f} B params", flush=True)

# Kimi's Whisper encoder (WhisperModel.from_pretrained(...).encoder), F32 first.
wpath = os.path.join(MODEL, "whisper-large-v3")
wc = WhisperConfig.from_pretrained(wpath)
wc._attn_implementation = "eager"
wenc = kwm.WhisperEncoder(wc)
wsd = {}
with safe_open(os.path.join(wpath, "model.safetensors"), "pt") as g:
    for k in g.keys():
        if k.startswith("model.encoder."):
            wsd[k[len("model.encoder."):]] = g.get_tensor(k).float()
wenc.load_state_dict(wsd, strict=True)
wenc = wenc.to(dev).eval()
whisper = kw.WhisperEncoder.__new__(kw.WhisperEncoder)
torch.nn.Module.__init__(whisper)
whisper.speech_encoder, whisper.unfreeze_online_whisper_model, whisper.mel_batch_size = wenc, False, 20

# The GLM-4-Voice tokenizer (Glm4Tokenizer: WhisperVQEncoder.from_pretrained,
# F32; the checkpoint holds the encoder's 16 quantizing layers by their names).
vc = WhisperVQConfig.from_pretrained(GLM)
vc._attn_implementation = "eager"
vq = WhisperVQEncoder(vc)
vsd = {}
for path in glob.glob(os.path.join(GLM, "model*.safetensors")):
    with safe_open(path, "pt") as g:
        for k in g.keys():
            vsd[k] = g.get_tensor(k)
vq.load_state_dict(vsd, strict=True)
vq = vq.eval().to(dev)
glm = Glm4Tokenizer.__new__(Glm4Tokenizer)
torch.nn.Module.__init__(glm)
glm.whisper_model, glm.feature_extractor = vq, WhisperFeatureExtractor.from_pretrained(GLM)

# The text tokenizer: tokenization_kimia.TikTokenTokenizer. Transformers 5's
# PreTrainedTokenizer no longer accepts it; its __init__ never calls the base
# class, so it is built as a plain class.
tkm = load_source("kimia_hf.tokenization_kimia", os.path.join(MODEL, "tokenization_kimia.py"),
                  [("class TikTokenTokenizer(PreTrainedTokenizer):", "class TikTokenTokenizer:", 1)])
text_tok = tkm.TikTokenTokenizer(os.path.join(MODEL, "tiktoken.model"))

pm = KimiAPromptManager.__new__(KimiAPromptManager)
pm.audio_tokenizer, pm.whisper_model, pm.text_tokenizer = glm, whisper, text_tok
pm.extra_tokens = instantiate_extra_tokens(text_tok)
pm.kimia_text_audiodelaytokens, pm.kimia_token_offset = kc.kimia_mimo_audiodelaytokens, kc.kimia_token_offset

kimi = kapi.KimiAudio.__new__(kapi.KimiAudio)
kimi.alm, kimi.kimia_text_audiodelaytokens, kimi.kimia_token_offset = alm, kc.kimia_mimo_audiodelaytokens, kc.kimia_token_offset
kimi.prompt_manager, kimi.detokenizer, kimi.extra_tokens = pm, None, pm.extra_tokens
kimi.eod_ids = [pm.extra_tokens.msg_end, pm.extra_tokens.media_end]
load_s = time.time() - t0

# Each code's VQ margin (second-best minus best distance).
vq_margins = []
_vq = glm_mw.vector_quantize


def _vq_logged(inputs, codebook):
    codes, idx, dist = _vq(inputs, codebook)
    top2 = dist.topk(2, dim=1, largest=False).values
    vq_margins.append((top2[:, 1] - top2[:, 0]).float().cpu())
    return codes, idx, dist


glm_mw.vector_quantize = _vq_logged

# --- audio in ----------------------------------------------------------------

CLIPS = {"asr": os.path.join(KIMI, "test_audios", "asr_example.wav"),
         "qa": os.path.join(KIMI, "test_audios", "qa_example.wav")}
if LONG_CLIP:
    CLIPS["long"] = LONG_CLIP
INSTRUCTION = "请将音频内容转换为文字。"  # infer.py's transcription instruction
ASR_TRANSCRIPT = "这并不是告别，这是一个篇章的结束，也是新篇章的开始。"  # asr_example.wav, spoken by the assistant
FOLLOW_UP = "请把你刚才说的话翻译成英文。"
SEG = 30 * 16000  # both tokenizers cut the audio into 30-second segments
ref = {}
meta = {"model": "kimi_audio", "repo": "moonshotai/Kimi-Audio-7B-Instruct", "kimi_audio_commit": git_head(KIMI),
        "torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
        "decoder_dtype": "bfloat16", "instruction": INSTRUCTION,
        "instruction_ids": text_tok.encode(INSTRUCTION, bos=False, eos=False),
        "texts": {s: text_tok.encode(s, bos=False, eos=False) for s in (INSTRUCTION, ASR_TRANSCRIPT, FOLLOW_UP)},
        "tokens": {k: int(v) for k, v in vars(pm.extra_tokens).items()}, "clips": {}, "cases": {}}

with torch.no_grad():
    for name, path in CLIPS.items():
        wav = librosa.load(path, sr=16000)[0]
        ref[name + ".wav"] = torch.from_numpy(np.ascontiguousarray(wav)).float()
        fe = glm.feature_extractor
        stride = 1 * 2 * vc.pooling_kernel_size * fe.hop_length
        segs = [wav[s:s + SEG] for s in range(0, len(wav), SEG)]
        for s, seg in enumerate(segs):
            feats = fe([seg], sampling_rate=16000, return_attention_mask=True, return_tensors="pt", padding="longest",
                       pad_to_multiple_of=stride)
            ref[f"{name}.vq_mel.{s}"] = c(feats["input_features"][0])
            ref[f"{name}.whisper_mel.{s}"] = c(kw.log_mel_spectrogram(kw.pad_or_trim(torch.tensor(seg))))
        vq_margins.clear()
        codes = glm.tokenize(audio_path=path)[0]
        ref[name + ".vq_codes"] = codes.to(torch.int64).cpu()
        # One batch: (segments x padded tokens) distances, row-major; keep the
        # rows of each segment's own tokens.
        allm = torch.cat(vq_margins).reshape(len(segs), -1)
        per = [(len(seg) - 1) // stride + 1 for seg in segs]
        marg = torch.cat([allm[i, :n] for i, n in enumerate(per)])
        assert marg.numel() == codes.numel(), (marg.numel(), codes.numel())
        ref[name + ".vq_margin"] = marg.contiguous()
        ref[name + ".feat_f32"] = c(pm.extract_whisper_feat(path)[0])
        meta["clips"][name] = {"path": os.path.basename(path), "samples": int(len(wav)), "segments": len(segs),
                               "codes": int(codes.numel()), "min_vq_margin": float(marg.min())}
        print(f"{name}: {len(wav)} samples in {len(segs)} segments, {codes.numel()} codes (min VQ margin "
              f"{float(marg.min()):.4g}), feature {tuple(ref[name + '.feat_f32'].shape)}", flush=True)

    whisper.bfloat16()  # the release's Whisper dtype from here on
    for name, path in CLIPS.items():
        ref[name + ".feat_bf16"] = c(pm.extract_whisper_feat(path)[0])

    # The decoder as KimiAudio.generate builds and runs it: BF16 (the release),
    # then the same weights in F32.
    calls = []
    _fwd = alm.forward

    def _fwd_logged(*a, **k):
        r = _fwd(*a, **k)
        calls.append({"audio": k["input_ids"].reshape(-1).tolist(), "text": k["text_input_ids"].reshape(-1).tolist(),
                      "audio_logits": c(r[0][0, -1]), "text_logits": c(r[1][0, -1])})
        return r

    def msg(role, kind, clip=None, text=None):
        content = {"text": text, "audio": CLIPS.get(clip), "audio-text": (CLIPS.get(clip), text)}[kind]
        return {"role": role, "message_type": kind, "content": content}, {
            "role": role, "type": kind, "clip": clip, "text": text,
            "text_ids": text_tok.encode(text, bos=False, eos=False) if text else None}

    CASES = {
        "asr_text": ([msg("user", "text", text=INSTRUCTION), msg("user", "audio", "asr")], "text", 64),
        "qa_both": ([msg("user", "audio", "qa")], "both", 48),
        "multi_turn": ([msg("user", "audio", "qa"), msg("assistant", "audio-text", "asr", ASR_TRANSCRIPT),
                        msg("user", "text", text=FOLLOW_UP)], "both", 48),
    }
    if LONG_CLIP:
        CASES["long_text"] = ([msg("user", "text", text=INSTRUCTION), msg("user", "audio", "long")], "text", 320)
    DESCR = {name: [d for _, d in pairs] for name, (pairs, _, _) in CASES.items()}
    CASES = {name: ([m for m, _ in pairs], otype, steps) for name, (pairs, otype, steps) in CASES.items()}
    prompts = {}
    for name, (chats, otype, steps) in CASES.items():
        hist = pm.get_prompt(chats, output_type=otype)
        a_ids, t_ids, cmask, _, _ = hist.to_tensor()
        prompts[name] = (a_ids.to(dev), t_ids.to(dev), cmask.to(dev), [f.to(dev) for f in hist.continuous_feature])

    def run_decoder(tag, fdtype):
        """Prefill and greedy _generate_loop per case; keys <case><tag>.*"""
        for name, (chats, otype, steps) in CASES.items():
            a_ids, t_ids, cmask, feats = prompts[name]
            feats = [f.to(fdtype) for f in feats]
            T = a_ids.shape[1]
            out = alm(input_ids=a_ids, text_input_ids=t_ids, whisper_input_feature=feats, is_continuous_mask=cmask,
                      position_ids=torch.arange(T, device=dev)[None], return_dict=False)
            ref[name + tag + ".prefill_audio"] = c(out[0][0, -8:])
            ref[name + tag + ".prefill_text"] = c(out[1][0, -8:])
            del out
            calls.clear()
            alm.forward = _fwd_logged
            torch.cuda.synchronize()
            t1 = time.time()
            audio_gen, text_gen = kimi._generate_loop(
                audio_input_ids=a_ids, text_input_ids=t_ids, max_new_tokens=steps, audio_top_k=5,
                audio_temperature=0.0, text_top_k=5, text_temperature=0.0, is_continuous_mask=cmask,
                continous_feature=feats, output_type=otype)
            torch.cuda.synchronize()
            gen_s = time.time() - t1
            alm.forward = _fwd
            ref[name + tag + ".step_text"] = torch.stack([x["text_logits"] for x in calls])
            ref[name + tag + ".step_audio"] = torch.stack([x["audio_logits"] for x in calls])
            tm = [float(v[0] - v[1]) for v in ref[name + tag + ".step_text"].topk(2, dim=-1).values]
            am = [float(v[0] - v[1]) for v in ref[name + tag + ".step_audio"].topk(2, dim=-1).values]
            text_ids = [i for i in text_gen if i < kc.kimia_token_offset]
            run = {"fed_audio": [x["audio"][0] for x in calls[1:]], "fed_text": [x["text"][0] for x in calls[1:]],
                   "gen_audio": audio_gen, "gen_text": text_gen, "text": kimi.detokenize_text(text_ids),
                   "text_margins": tm, "audio_margins": am, "generate_s": gen_s}
            if tag == "":
                meta["cases"][name] = {"output": otype, "steps": steps, "audio_ids": a_ids[0].tolist(),
                                       "text_ids": t_ids[0].tolist(), "continuous": cmask[0].int().tolist(),
                                       "messages": DESCR[name], **run}
            else:
                meta["cases"][name][tag.strip(".")] = run
            print(f"{name}{tag}: prompt {T}, {len(calls)} steps in {gen_s:.1f} s, min margins text {min(tm):.3g} "
                  f"audio {min(am):.3g}: {run['text']!r}; {len(audio_gen)} audio tokens", flush=True)

    run_decoder("", torch.bfloat16)
    meta["peak_gib_decoder"] = torch.cuda.max_memory_allocated() / 2**30

    # F32: the weights widened, the rotary tables rebuilt in F32 (they were
    # BF16, built under the BF16 default dtype as from_pretrained does).
    del sd
    whisper.cpu()
    vq.cpu()
    torch.cuda.empty_cache()
    alm.float()
    for mod in alm.modules():
        if isinstance(mod, kmod.RotaryEmbedding):
            mod._set_cos_sin_cache(seq_len=mod.max_seq_len_cached, device=mod.inv_freq.device, dtype=torch.float32)
    # One F32 forward over each BF16 run's prompt and fed-back tokens, so that
    # the BF16 logits (the release's and Light's) can be measured against F32
    # on the same inputs.
    for name in CASES:
        a_ids, t_ids, cmask, feats = prompts[name]
        m = meta["cases"][name]
        P, G = a_ids.shape[1], len(m["fed_audio"]) + 1
        sa = torch.cat([a_ids, torch.tensor([m["fed_audio"]], device=dev)], 1)
        st = torch.cat([t_ids, torch.tensor([m["fed_text"]], device=dev)], 1)
        sc = torch.cat([cmask, torch.zeros(1, G - 1, dtype=cmask.dtype, device=dev)], 1)
        out = alm(input_ids=sa, text_input_ids=st, whisper_input_feature=[f.float() for f in feats],
                  is_continuous_mask=sc, position_ids=torch.arange(sa.shape[1], device=dev)[None], return_dict=False)
        ref[name + ".f32tf.prefill_audio"] = c(out[0][0, P - 8:P])
        ref[name + ".f32tf.prefill_text"] = c(out[1][0, P - 8:P])
        ref[name + ".f32tf.step_audio"] = c(out[0][0, P - 1:P - 1 + G])
        ref[name + ".f32tf.step_text"] = c(out[1][0, P - 1:P - 1 + G])
        del out
        for k in ("text", "audio"):
            w, g = ref[name + ".f32tf.step_" + k], ref[name + ".step_" + k]
            m["bf16_vs_f32_step_" + k] = float((g - w).norm() / w.norm())
        print(f"{name}: the release's BF16 step logits vs F32 on the same tokens: relative RMS text "
              f"{m['bf16_vs_f32_step_text']:.3g}, audio {m['bf16_vs_f32_step_audio']:.3g}", flush=True)
    run_decoder(".f32", torch.float32)
    meta["peak_gib_decoder_f32"] = torch.cuda.max_memory_allocated() / 2**30

del kimi.alm, alm, calls, _fwd
torch.cuda.empty_cache()
if SKIP_DETOK:
    meta["load_s"], meta["total_s"] = load_s, time.time() - t_start
    meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    save_file(ref, os.path.join(OUT, "ref.safetensors"))
    json.dump(meta, open(os.path.join(OUT, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", OUT, f"in {time.time() - t_start:.0f} s (no detokenizer)")
    sys.exit(0)

# --- speech out: the flow-matching detokenizer and the vocoder, F32 ----------

ddir = os.path.join(K, "models", "detokenizer")
dpkg = package("kimia_infer.models.detokenizer", ddir)
load_source("kimia_infer.models.detokenizer.semantic_fm_prefix_streaming",
            os.path.join(ddir, "semantic_fm_prefix_streaming.py"),
            [("self.dtype = torch.bfloat16", "self.dtype = torch.float32", 1)])
dpkg.__file__ = os.path.join(ddir, "__init__.py")
_src = open(dpkg.__file__, encoding="utf-8").read()
assert _src.count("self.dtype = torch.bfloat16") == 1
exec(compile(_src.replace("self.dtype = torch.bfloat16", "self.dtype = torch.float32"), dpkg.__file__, "exec"), dpkg.__dict__)
from kimia_infer.models.detokenizer.flow_matching.ode_wrapper import StreamingODEWrapperForPrefix  # noqa: E402
from kimia_infer.models.detokenizer.flow_matching.scheduler import StreamingFlowMatchingScheduler  # noqa: E402
from kimia_infer.models.detokenizer.semantic_fm_prefix_streaming import StreamingSemanticFMWrapper  # noqa: E402
from kimia_infer.models.detokenizer.bigvgan_wrapper import BigVGANWrapper  # noqa: E402
from kimia_infer.models.detokenizer.vocoder.bigvgan import BigVGAN  # noqa: E402
from kimia_infer.models.detokenizer.vocoder.utils import AttrDict, load_checkpoint  # noqa: E402


def _euler(self, ode_wrapper, time_steps, xt, verbose=False, x0=None):
    """torchdyn's NeuralODE(solver="euler") on the time_steps grid."""
    for k in range(len(time_steps) - 1):
        xt = xt + (time_steps[k + 1] - time_steps[k]) * ode_wrapper(time_steps[k], xt)
    return xt


StreamingFlowMatchingScheduler.sample_by_neuralode = _euler

t0 = time.time()
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "mmap": True})  # the 19 GB checkpoint: read speech_model.* only
fm = StreamingSemanticFMWrapper.from_pretrained(os.path.join(MODEL, "audio_detokenizer", "config.yaml"),
                                                os.path.join(MODEL, "audio_detokenizer", "model.pt"), dev,
                                                max_prompt_chunk=10, max_kv_cache_tokens=900, use_cfg=False)
torch.load = _load
h = AttrDict(json.load(open(os.path.join(MODEL, "vocoder", "config.json"), encoding="utf-8")))
voc = BigVGAN(h, False)
voc.load_state_dict(load_checkpoint(os.path.join(MODEL, "vocoder", "model.pt"), "cpu")["generator"])
voc = voc.to(dev).eval()
detok_load_s = time.time() - t0
dit = fm.speech_model
cfg_token = fm.ode_wrapper.cfg_token_id
print(f"detokenizer loaded in {detok_load_s:.0f} s, DiT {sum(p.numel() for p in dit.parameters()) / 1e9:.2f} B params "
      f"({next(dit.parameters()).dtype})", flush=True)

codes = ref["asr.vq_codes"]
with torch.no_grad():
    # One teacher-forced DiT forward: the first chunk's 30 codes (120 frames).
    g = torch.Generator().manual_seed(11)
    cond = codes[:30].repeat_interleave(4)
    x_tf = torch.randn(1, cond.numel(), 80, generator=g)

    def dit_forward(net, dtype):
        w = StreamingODEWrapperForPrefix(net=net, x_mask=None, x_cond=None, use_cfg=False, cfg_token_id=cfg_token)
        w.set_conditions(x_mask=torch.zeros(1, cond.numel(), device=dev).bool(), x_cond=cond[None].to(dev),
                         start_position_id=0, cache={"previous_seqlen": 0})
        return c(w(torch.tensor([0.5], device=dev), x_tf.to(dev).to(dtype))[0])

    ref["dit.x"], ref["dit.codes"] = x_tf[0].contiguous(), cond.contiguous()
    ref["dit.v_f32"] = dit_forward(dit, torch.float32)
    dit_bf = copy.deepcopy(dit).to(torch.bfloat16)
    ref["dit.v_bf16"] = dit_forward(dit_bf, torch.bfloat16)
    del dit_bf
    torch.cuda.empty_cache()
    v32, v16 = ref["dit.v_f32"], ref["dit.v_bf16"]
    meta["dit_bf16_vs_f32_rel_rms"] = float((v16 - v32).norm() / v32.norm())
    print(f"DiT teacher-forced: BF16 vs F32 relative RMS {meta['dit_bf16_vs_f32_rel_rms']:.3g}", flush=True)

    # KimiAudio.detokenize_audio in F32, the chunks' noise and mels logged.
    kimi.detokenizer = dpkg.PrefixStreamingFlowMatchingDetokenizer(BigVGANWrapper(voc, dev, h), fm, look_ahead_tokens=12)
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
    torch.cuda.synchronize()
    t1 = time.time()
    try:
        speech = kimi.detokenize_audio(codes[None])
    finally:
        torch.randn, fm.infer_chunk = _randn, _infer
    torch.cuda.synchronize()
    detok_s = time.time() - t1
    ref["voc_wav0"] = c(voc(mels[0].T[None].to(dev))[0, 0])
ref["detok_codes"] = codes.clone()
ref["detok_wav"] = c(speech[0])
for i, (n, m) in enumerate(zip(noises, mels)):
    ref[f"detok_noise{i}"] = c(n)
    ref[f"detok_mel{i}"] = c(m)
meta["detok"] = {"chunks": len(noises), "max_kv_tokens": 900, "look_ahead": 12, "ode_steps": 30, "upsample": 4,
                 "chunk": 30, "dit_t": 500, "seconds": detok_s, "load_s": detok_load_s}
meta["load_s"], meta["total_s"] = load_s, time.time() - t_start
meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
print("detok", [tuple(n.shape) for n in noises], "wav", tuple(speech.shape), f"in {detok_s:.1f} s", flush=True)

save_file(ref, os.path.join(OUT, "ref.safetensors"))
json.dump(meta, open(os.path.join(OUT, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
try:
    import soundfile
    soundfile.write(os.path.join(OUT, "detok.wav"), ref["detok_wav"].numpy(), 24000)
except Exception as e:  # noqa: BLE001
    print("no detok.wav:", e)
print("wrote", OUT, f"in {time.time() - t_start:.0f} s")
