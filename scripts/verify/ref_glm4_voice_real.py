#!/usr/bin/env python3
"""Real-weight GLM-4-Voice reference for models/glm4_voice_real_test.go and
cli/glm4_voice_real_test.go: GLM-4-Voice's own code
(github.com/THUDM/GLM-4-Voice with its Matcha-TTS submodule) on
THUDM/glm-4-voice-9b, -tokenizer and -decoder, on a GPU.

    python -I scripts/verify/ref_glm4_voice_real.py <out> <GLM-4-Voice checkout> <lm dir> <tokenizer dir> <decoder dir> <clip.wav>

TOK_PY=<python> names an interpreter with transformers 4.44.1 (the
release's pin) and tiktoken: the text tokenizer (ChatGLM4Tokenizer from the
LM repo, loaded with AutoTokenizer as web_demo.py does) runs there, as
`python -I ref_glm4_voice_real.py tok <lm dir> <request.json> <reply.json>`.

One spoken question (a 16 kHz clip), as web_demo.py and model_server.py
run it but greedy:

  tokenizer  extract_speech_token (WhisperVQEncoder, F32): the clip, the
             feature extractor's mel, the codes and each code's VQ margin
  prompt     "<|system|>\\n{speech system prompt}<|user|>\\n<|begin_of_audio|>
             <|audio_k|>...<|end_of_audio|><|assistant|>streaming_transcription\\n"
             through ChatGLM4Tokenizer ([gMASK]<sop> prefixed), plus a few
             strings encoded and the replies decoded, for the Go tokenizer
  lm         ChatGLMForConditionalGeneration in BF16 as released (its
             attention "sdpa", what from_pretrained picks; the rotary table
             in BF16 as the remote code builds it for BF16 weights): the
             prompt's last 8 rows of logits, then greedy steps (each a full
             forward, no cache) until <|user|>, <|endoftext|> or
             <|observation|> or MAX_STEPS; each step's logits row and top-2
             margin. Then the weights widened to F32 (rotary table in F32):
             one forward over the prompt and the BF16 run's tokens (the
             yardstick for BF16 logits) and the same greedy run in F32.
  decoder    AudioDecoder (flow_inference.py; F32) on the BF16 reply's
             speech tokens: offline_inference's token2wav(finalize=True)
             with the flow's starting noise, the HiFT sine generator's
             random phases and noise and its F0 recorded; then web_demo.py's
             streamed decode (blocks of 25, 50, 100, 150, 200 tokens, each
             with all earlier tokens and their mels as the flow prompt, mel
             fades and the HiFT source cache), each chunk's flow input,
             noise, flow output, F0, sine-generator draws and speech recorded.

HISTORY=<an earlier run's folder> makes this a second turn as web_demo.py
builds it: the earlier prompt text and its BF16 reply (decoded as
complete_text) stripped, then this turn without a second system prompt.
F32_GREEDY=0 skips the F32 greedy run (the teacher-forced F32 forward
stays); SKIP_DECODER=1 stops after the LM.

Shims: flash_attn is not needed (the tokenizer runs eager, the LM sdpa);
torchaudio is a stub when not installed (16 kHz clips need no
resampling; the clip is read with soundfile, as torchaudio.load gives the
same float samples); Matcha-TTS's matcha.utils (it needs lightning only for
a logger) and the conformer package (imported, unused) are stubs.
Transformers 5 runs the models: the LM is built from the remote code's
classes and loaded by name (every tensor, strictly); TF32 is off.
"""
import json
import os
import sys

if len(sys.argv) > 1 and sys.argv[1] == "tok":
    # The text tokenizer, in the TOK_PY interpreter (transformers 4.44.1).
    from transformers import AutoTokenizer

    _, _, lm_dir, req_path, rep_path = sys.argv
    tok = AutoTokenizer.from_pretrained(lm_dir, trust_remote_code=True)
    req = json.load(open(req_path, encoding="utf-8"))
    rep = {"class": type(tok).__name__, "prompts": [], "encode": [], "decode": [], "convert": {}}
    for p in req.get("prompts", []):
        rep["prompts"].append(tok([p])["input_ids"][0])
    for s in req.get("encode", []):
        rep["encode"].append(tok.encode(s, add_special_tokens=False))
    rep["complete"] = [tok.decode(ids, spaces_between_special_tokens=False) for ids in req.get("complete", [])]
    for ids in req.get("decode", []):
        rep["decode"].append(tok.decode(ids, ignore_special_tokens=False))
    for t in req.get("convert", []):
        rep["convert"][t] = tok.convert_tokens_to_ids(t)
    json.dump(rep, open(rep_path, "w", encoding="utf-8"), ensure_ascii=False)
    sys.exit(0)

import glob  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import soundfile  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
import transformers.utils as tu  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

OUT, GV, LM, TOKD, DEC, CLIP = sys.argv[1:7]
MAX_STEPS = int(os.environ.get("MAX_STEPS", "400"))
os.makedirs(OUT, exist_ok=True)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
t_start = time.time()

try:
    import torchaudio  # noqa: F401
except Exception:  # noqa: BLE001
    ta = types.ModuleType("torchaudio")

    def _unsupported(*a, **k):
        raise NotImplementedError("torchaudio stub")

    ta.transforms = types.SimpleNamespace(Resample=_unsupported)
    ta.load = ta.save = _unsupported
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


def c(t):
    return t.detach().float().contiguous().cpu()


def git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def top2(row):
    v = row.float().topk(2).values
    return float(v[0] - v[1])


ref = {}
meta = {"model": "glm4_voice", "glm4_voice_commit": git_head(GV), "torch": torch.__version__,
        "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0), "clip": os.path.basename(CLIP)}

# --- speech tokenizer (extract_speech_token, F32) ---------------------------

tu.is_flash_attn_2_available = lambda: False
sys.path.insert(0, GV)
from speech_tokenizer import modeling_whisper as glm_mw  # noqa: E402
from speech_tokenizer.configuration_whisper import WhisperVQConfig  # noqa: E402
from speech_tokenizer.modeling_whisper import WhisperVQEncoder  # noqa: E402
from speech_tokenizer.utils import extract_speech_token  # noqa: E402
from transformers import WhisperFeatureExtractor  # noqa: E402

t0 = time.time()
vc = WhisperVQConfig.from_pretrained(TOKD)
vc._attn_implementation = "eager"
vq = WhisperVQEncoder(vc)
vsd = {}
for path in glob.glob(os.path.join(TOKD, "model*.safetensors")):
    with safe_open(path, "pt") as g:
        for k in g.keys():
            vsd[k[len("model.encoder."):] if k.startswith("model.encoder.") else k] = g.get_tensor(k)
vq.load_state_dict(vsd, strict=True)
vq = vq.eval().to(dev)
fe = WhisperFeatureExtractor.from_pretrained(TOKD)
print(f"tokenizer loaded in {time.time() - t0:.0f} s", flush=True)

vq_margins = []
_vq = glm_mw.vector_quantize


def _vq_logged(inputs, codebook):
    codes, idx, dist = _vq(inputs, codebook)
    t2 = dist.topk(2, dim=1, largest=False).values
    vq_margins.append((t2[:, 1] - t2[:, 0]).float().cpu())
    return codes, idx, dist


glm_mw.vector_quantize = _vq_logged

wav, sr = soundfile.read(CLIP, dtype="float32", always_2d=True)
assert sr == 16000, sr
wav = np.ascontiguousarray(wav[:, 0])
ref["wav"] = torch.from_numpy(wav).float()
with torch.no_grad():
    stride = vq.conv1.stride[0] * vq.conv2.stride[0] * vq.config.pooling_kernel_size * fe.hop_length
    # extract_speech_token's 30 s segments, batched and padded to the longest.
    segs = [wav[t * 16000:(t + 30) * 16000] for t in range(0, (len(wav) + 15999) // 16000, 30)]
    feats = fe(segs, sampling_rate=16000, return_attention_mask=True, return_tensors="pt", padding="longest",
               pad_to_multiple_of=stride)
    ref["vq_mel"] = c(feats["input_features"])  # (segments, mels, frames)
    ref["vq_seg_samples"] = torch.tensor([len(s) for s in segs], dtype=torch.int64)
    codes = extract_speech_token(vq, fe, [(torch.from_numpy(wav)[None], 16000)])[0]
marg = torch.cat(vq_margins)[: len(codes)]
ref["vq_codes"] = torch.tensor(codes, dtype=torch.int64)
ref["vq_margin"] = marg.contiguous()
meta.update(samples=int(len(wav)), codes=len(codes), min_vq_margin=float(marg.min()))
print(f"clip: {len(wav)} samples, {len(codes)} codes (min VQ margin {float(marg.min()):.4g})", flush=True)
vq.cpu()
del vq
torch.cuda.empty_cache()

# --- text tokenizer (ChatGLM4Tokenizer) -------------------------------------

SPEECH_SYSTEM = ("User will provide you with a speech instruction. Do it step by step. First, think about the instruction "
                 "and respond in a interleaved manner, with 13 text token followed by 26 audio tokens. ")
TEXT_SYSTEM = ("User will provide you with a text instruction. Do it step by step. First, think about the instruction and "
               "respond in a interleaved manner, with 13 text token followed by 26 audio tokens.")
user = "<|begin_of_audio|>" + "".join(f"<|audio_{x}|>" for x in codes) + "<|end_of_audio|>"
ENCODE = [SPEECH_SYSTEM, TEXT_SYSTEM, "<|assistant|>streaming_transcription\n", "<|system|>\n" + SPEECH_SYSTEM + "<|user|>\n",
          "Hello, how are you today? I'm fine -- thanks!\n\n  Numbers: 12345, 3.14159.",
          "你好，今天天气怎么样？我很好，谢谢！", "Mixed 中文 and English, emoji 🙂 and tabs\tend.",
          "What's the capital of France?"]
TOK_PY = os.environ.get("TOK_PY")


def text_tok(req):
    rq, rp = os.path.join(OUT, "tok_req.json"), os.path.join(OUT, "tok_rep.json")
    json.dump(req, open(rq, "w", encoding="utf-8"), ensure_ascii=False)
    subprocess.run([TOK_PY, "-I", os.path.abspath(__file__), "tok", LM, rq, rp], check=True)
    return json.load(open(rp, encoding="utf-8"))


# web_demo.py's inputs: the earlier turn's (HISTORY, an earlier run's
# folder: its prompt text and its BF16 reply decoded as complete_text) then
# this turn; the system prompt only when the history has none.
history = ""
HISTORY = os.environ.get("HISTORY")
if HISTORY:
    hm = json.load(open(os.path.join(HISTORY, "ref.json"), encoding="utf-8"))
    hb = hm["bf16"]
    hfed = hb["tokens"][:-1] if hb["stop"] is not None else hb["tokens"]
    htext = text_tok({"complete": [hfed]})["complete"][0]
    meta["history"] = {"inputs": hm["prompt_text"], "completion_ids": hfed, "completion_text": htext,
                       "clip": hm.get("clip")}
    history = hm["prompt_text"] + htext
prompt_text = history.strip()
if "<|system|>" not in prompt_text:
    prompt_text += f"<|system|>\n{SPEECH_SYSTEM}"
prompt_text += f"<|user|>\n{user}<|assistant|>streaming_transcription\n"


rep = text_tok({"prompts": [prompt_text], "encode": ENCODE,
                "convert": ["<|audio_0|>", "<|user|>", "<|begin_of_audio|>", "<|end_of_audio|>", "[gMASK]", "<sop>"]})
prompt = rep["prompts"][0]
meta.update(tokenizer_class=rep["class"], prompt=prompt, prompt_text=prompt_text, encode_strings=ENCODE,
            encode_ids=rep["encode"], special=rep["convert"])
AUDIO0, USER = rep["convert"]["<|audio_0|>"], rep["convert"]["<|user|>"]
EOS = [151329, 151336, 151338]  # generation_config.json
print(f"prompt: {len(prompt)} ids ({rep['class']})", flush=True)

# --- the LM ------------------------------------------------------------------

package("chatglm_hf", LM)
ccfg = load_source("chatglm_hf.configuration_chatglm", os.path.join(LM, "configuration_chatglm.py"))
cmod = load_source("chatglm_hf.modeling_chatglm", os.path.join(LM, "modeling_chatglm.py"))
t0 = time.time()
cj = json.load(open(os.path.join(LM, "config.json"), encoding="utf-8"))
cfg = ccfg.ChatGLMConfig(**{k: v for k, v in cj.items() if k not in ("auto_map", "architectures", "_name_or_path")})
for attr in ("torch_dtype", "dtype"):
    try:
        setattr(cfg, attr, torch.bfloat16)
    except Exception:  # noqa: BLE001
        pass
assert cfg.torch_dtype == torch.bfloat16, cfg.torch_dtype
cfg._attn_implementation = "sdpa"
cfg.use_cache = False
# Attributes transformers 4.44's config had by default (max_length is
# stored, unused, by the model).
cfg.max_length, cfg.output_hidden_states, cfg.output_attentions = 20, False, False
lm = cmod.ChatGLMForConditionalGeneration(cfg, empty_init=True, device=dev)
sd = lm.state_dict()
missing, unexpected = set(sd), []
with torch.no_grad():
    for f in sorted(glob.glob(os.path.join(LM, "model-*.safetensors"))):
        with safe_open(f, "pt", device=dev) as g:
            for k in g.keys():
                if k not in sd:
                    unexpected.append(k)
                    continue
                sd[k].copy_(g.get_tensor(k))
                missing.discard(k)
assert not missing and not unexpected, (sorted(missing)[:8], unexpected[:8])
del sd
lm.eval()
dts = {p.dtype for p in lm.parameters()}
assert dts == {torch.bfloat16}, dts
assert lm.transformer.rotary_pos_emb.inv_freq.dtype == torch.bfloat16
assert type(lm.transformer.encoder.layers[0].self_attention.core_attention).__name__ == "SdpaAttention"
meta["load_s"] = time.time() - t0
print(f"LM loaded in {meta['load_s']:.0f} s, {sum(p.numel() for p in lm.parameters()) / 1e9:.2f} B params", flush=True)


def forward(ids, last=False):
    x = torch.tensor([ids], device=dev)
    return lm(input_ids=x, use_cache=False, return_dict=True, return_last_logit=last).logits[0]


def greedy(tag):
    with torch.no_grad():
        ref[tag + ".prefill"] = c(forward(prompt)[-8:])
        seq, rows, gen = list(prompt), [], []
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(MAX_STEPS):
            row = forward(seq, last=True)[-1]
            rows.append(c(row))
            nxt = int(row.argmax())
            if nxt in EOS:
                gen.append(nxt)
                break
            gen.append(nxt)
            seq.append(nxt)
        torch.cuda.synchronize()
        s = time.time() - t1
    ref[tag + ".steps"] = torch.stack(rows)
    margins = [top2(r) for r in rows]
    stop = gen[-1] if gen and gen[-1] in EOS else None
    body = gen[:-1] if stop is not None else gen
    run = {"tokens": gen, "stop": stop, "text_ids": [t for t in body if t < AUDIO0],
           "speech": [t - AUDIO0 for t in body if t >= AUDIO0], "margins": margins, "seconds": s}
    print(f"{tag}: {len(rows)} steps in {s:.1f} s, {len(run['text_ids'])} text and {len(run['speech'])} speech tokens, "
          f"stop {stop}, min margin {min(margins):.3g}", flush=True)
    return run


meta["bf16"] = greedy("bf16")
meta["peak_gib_bf16"] = torch.cuda.max_memory_allocated() / 2**30

lm.float()  # the rotary inv_freq too: its table is F32 from here on
assert lm.transformer.rotary_pos_emb.inv_freq.dtype == torch.float32
torch.cuda.empty_cache()
with torch.no_grad():
    P = len(prompt)
    fed = meta["bf16"]["tokens"][:-1] if meta["bf16"]["stop"] is not None else meta["bf16"]["tokens"]
    G = len(ref["bf16.steps"])
    full = forward(prompt + fed)
    assert full.shape[0] == P + len(fed) and G == len(fed) + 1, (full.shape, G, len(fed))
    ref["f32tf.prefill"] = c(full[P - 8:P])
    ref["f32tf.steps"] = c(full[P - 1:P - 1 + G])
    del full
w, g = ref["f32tf.steps"], ref["bf16.steps"]
meta["bf16_vs_f32_steps"] = [float((g[i] - w[i]).norm() / w[i].norm()) for i in range(G)]
meta["bf16_vs_f32_prefill"] = float((ref["bf16.prefill"] - ref["f32tf.prefill"]).norm() / ref["f32tf.prefill"].norm())
meta["f32tf_margins"] = [top2(r) for r in w]
print(f"the release's BF16 vs F32 on the same tokens: prefill {meta['bf16_vs_f32_prefill']:.3g}, steps mean "
      f"{np.mean(meta['bf16_vs_f32_steps']):.3g}, worst {max(meta['bf16_vs_f32_steps']):.3g}", flush=True)
if os.environ.get("F32_GREEDY", "1") == "1":
    meta["f32"] = greedy("f32")
else:  # only the teacher-forced F32 forward above
    meta["f32"] = {"tokens": [], "stop": None, "text_ids": [], "speech": [], "margins": [], "seconds": 0}
meta["peak_gib_f32"] = torch.cuda.max_memory_allocated() / 2**30
del lm
torch.cuda.empty_cache()

dec = text_tok({"decode": [meta["bf16"]["text_ids"], meta["f32"]["text_ids"]]})
meta["bf16"]["text"], meta["f32"]["text"] = dec["decode"]
print("reply (BF16):", repr(meta["bf16"]["text"]), "\nreply (F32):", repr(meta["f32"]["text"]), flush=True)



def finish():
    meta["total_s"] = time.time() - t_start
    meta["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    save_file(ref, os.path.join(OUT, "ref.safetensors"))
    json.dump(meta, open(os.path.join(OUT, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for k, name in (("dec.wav", "reply_offline.wav"), ("stream.wav", "reply_stream.wav")):
        if k in ref:
            soundfile.write(os.path.join(OUT, name), ref[k].numpy(), 22050)
    print("wrote", OUT, f"in {meta['total_s']:.0f} s")


if os.environ.get("SKIP_DECODER") == "1":
    finish()
    sys.exit(0)

# --- speech decoder (AudioDecoder, F32) --------------------------------------

conf = types.ModuleType("conformer")


class ConformerBlock(torch.nn.Module):
    pass


conf.ConformerBlock = ConformerBlock
sys.modules["conformer"] = conf
import logging  # noqa: E402

mu = types.ModuleType("matcha.utils")
mu.__path__ = []
pl = types.ModuleType("matcha.utils.pylogger")
pl.get_pylogger = lambda name=__name__: logging.getLogger(name)
mu.pylogger = pl
sys.modules["matcha.utils"] = mu
sys.modules["matcha.utils.pylogger"] = pl
sys.path.insert(0, os.path.join(GV, "third_party", "Matcha-TTS"))
sys.path.insert(0, os.path.join(GV, "cosyvoice"))
fi = load_source("flow_inference", os.path.join(GV, "flow_inference.py"), package="")
import cosyvoice.hifigan.generator as gen_mod  # noqa: E402

t0 = time.time()
ad = fi.AudioDecoder(config_path=os.path.join(DEC, "config.yaml"), flow_ckpt_path=os.path.join(DEC, "flow.pt"),
                     hift_ckpt_path=os.path.join(DEC, "hift.pt"), device=dev)
ad.flow.eval()
ad.hift.eval()
print(f"decoder loaded in {time.time() - t0:.0f} s", flush=True)


class Draws:
    """Records torch.randn_like (the flow's starting noise, then the sine
    generator's noise and the unused noise branch), the sine generator's
    Uniform phases, the F0 predictor's output and flow.inference's inputs
    and output, per token2wav call."""

    def __init__(self):
        self.calls = []

    def __enter__(self):
        rec = self
        self.orig_uniform, self.orig_randn_like, self.orig_flow = gen_mod.Uniform, torch.randn_like, ad.flow.inference

        class U(self.orig_uniform):
            def sample(self, sample_shape=torch.Size()):
                v = super().sample(sample_shape)
                rec.cur["phase"].append(v.clone())
                return v

        def randn_like(t, *a, **k):
            v = rec.orig_randn_like(t, *a, **k)
            rec.cur["randn"].append(v.clone())
            return v

        def flow_inference(**k):
            rec.cur.update(prompt_token=k["prompt_token"].clone(), prompt_feat=k["prompt_feat"].clone(),
                           token=k["token"].clone())
            m = rec.orig_flow(**k)
            rec.cur["flow_mel"] = m.clone()
            return m

        gen_mod.Uniform, torch.randn_like, ad.flow.inference = U, randn_like, flow_inference
        self.hook = ad.hift.f0_predictor.register_forward_hook(lambda mod, i, o: rec.cur.__setitem__("f0", o.detach().clone()))
        return self

    def new(self):
        self.cur = {"phase": [], "randn": []}
        self.calls.append(self.cur)

    def __exit__(self, *a):
        gen_mod.Uniform, torch.randn_like, ad.flow.inference = self.orig_uniform, self.orig_randn_like, self.orig_flow
        self.hook.remove()


speech = meta["bf16"]["speech"]
assert speech, "the BF16 reply has no speech tokens"
torch.manual_seed(5)
with Draws() as d, torch.no_grad():
    # offline_inference: one token2wav call, finalize=True.
    d.new()
    t1 = time.time()
    tok = torch.tensor([speech], dtype=torch.int64)
    wav_off, mel_off = ad.token2wav(tok, uuid="offline", finalize=True)
    torch.cuda.synchronize()
    meta["offline_s"] = time.time() - t1
    o = d.calls[0]
    meta["offline_draws"] = {"randn": len(o["randn"]), "phase": len(o["phase"])}  # 3 and 1: flow, sine, noise branch
    ph = o["phase"][0].clone()
    ph[:, 0, :] = 0  # SineGen zeroes the fundamental's phase after drawing
    ref["dec.tokens"] = tok[0]
    ref["dec.noise"] = c(o["randn"][0][0])
    ref["dec.mel"] = c(o["flow_mel"][0])
    ref["dec.f0"] = c(o["f0"][0])
    ref["dec.phase"] = c(ph.reshape(-1))
    ref["dec.sine_noise"] = c(o["randn"][1][0])
    ref["dec.wav"] = c(wav_off[0])
    print(f"offline decode: {len(speech)} tokens, mel {tuple(mel_off.shape)}, {wav_off.shape[1] / 22050:.2f} s "
          f"in {meta['offline_s']:.1f} s", flush=True)

    # The vocoder alone on the CPU on the same mel (its own draws): the sine
    # source's cumulative phase is summed differently on CUDA, so this is
    # the tight yardstick for the vocoder's arithmetic.
    ad.hift.cpu()
    d.new()
    wav_cpu, _ = ad.hift.inference(mel=o["flow_mel"].cpu(), cache_source=torch.zeros(1, 1, 0))
    o2 = d.calls[-1]
    ph = o2["phase"][0].clone()
    ph[:, 0, :] = 0
    ref["deccpu.f0"] = c(o2["f0"][0])
    ref["deccpu.phase"] = c(ph.reshape(-1))
    ref["deccpu.sine_noise"] = c(o2["randn"][0][0])
    ref["deccpu.wav"] = c(wav_cpu[0])
    ad.hift.to(dev)
    d.calls.pop()

    # web_demo.py's streamed decode over the BF16 reply (the stream ends at
    # <|user|>, which finalizes).
    d.calls.clear()
    stream = meta["bf16"]["tokens"][:-1] if meta["bf16"]["stop"] is not None else meta["bf16"]["tokens"]
    stream = stream + [USER]
    audio_tokens, tts_speechs, tts_mels, chunks = [], [], [], []
    prompt_speech_feat = torch.zeros(1, 0, 80).to(dev)
    flow_prompt_speech_token = torch.zeros(1, 0, dtype=torch.int64).to(dev)
    prev_mel, is_finalize = None, False
    block_size_list, block_size_idx = [25, 50, 100, 150, 200], 0
    block_size = block_size_list[block_size_idx]
    for token_id in stream:
        if token_id == USER:
            is_finalize = True
        if len(audio_tokens) >= block_size or (is_finalize and audio_tokens):
            if block_size_idx < len(block_size_list) - 1:
                block_size_idx += 1
                block_size = block_size_list[block_size_idx]
            tts_token = torch.tensor(audio_tokens, device=dev).unsqueeze(0)
            if prev_mel is not None:
                prompt_speech_feat = torch.cat(tts_mels, dim=-1).transpose(1, 2)
            d.new()
            tts_speech, tts_mel = ad.token2wav(tts_token, uuid="stream", prompt_token=flow_prompt_speech_token.to(dev),
                                               prompt_feat=prompt_speech_feat.to(dev), finalize=is_finalize)
            prev_mel = tts_mel
            tts_speechs.append(tts_speech.squeeze())
            tts_mels.append(tts_mel)
            flow_prompt_speech_token = torch.cat((flow_prompt_speech_token, tts_token), dim=-1)
            audio_tokens = []
            k = len(chunks)
            cur = d.calls[-1]
            ref[f"stream{k}.tokens"] = cur["token"][0].long().cpu()
            if cur["prompt_token"].shape[1]:  # no empty tensors in the file
                ref[f"stream{k}.prompt_tokens"] = cur["prompt_token"][0].long().cpu()
            if cur["prompt_feat"].shape[1]:
                ref[f"stream{k}.prompt_mel"] = c(cur["prompt_feat"][0].transpose(0, 1))  # (80, frames)
            ref[f"stream{k}.noise"] = c(cur["randn"][0][0])
            ref[f"stream{k}.flow_mel"] = c(cur["flow_mel"][0])
            ref[f"stream{k}.mel"] = c(tts_mel[0])
            ref[f"stream{k}.wav"] = c(tts_speech[0])
            ph = cur["phase"][0].clone()
            ph[:, 0, :] = 0
            ref[f"stream{k}.phase"] = c(ph.reshape(-1))
            ref[f"stream{k}.sine_noise"] = c(cur["randn"][1][0])
            ref[f"stream{k}.f0"] = c(cur["f0"][0])
            chunks.append({"tokens": int(tts_token.shape[1]), "prompt_tokens": int(cur["prompt_token"].shape[1]),
                           "prompt_frames": int(cur["prompt_feat"].shape[1]), "finalize": is_finalize})
        if not is_finalize and token_id >= AUDIO0:
            audio_tokens.append(token_id - AUDIO0)
    ref["stream.wav"] = c(torch.cat(tts_speechs, dim=-1))
    meta["stream"] = {"chunks": chunks, "mel_overlap_len": ad.mel_overlap_len, "mel_cache_len": ad.mel_cache_len,
                      "source_cache_len": ad.source_cache_len}
    print("streamed:", chunks, f"{ref['stream.wav'].numel() / 22050:.2f} s", flush=True)

finish()
