"""Tiny-weight reference for Light's NeuTTS Mini 1 port.

The release's code is its C++ runtime (the neutts wheel's neutts.dll /
libneutts.so, which neutts.NeuTTSMini drives through ctypes). This script
writes a tiny random model in the release's own file layout (the minitts
backbone, the minidec decoder and the voiceenc voice encoder GGUFs, an MTV1
voice file), loads the runtime from an unpacked wheel and records, into
<out_dir>:
  neutts-backbone.gguf, neutts-decoder.gguf, neutts-voice-encoder.gguf
  voice.mtv              the tiny voice (random latents, a timed stream)
  clone.wav.npy          a synthetic 16 kHz recording to clone (float32)
  clone.mtv              the voice neutts_voice_create_ex made from it
  say_<k>.npy            audio of neutts_synthesize for each case
  case.json              texts, normalised texts, seeds, word timings, warnings

All weights are F32, so the runtime takes its unquantized paths (F32 KV
caches, the exact GELU and snake). Telemetry is off.

Usage: python -I ref_neutts_mini.py <unpacked neutts wheel dir> <out_dir>
"""

import ctypes as C
import json
import os
import sys
from pathlib import Path

import gguf
import numpy as np

os.environ["NEUTTS_TELEMETRY"] = "0"
os.environ["DO_NOT_TRACK"] = "1"

wheel = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
V = gguf.GGUFValueType


def rnd(*shape, s=0.3):
    return (rng.standard_normal(shape) * s).astype(np.float32)


def put(w, name, a):
    w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32))


# ---- backbone (minitts) ----
NE = 111
D, H, FFN, X, Z, W, WM, NF = 48, 6, 96, 96, 32, 32, 48, 8
spm = ["<unk>", "\u2581"] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + [".", ",", "'", "!", "?"]
spm += ["\u2581the", "\u2581a", "\u2581hello", "\u2581world", "\u2581is", "\u2581test", "th", "he", "er", "in", "\u2581t", "\u2581w"]
spm_types = [2] + [1] * (len(spm) - 1)
spm_scores = [0.0] + [float(-rng.uniform(1, 8)) for _ in spm[1:]]
TOK = len(spm)
langs = ["en", "de"]
LANG0 = TOK + 1
TEXT_UNIT = LANG0 + len(langs)
TIMESTAMPS = TEXT_UNIT + 1
EV0 = TIMESTAMPS + 1
TABLE = EV0 + NE


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs))]


qtok = bytes_to_unicode()
merges = ["\u0120 t", "h e", "\u0120t he", "\u0120 w", "o r", "\u0120w or", "l d", "\u0120wor ld", "l l", "e ll", "h ell", "\u0120 hell", "\u0120hell o",
          "i s", "\u0120 is", "a s", "s i", "t a", "n t", "a n"]
for m in merges:
    a, b = m.split(" ")
    if a + b not in qtok:
        qtok.append(a + b)
qtypes = [1] * len(qtok)
qtok += ["<|im_start|>", "<|im_end|>"]
qtypes += [3, 3]

w = gguf.GGUFWriter(str(out / "neutts-backbone.gguf"), "minitts")
for k, v in {"tok_vocab": TOK, "xdim": X, "d": D, "layers": 3, "heads": H, "ffn": FFN, "head_depth": 2, "head_width": W, "z_dim": Z,
             "table_size": TABLE, "ids.lang0": LANG0, "ids.text_unit": TEXT_UNIT, "ids.timestamps": TIMESTAMPS, "ids.ev0": EV0,
             "frames.k": X, "settings.steps": 4, "settings.dur_floor": 8, "settings.max_frames_cap": 80,
             "loop.a": 1, "loop.b": 2, "loop.n": 3, "loop.use": 3}.items():
    w.add_uint32("minitts." + k, v)
w.add_string("minitts.loop.mode", "range")
w.add_array("minitts.languages", langs)
w.add_float32("minitts.frames.scale", 1.3)
for k, v in {"temp": 0.4, "text": 1.0, "voice": 0.5, "event_temp": 0.8}.items():
    w.add_float64("minitts.settings." + k, v)
w.add_bool("minitts.settings.ref_gap", True)
w.add_key_value("minitts.settings.r50", [1.6, 1.8], V.ARRAY, V.FLOAT64)
w.add_string("minitts.post.tag", "affine")
w.add_key_value("minitts.post.a", [float(v) for v in rng.uniform(0.8, 1.2, X)], V.ARRAY, V.FLOAT64)
w.add_key_value("minitts.post.b", [float(v) for v in rng.uniform(-0.1, 0.1, X)], V.ARRAY, V.FLOAT64)
w.add_array("minitts.spm.pieces", spm)
w.add_key_value("minitts.spm.scores", spm_scores, V.ARRAY, V.FLOAT32)
w.add_key_value("minitts.spm.types", spm_types, V.ARRAY, V.INT32)
w.add_uint32("minitts.spm.unk_id", 0)
w.add_bool("minitts.spm.add_dummy_prefix", True)
w.add_bool("minitts.spm.remove_extra_whitespaces", True)
w.add_string("minitts.qwen.model", "gpt2")
w.add_string("minitts.qwen.pre", "qwen2")
w.add_array("minitts.qwen.tokens", qtok)
w.add_key_value("minitts.qwen.token_type", qtypes, V.ARRAY, V.INT32)
w.add_array("minitts.qwen.merges", merges)
put(w, "emb.weight", rnd(TABLE, D, s=0.5))
# small: the runtime rounds fed-back frames to f16, and with a strong frame input a
# 1e-7 difference that flips one rounding grows over the frames (to ~1e-3 here)
put(w, "inp.weight", rnd(D, X, s=0.004))
put(w, "bos", rnd(D, s=0.5))
put(w, "ln.weight", 1 + rnd(D, s=0.1))
put(w, "ln.bias", rnd(D, s=0.1))
put(w, "zproj.weight", rnd(Z, D, s=0.2))
put(w, "ev.weight", rnd(NE, Z, s=0.4))
ev_b = rnd(NE, s=0.5)
ev_b[10:] -= 0.06 * np.arange(NE - 10)  # shorter words and pauses, so that some texts end within the frame cap
put(w, "ev.bias", ev_b)
for i in range(3):
    p = f"blocks.{i}."
    put(w, p + "ln1.weight", 1 + rnd(D, s=0.1))
    put(w, p + "ln1.bias", rnd(D, s=0.1))
    put(w, p + "qkv.weight", rnd(3 * D, D, s=0.2))
    put(w, p + "o.weight", rnd(D, D, s=0.15))
    put(w, p + "ln2.weight", 1 + rnd(D, s=0.1))
    put(w, p + "ln2.bias", rnd(D, s=0.1))
    put(w, p + "w1.weight", rnd(FFN, D, s=0.2))
    put(w, p + "w2.weight", rnd(D, FFN, s=0.15))
put(w, "loop_gate", np.array([0.7, 0.5, 0.3], np.float32))
put(w, "loop_emb", rnd(3, D, s=0.2))
put(w, "head.inp.weight", rnd(W, X, s=0.2))
put(w, "head.inp.bias", rnd(W, s=0.1))
put(w, "head.cond.weight", rnd(W, Z, s=0.2))
put(w, "head.cond.bias", rnd(W, s=0.1))
put(w, "head.fada.1.weight", rnd(2 * W, W, s=0.2))
put(w, "head.fada.1.bias", rnd(2 * W, s=0.1))
put(w, "head.out.weight", rnd(X, W, s=0.2))
put(w, "head.out.bias", rnd(X, s=0.1))
for i in range(2):
    p = f"head.blocks.{i}."
    put(w, p + "ln.weight", 1 + rnd(W, s=0.1))
    put(w, p + "ln.bias", rnd(W, s=0.1))
    put(w, p + "mlp.0.weight", rnd(WM, W, s=0.2))
    put(w, p + "mlp.0.bias", rnd(WM, s=0.1))
    put(w, p + "mlp.2.weight", rnd(W, WM, s=0.2))
    put(w, p + "mlp.2.bias", rnd(W, s=0.1))
    put(w, p + "ada.1.weight", rnd(3 * W, W, s=0.2))
    put(w, p + "ada.1.bias", rnd(3 * W, s=0.1))
put(w, "head.times.0.freq", np.exp(rng.uniform(0, 4, NF)).astype(np.float32))
put(w, "head.times.0.mlp.0.weight", rnd(W, 2 * NF, s=0.3))
put(w, "head.times.0.mlp.0.bias", rnd(W, s=0.1))
put(w, "head.times.0.mlp.2.weight", rnd(W, W, s=0.2))
put(w, "head.times.0.mlp.2.bias", rnd(W, s=0.1))
put(w, "head.times.0.mlp.3.alpha", 1 + rnd(W, s=0.1))
put(w, "frames.mean", rnd(512, s=0.5))
put(w, "frames.down_t", rnd(X, 512, s=0.05))
put(w, "frames.up_t", rnd(512, X, s=0.1))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

# ---- decoder (minidec) ----
DD, DIM, DH, DFF, WIN, ZR, C0 = 24, 32, 4, 48, 8, 16, 24
ratios, widths, extra = [4, 5], [16, 8], [0, 1]
w = gguf.GGUFWriter(str(out / "neutts-decoder.gguf"), "minidec")
for k, v in {"d": DD, "dim": DIM, "heads": DH, "ff": DFF, "window": WIN, "samples_per_frame": 40, "sample_rate": 500, "layers": 2, "c0": C0}.items():
    w.add_uint32("minidec." + k, v)
w.add_key_value("minidec.ratios", ratios, V.ARRAY, V.INT32)
w.add_key_value("minidec.widths", widths, V.ARRAY, V.INT32)
w.add_key_value("minidec.extra_res", extra, V.ARRAY, V.INT32)
put(w, "latent.winv", rnd(ZR, 512, s=0.05))
put(w, "latent.w_rvq", rnd(DD, ZR, s=0.3))
put(w, "norm.mean", rnd(DD, s=0.1))
put(w, "norm.std", rng.uniform(0.5, 1.5, DD))
put(w, "inp.weight", rnd(DIM, DD, s=0.3))
put(w, "inp.bias", rnd(DIM, s=0.1))
put(w, "up.weight", rnd(4, DIM, s=0.5))
put(w, "up.bias", rnd(DIM, s=0.1))
put(w, "tf.norm", 1 + rnd(DIM, s=0.1))
for l in range(2):
    p = f"tf.{l}."
    put(w, p + "n1", 1 + rnd(DIM, s=0.1))
    put(w, p + "n2", 1 + rnd(DIM, s=0.1))
    put(w, p + "qkv", rnd(3 * DIM, DIM, s=0.2))
    put(w, p + "o", rnd(DIM, DIM, s=0.2))
    put(w, p + "w1g", rnd(DFF, DIM, s=0.2))
    put(w, p + "w1u", rnd(DFF, DIM, s=0.2))
    put(w, p + "w2", rnd(DIM, DFF, s=0.2))
    put(w, p + "ls1", rnd(DIM, s=0.3))
    put(w, p + "ls2", rnd(DIM, s=0.3))


def snake(w, p, ch):
    a = rng.uniform(0.5, 1.5, ch).astype(np.float32)
    put(w, p + ".alpha", a)
    put(w, p + ".inv", 1.0 / (a + 1e-9))


put(w, "conv0.weight", rnd(3, C0, DIM, s=0.2))
put(w, "conv0.bias", rnd(C0, s=0.1))
cin = C0
for s, (r, cout, ex) in enumerate(zip(ratios, widths, extra)):
    snake(w, f"st{s}.act", cin)
    put(w, f"st{s}.up.weight", rnd(2 * r * cout, cin, s=0.2))
    put(w, f"st{s}.up.bias", rnd(cout, s=0.1))
    for u in range(1 + ex):
        p = f"st{s}.res{u}"
        snake(w, p + ".a1", cout)
        put(w, p + ".conv1.weight", rnd(3, cout + 2, cout, s=0.2))
        put(w, p + ".conv1.bias", rnd(cout + 2, s=0.1))
        snake(w, p + ".a2", cout + 2)
        put(w, p + ".conv2.weight", rnd(cout, cout + 2, s=0.2))
        put(w, p + ".conv2.bias", rnd(cout, s=0.1))
    cin = cout
snake(w, "out.act", cin)
put(w, "out.conv.weight", rnd(3, 1, cin, s=0.002))  # small: the tanh must not clip
put(w, "out.conv.bias", rnd(1, s=0.05))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

# ---- voice encoder (voiceenc) ----
EDIM, EH, EWIN, EFF = 16, 2, 6, 32
eratios = [4, 5]
w = gguf.GGUFWriter(str(out / "neutts-voice-encoder.gguf"), "voiceenc")
for k, v in {"dim": EDIM, "heads": EH, "window": EWIN, "sample_rate": 500, "layers": 1}.items():
    w.add_uint32("voiceenc." + k, v)
w.add_float32("voiceenc.norm_eps", 1e-5)
w.add_key_value("voiceenc.ratios", eratios, V.ARRAY, V.INT32)


def econv(name, k, cin, cout, s=0.3):
    put(w, name + ".weight", rnd(cout, k * cin, s=s))
    put(w, name + ".bias", rnd(cout, s=0.05))


econv("conv0", 5, 1, 8, s=0.5)
ch = 8
for s, r in enumerate(eratios):
    econv(f"st{s}.res1", 3, ch, ch // 2)
    econv(f"st{s}.res2", 1, ch // 2, ch)
    econv(f"st{s}.down", 2 * r, ch, 2 * ch, s=0.2)
    ch *= 2
econv("last", 3, ch, EDIM, s=0.2)
p = "tf.0."
put(w, p + "n1", 1 + rnd(EDIM, s=0.1))
put(w, p + "n1b", rnd(EDIM, s=0.1))
put(w, p + "qkv", rnd(3 * EDIM, EDIM, s=0.3))
put(w, p + "o", rnd(EDIM, EDIM, s=0.3))
put(w, p + "ls1", rnd(EDIM, s=0.3))
put(w, p + "n2", 1 + rnd(EDIM, s=0.1))
put(w, p + "n2b", rnd(EDIM, s=0.1))
put(w, p + "fc1", rnd(EFF, EDIM, s=0.3))
put(w, p + "fc2", rnd(EDIM, EFF, s=0.3))
put(w, p + "ls2", rnd(EDIM, s=0.3))
put(w, "down.weight", rnd(512, 4 * EDIM, s=0.5))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

# ---- a tiny voice: 14 frames, two timed words ----
stream = [-1, -1, 4, 17, -1, -1, 7, 3, 19, -1, -1, 8, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
P = stream.count(-1)
vy = rnd(P, 512, s=3.0)
with open(out / "voice.mtv", "wb") as f:
    f.write(b"MTV1" + np.array([P, 512, len(stream)], "<u4").tobytes() + vy.astype("<f4").tobytes() + np.array(stream, "<i4").tobytes())
voice_text = "hello world"

# ---- a recording to clone: three voiced bursts at 16 kHz ----
sr = 16000
t = np.arange(int(2.6 * sr)) / sr
rec = 0.002 * rng.standard_normal(t.size)
for a, b, f0 in [(0.35, 0.8, 120.0), (0.95, 1.4, 150.0), (1.6, 2.15, 110.0)]:
    m = (t >= a) & (t < b)
    env = np.sin(np.pi * (t[m] - a) / (b - a)) ** 0.5
    rec[m] += env * (0.3 * np.sin(2 * np.pi * f0 * t[m]) + 0.15 * np.sin(2 * np.pi * 2.3 * f0 * t[m]) + 0.05 * rng.standard_normal(m.sum()))
rec = rec.astype(np.float32)
np.save(out / "clone.wav.npy", rec)
clone_text = "the world is"

# ---- the runtime ----
lib = C.CDLL(str(wheel / "neutts" / ("neutts.dll" if os.name == "nt" else "libneutts.so")))


class Options(C.Structure):
    _fields_ = [("n_threads", C.c_int), ("data_dir", C.c_char_p), ("neural_engine", C.c_int), ("telemetry", C.c_int), ("reserved", C.c_int * 4)]


lib.neutts_options_default.restype = Options
lib.neutts_last_error.restype = C.c_char_p
lib.neutts_model_open.argtypes = [C.c_char_p, C.c_char_p, C.POINTER(Options), C.POINTER(C.c_void_p)]
lib.neutts_voice_open.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p)]
lib.neutts_voice_create_ex.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_float), C.c_size_t, C.c_int, C.c_char_p, C.c_char_p,
                                       C.c_char_p, C.POINTER(C.c_uint32)]
lib.neutts_synthesize.argtypes = [C.c_void_p, C.c_void_p, C.c_char_p, C.c_char_p, C.c_uint64, C.POINTER(C.c_void_p)]
lib.neutts_audio_samples.restype = C.POINTER(C.c_float)
lib.neutts_audio_samples.argtypes = [C.c_void_p, C.POINTER(C.c_size_t)]
lib.neutts_audio_word_count.argtypes = [C.c_void_p]
lib.neutts_audio_word.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_char_p), C.POINTER(C.c_double), C.POINTER(C.c_double)]
lib.neutts_audio_free.argtypes = [C.c_void_p]
lib.neutts_audio_cut_short.argtypes = [C.c_void_p]
lib.neutts_normalise.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_char_p)]
lib.neutts_voice_close.argtypes = [C.c_void_p]
lib.neutts_model_close.argtypes = [C.c_void_p]
lib.neutts_telemetry_enabled.restype = C.c_int


def check(s):
    if s != 0:
        raise RuntimeError(f"neutts status {s}: {lib.neutts_last_error().decode()}")


opt = lib.neutts_options_default()
opt.n_threads = 1
opt.data_dir = str(wheel / "neutts" / "neutts-data").encode()
opt.neural_engine = 2
opt.telemetry = 0
model = C.c_void_p()
check(lib.neutts_model_open(str(out / "neutts-backbone.gguf").encode(), str(out / "neutts-decoder.gguf").encode(), C.byref(opt), C.byref(model)))


def normalise(text, lang):
    p = C.c_char_p()
    check(lib.neutts_normalise(model, text.encode(), lang.encode(), C.byref(p)))
    return p.value.decode()


def say(voice, text, lang, seed):
    a = C.c_void_p()
    check(lib.neutts_synthesize(model, voice, text.encode(), lang.encode(), seed, C.byref(a)))
    n = C.c_size_t()
    s = lib.neutts_audio_samples(a, C.byref(n))
    wav = np.ctypeslib.as_array(s, (n.value,)).copy() if n.value else np.zeros(0, np.float32)
    words = []
    for i in range(lib.neutts_audio_word_count(a)):
        tx, st, en = C.c_char_p(), C.c_double(), C.c_double()
        check(lib.neutts_audio_word(a, i, C.byref(tx), C.byref(st), C.byref(en)))
        words.append([tx.value.decode(), st.value, en.value])
    cut = lib.neutts_audio_cut_short(a)
    lib.neutts_audio_free(a)
    return wav, words, cut


voice = C.c_void_p()
check(lib.neutts_voice_open(model, str(out / "voice.mtv").encode(), voice_text.encode(), b"en", C.byref(voice)))
found = C.c_uint32()
check(lib.neutts_voice_create_ex(model, str(out / "neutts-voice-encoder.gguf").encode(), rec.ctypes.data_as(C.POINTER(C.c_float)), rec.size, sr,
                                 clone_text.encode(), b"en", str(out / "clone.mtv").encode(), C.byref(found)))
clone = C.c_void_p()
check(lib.neutts_voice_open(model, str(out / "clone.mtv").encode(), clone_text.encode(), b"en", C.byref(clone)))

cases = []
for k, (vname, text, lang, seed) in enumerate([("voice", "hello world, this is a test.", "en", 1), ("voice", "the test is in the world!", "en", 42),
                                               ("clone", "hello the world.", "en", 7)]):
    wav, words, cut = say(voice if vname == "voice" else clone, text, lang, seed)
    np.save(out / f"say_{k}.npy", wav.astype(np.float32))
    cases.append({"voice": vname, "text": text, "norm": normalise(text, lang), "lang": lang, "seed": seed, "samples": int(wav.size),
                  "words": words, "cut_short": cut})
    print(k, text, "->", wav.size, "samples", words)

meta = {"voice_text": voice_text, "voice_norm": normalise(voice_text, "en"), "clone_text": clone_text, "clone_norm": normalise(clone_text, "en"),
        "clone_sr": sr, "clone_warnings": found.value, "cases": cases, "telemetry_enabled": lib.neutts_telemetry_enabled()}
(out / "case.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
lib.neutts_voice_close(voice)
lib.neutts_voice_close(clone)
lib.neutts_model_close(model)
print(json.dumps({k: v for k, v in meta.items() if k != "cases"}, ensure_ascii=False))
