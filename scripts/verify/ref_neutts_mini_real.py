"""NeuTTS Mini 1 (neuphonic/neutts-mini-1) on its real q8_0 weights with the
release's own runtime, for models/neutts_mini_real_test.go.

usage: python -I ref_neutts_mini_real.py <libneutts.so or neutts.dll> <neutts-data dir> <model dir> <out dir> [clone.wav]

<model dir> holds the three q8_0 GGUFs of the repo. The stock voices are
fetched from the release's code repo at the commit Light pins. Telemetry is
off. Writes, into <out dir>:
  <voice>.mtv            the stock voices used
  say_<k>.npy            neutts_synthesize's audio of each case (float32, 24 kHz)
  dump_<k>.bin           when the library is a build of the runtime with the
                         NEUTTS_DUMP hook (see below): the generator's stream
                         and frames: int32 n_stream, frames, xdim, then the
                         stream (int32), x (frames, xdim) and y (frames, 512)
                         float32
  clone.wav.npy          the recording to clone (float32 mono) and its rate
  clone.mtv              the voice neutts_voice_create_ex made of it
  case.json              texts, normalised texts, seeds, timings, warnings

The NEUTTS_DUMP hook: in a checkout of the release's code at v2.0.1
(commit 508ae30), right after Generator::generate in synthesize_request
(runtime/src/engine/neutts_mini.cpp), write r.stream, r.x and the
gen.output_y latents to the path in $NEUTTS_DUMP, then build with
-DNEUTTS_SHARED=ON. The stock library ignores the variable; the hooked build's
audio equals the wheel's library's bit for bit.
"""

import ctypes as C
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

os.environ["NEUTTS_TELEMETRY"] = "0"
os.environ["DO_NOT_TRACK"] = "1"

libpath, data_dir, model_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
clone_wav = sys.argv[5] if len(sys.argv) > 5 else ""
out.mkdir(parents=True, exist_ok=True)

VOICES = "https://raw.githubusercontent.com/neuphonic/neutts/508ae30ef672c0c523365d1671fbbd29851ada4d/neutts/voices/"
voices = json.loads(urllib.request.urlopen(VOICES + "voices.json").read().decode())

CASES = [
    ("amelia", "The quick brown fox jumps over the lazy dog, then naps by the river.", "en", 1),
    ("oscar", "Small speech models can run on an ordinary laptop without a graphics card.", "en", 42),
    ("jonas", "Guten Morgen, wie geht es dir heute? Das Wetter ist wirklich schön.", "de", 7),
]
CLONE_TEXT_SAY = "This voice was copied from a short recording of a public domain audiobook."

lib = C.CDLL(libpath)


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
opt.data_dir = data_dir.encode()
opt.neural_engine = 2
opt.telemetry = 0
model = C.c_void_p()
check(lib.neutts_model_open(str(model_dir / "neutts-backbone-q8_0.gguf").encode(), str(model_dir / "neutts-decoder-q8_0.gguf").encode(),
                            C.byref(opt), C.byref(model)))


def normalise(text, lang):
    p = C.c_char_p()
    check(lib.neutts_normalise(model, text.encode(), lang.encode(), C.byref(p)))
    return p.value.decode()


def say(voice, text, lang, seed, dump):
    os.environ["NEUTTS_DUMP"] = str(dump)
    a = C.c_void_p()
    t = time.perf_counter()
    check(lib.neutts_synthesize(model, voice, text.encode(), lang.encode(), seed, C.byref(a)))
    el = time.perf_counter() - t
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
    os.environ.pop("NEUTTS_DUMP")
    return wav, words, cut, el


opened = {}


def open_voice(name):
    if name not in opened:
        p = out / (name + ".mtv")
        if not p.exists():
            p.write_bytes(urllib.request.urlopen(VOICES + name + ".mtv").read())
        v = voices[name]
        h = C.c_void_p()
        check(lib.neutts_voice_open(model, str(p).encode(), v["transcript"].encode(), v["language"].encode(), C.byref(h)))
        opened[name] = (h, normalise(v["transcript"], v["language"]))
    return opened[name][0]


meta = {"cases": [], "voices": {}}
jobs = [(v, t, l, s) for v, t, l, s in CASES]
if clone_wav:
    import soundfile as sf

    rec, sr = sf.read(clone_wav, dtype="float32", always_2d=True)
    rec = np.ascontiguousarray(rec.mean(axis=1), dtype=np.float32)
    clone_text = Path(clone_wav).with_suffix(".txt").read_text().strip()
    np.save(out / "clone.wav.npy", rec)
    found = C.c_uint32()
    t = time.perf_counter()
    check(lib.neutts_voice_create_ex(model, str(model_dir / "neutts-voice-encoder-q8_0.gguf").encode(), rec.ctypes.data_as(C.POINTER(C.c_float)),
                                     rec.size, sr, clone_text.encode(), b"en", str(out / "clone.mtv").encode(), C.byref(found)))
    meta.update(clone_text=clone_text, clone_norm=normalise(clone_text, "en"), clone_sr=sr, clone_warnings=found.value,
                clone_s=time.perf_counter() - t)
    h = C.c_void_p()
    check(lib.neutts_voice_open(model, str(out / "clone.mtv").encode(), clone_text.encode(), b"en", C.byref(h)))
    opened["clone"] = (h, meta["clone_norm"])
    jobs.append(("clone", CLONE_TEXT_SAY, "en", 3))

for k, (vname, text, lang, seed) in enumerate(jobs):
    voice = open_voice(vname)
    if vname != "clone":
        meta["voices"][vname] = {"language": voices[vname]["language"], "transcript": voices[vname]["transcript"], "norm": opened[vname][1]}
    dump = out / f"dump_{k}.bin"
    wav, words, cut, el = say(voice, text, lang, seed, dump)
    np.save(out / f"say_{k}.npy", wav.astype(np.float32))
    meta["cases"].append({"voice": vname, "text": text, "norm": normalise(text, lang), "lang": lang, "seed": seed, "samples": int(wav.size),
                          "words": words, "cut_short": cut, "seconds": el, "dumped": dump.exists()})
    print(k, vname, lang, text, "->", wav.size, "samples in %.2f s" % el, words, flush=True)

meta["telemetry_enabled"] = lib.neutts_telemetry_enabled()
(out / "case.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
for h, _ in opened.values():
    lib.neutts_voice_close(h)
lib.neutts_model_close(model)
print(json.dumps({k: v for k, v in meta.items() if k not in ("cases", "voices")}, ensure_ascii=False))
