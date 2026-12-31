#!/usr/bin/env python3
"""TinyASR reference for models/tinyasr_test.go and models/tinyasr_real_test.go:
the release's own Rust library (github.com/dkaraush/tinyasr, Apache 2.0) at a
pinned commit, built with a small dump module added inside its model module
(it reads the crate's private stages: front end, encoder, searches, stream).

    python -I scripts/verify/ref_tinyasr_real.py build <work_dir>
    python -I scripts/verify/ref_tinyasr_real.py fixture <work_dir> <fixture_dir>
    python -I scripts/verify/ref_tinyasr_real.py real <work_dir> <out_dir> <pack> <lang>:<clip.wav> ...

build: fetches the crate's sources (not its 2 GB of models), adds the dump
module and builds it (cargo, release).

fixture: runs the dump on make_tinyasr_fixture.py's tiny models (both
languages, f32 and quantized files) into <fixture_dir>/ref/<case>/.

real: downloads TelegramMessenger/TinyASR's checkpoints/float32/<pack>
(config.json, model.safetensors or model.dequantized.safetensors,
tokens.json) and models/<pack>.tzf.gz; writes the float32 weights as an f32
.tzf (export_tzf.py's layout with the pack's settings and pieces) and the
runtime pack unzipped, then per clip and language dumps
  <out_dir>/<pack>/<clip>-f32/   the float32 checkpoint
  <out_dir>/<pack>/<clip>-q/     the int4 pack on the library's f32 path
                                 (TINYASR_INT8=0: dequantized weights)
  <out_dir>/<pack>/<clip>-int/   the int4 pack on its default integer path
                                 (int8 activations), tokens only
Each dump directory holds feats.f32 (frames x 80), embed.f32 (front end with
the language vector), enc.f32 (encoder output at 25 Hz), stream_enc.f32 (the
streaming pass's encoder output), audio.f32 (the 16 kHz samples) and ref.json
(frames, greedy / beam-4 / streaming tokens, the beam text, word times,
seconds per pass at 1 and 4 threads). Clips are 16 kHz WAVs (any width or
rate is converted to 16 kHz mono f32, scipy's resample_poly).
"""
import gzip
import json
import os
import shutil
import struct
import subprocess
import sys
import wave

import numpy as np

COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
REPO = "https://github.com/dkaraush/tinyasr"
SRC_FILES = ["Cargo.toml", "src/compat.rs", "src/context.rs", "src/fbank.rs", "src/ffi.rs", "src/file.rs",
             "src/kernels.rs", "src/lib.rs", "src/lid/mod.rs", "src/lid/gemm.rs", "src/lid/ffi.rs", "src/model.rs",
             "src/no_std_runtime.rs", "src/onnx.rs", "src/par.rs", "src/pool.rs", "src/session.rs", "src/text.rs",
             "src/tinypar.rs", "src/vad.rs", "src/zapformer.rs"]

DUMP_RS = r'''
//! Reference dump for Light's port (added by scripts/verify/ref_tinyasr_real.py).
use super::*;
use std::io::Write;

fn write_f32(path: &str, v: &[f32]) {
    let mut f = std::fs::File::create(path).unwrap();
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v { b.extend_from_slice(&x.to_le_bytes()); }
    f.write_all(&b).unwrap();
}

fn toks(t: &[Token]) -> String {
    let parts: Vec<String> = t.iter().map(|k| format!("{{\"id\":{},\"frame\":{},\"logp\":{}}}", k.id, k.frame, k.logp)).collect();
    format!("[{}]", parts.join(","))
}

fn esc(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

fn timed<R>(threads: usize, reps: usize, f: impl Fn() -> R) -> f64 {
    let exec = if threads > 1 { Some(std::sync::Arc::new(crate::par::Exec::Pool(crate::par::Pool::new(threads)))) } else { None };
    crate::par::enter(exec.as_ref(), || { let _ = f(); });
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        crate::par::enter(exec.as_ref(), || { let _ = f(); });
        crate::pool::clear();
    }
    t0.elapsed().as_secs_f64() / reps as f64
}

/// dump MODEL.tzf AUDIO.f32 LANG OUT_DIR [REPS] [FULL] [VAD.onnx]: FULL 0 writes tokens only; with VAD also the
/// library's file pipeline text.
pub fn main_entry(args: &[String]) {
    let model = Model::from_bytes(&std::fs::read(&args[0]).unwrap()).unwrap();
    let raw = std::fs::read(&args[1]).unwrap();
    let audio: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let lang: usize = args[2].parse().unwrap();
    let out = &args[3];
    let reps: usize = args.get(4).map_or(0, |s| s.parse().unwrap());
    let full_dump = args.get(5).map_or(true, |s| s != "0");
    std::fs::create_dir_all(out).unwrap();
    let t = Fbank::num_frames(audio.len());
    let feats = Fbank::new().frames(&audio, 0, t);
    let emb = model.embed.as_ref().unwrap();
    let (rows, tc) = emb.convs(&feats, t, 3);
    let x = emb.convnext(&rows, tc + 6);
    let mut e = emb.finish(&x, tc);
    let lv = &model.lang_vec[lang];
    e.chunks_exact_mut(lv.len()).for_each(|r| add(r, lv));
    let (enc, te) = model.encode_full(&feats, t, lang);
    let greedy = model.search(&enc, te, lang, 1, false, None);
    let beam = model.search(&enc, te, lang, 4, false, None);
    let free = model.full(&audio, lang, 4, false, None);
    assert!(free.len() == beam.len() && free.iter().zip(&beam).all(|(a, b)| a.id == b.id), "free run differs from beam on enc");
    let mut st = model.stream(lang);
    st.keep_enc = true;
    let mut stoks = Vec::new();
    for c in audio.chunks(2560) { stoks.extend(st.accept(c)); }
    stoks.extend(st.finish());
    let li = &model.langs[lang];
    let ws = crate::text::units(crate::text::words(&model.pieces, &beam, 0.0), li.units);
    let sp = crate::text::spans(&ws, 0.0, |_| None);
    let mut text = String::new();
    let mut words = Vec::new();
    for (i, (w, (a, b))) in ws.iter().zip(&sp).enumerate() {
        let s = crate::text::show_quotes(w.w.clone(), li);
        if i > 0 && !w.join { text.push(' '); }
        text.push_str(&s);
        words.push(format!("{{\"text\":\"{}\",\"start\":{},\"end\":{},\"join\":{}}}", esc(&s), a, b, w.join));
    }
    let dim = enc.len() / te.max(1);
    let mut timing = String::new();
    if reps > 0 {
        let sec = audio.len() as f64 / 16000.0;
        let mut parts = Vec::new();
        for th in [1usize, 4] {
            let b4 = timed(th, reps, || model.full(&audio, lang, 4, false, None));
            let g1 = timed(th, reps, || model.full(&audio, lang, 1, false, None));
            parts.push(format!("\"t{th}\":{{\"beam4_s\":{b4},\"greedy_s\":{g1},\"audio_s\":{sec}}}"));
        }
        timing = format!(",\"timing\":{{{}}}", parts.join(","));
    }
    if full_dump {
        write_f32(&format!("{out}/feats.f32"), &feats);
        write_f32(&format!("{out}/embed.f32"), &e);
        write_f32(&format!("{out}/enc.f32"), &enc);
        write_f32(&format!("{out}/stream_enc.f32"), &st.enc);
    }
    // the library's own file pipeline (Silero VAD pieces, end of sentence), as a user of it sees the text
    let mut lib = String::new();
    if let Some(vad) = args.get(6) {
        let ms = crate::Models::load_file(&args[0], vad).unwrap();
        let mut tr = crate::Transcription::new(&ms, &li.code, 4).unwrap();
        tr.push(&audio);
        tr.finish();
        let mut lt = String::new();
        let mut lw = Vec::new();
        for ws in tr {
            for w in ws {
                if !lt.is_empty() && !w.join { lt.push(' '); }
                lt.push_str(&w.text);
                lw.push(format!("{{\"text\":\"{}\",\"start\":{},\"end\":{}}}", esc(&w.text), w.start, w.end));
            }
        }
        lib = format!(",\"lib_text\":\"{}\",\"lib_words\":[{}]", esc(&lt), lw.join(","));
    }
    let js = format!(
        "{{\"lang\":{lang},\"code\":\"{}\",\"frames\":{t},\"enc_frames\":{te},\"enc_dim\":{dim},\"greedy\":{},\"beam\":{},\"stream\":{},\"stream_enc_frames\":{},\"text\":\"{}\",\"words\":[{}],\"pieces\":{}{timing}{lib}}}",
        esc(&li.code), toks(&greedy), toks(&beam), toks(&stoks), st.enc.len() / dim.max(1), esc(&text), words.join(","), model.pieces.len());
    std::fs::write(format!("{out}/ref.json"), js).unwrap();
    println!("{out}: {t} frames, {te} enc frames, greedy {} beam {} stream {} tokens: {}", greedy.len(), beam.len(), stoks.len(), text);
}
'''

BIN_RS = r'''
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    tinyasr::dump::main_entry(&args);
}
'''


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def build(work):
    src = os.path.join(work, "tinyasr")
    if not os.path.exists(os.path.join(src, "Cargo.toml")):
        os.makedirs(src, exist_ok=True)
        import urllib.request
        for f in SRC_FILES:
            url = f"https://raw.githubusercontent.com/dkaraush/tinyasr/{COMMIT}/{f}"
            p = os.path.join(src, f)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with urllib.request.urlopen(url) as r, open(p, "wb") as o:
                o.write(r.read())
    model_rs = os.path.join(src, "src", "model.rs")
    s = open(model_rs, encoding="utf-8").read()
    if "mod dump;" not in s:
        s += '\n#[path = "dump.rs"]\npub mod dump;\n'
        open(model_rs, "w", encoding="utf-8").write(s)
    open(os.path.join(src, "src", "dump.rs"), "w", encoding="utf-8").write(DUMP_RS)
    lib = os.path.join(src, "src", "lib.rs")
    s = open(lib, encoding="utf-8").read()
    if "pub use model::dump;" not in s:
        s += "\npub use model::dump;\n"
        open(lib, "w", encoding="utf-8").write(s)
    os.makedirs(os.path.join(src, "src", "bin"), exist_ok=True)
    open(os.path.join(src, "src", "bin", "tinyasr_dump.rs"), "w", encoding="utf-8").write(BIN_RS)
    run(["cargo", "build", "--release", "--bin", "tinyasr_dump"], cwd=src)
    return os.path.join(src, "target", "release", "tinyasr_dump")


def dump(binary, model, audio, lang, out, reps=0, full=True, env=None, vad=None):
    e = dict(os.environ)
    e.update(env or {})
    run([binary, model, audio, str(lang), out, str(reps), "1" if full else "0"] + ([vad] if vad else []), env=e)


def fixture(work, fdir):
    binary = build(work)
    audio = os.path.join(fdir, "audio.f32")
    for kind in ("tdt", "rnnt"):
        for lang in (0, 1):
            dump(binary, os.path.join(fdir, kind, "model.tzf"), audio, lang, os.path.join(fdir, "ref", f"{kind}-f32-l{lang}"))
            dump(binary, os.path.join(fdir, kind, "model-q.tzf"), audio, lang, os.path.join(fdir, "ref", f"{kind}-q-l{lang}"),
                 env={"TINYASR_INT8": "0"})


SKIP = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder")


def f32_tzf(folder, out):
    """export_tzf.py's layout (all tensors f32) with the pack's own format tag, settings, text settings and pieces."""
    from safetensors.numpy import load_file
    cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
    wp = os.path.join(folder, "model.safetensors")
    if not os.path.exists(wp):
        wp = os.path.join(folder, "model.dequantized.safetensors")
    t = load_file(wp)
    toks = json.load(open(os.path.join(folder, "tokens.json"), encoding="utf-8"))
    rc, text = cfg["runtime_config"], cfg.get("text_config", {})
    # A pack whose languages all write one piece block (pl-cs-sk) keeps only
    # the shared and first-block rows in its checkpoint; its runtime pack
    # fills the other blocks ("<unused>" pieces) with zero rows and a -10000
    # bias, and the library wants every block there.
    full = rc["shared"] + rc["n_langs"] * rc["lang_size"]
    rows = t["joiner.output_linear.weight"].shape[0]
    if rows == rc["shared"] + rc["lang_size"] < full and len(toks) >= full:
        pad = full - rows
        for k in ("decoder.embedding.weight", "joiner.output_linear.weight"):
            t[k] = np.concatenate([t[k], np.zeros((pad,) + t[k].shape[1:], np.float32)])
        t["joiner.output_linear.bias"] = np.concatenate([t["joiner.output_linear.bias"], np.full(pad, -10000, np.float32)])
    with open(out, "wb") as f:
        f.write(cfg["format"].encode())
        f.write(struct.pack("<I", len(rc)))
        for k, v in rc.items():
            b = k.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<i", int(v)))
        f.write(struct.pack("<I", len(text)))
        for k, v in text.items():
            b, s = k.encode(), v.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<H", len(s)) + s)
        items = [(k, v) for k, v in t.items() if not k.startswith(SKIP) and v.dtype == np.float32]
        f.write(struct.pack("<I", len(items)))
        for k, v in items:
            b = k.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<BB", 0, v.ndim))
            f.write(struct.pack(f"<{v.ndim}I", *v.shape))
            f.write(b"\0" * (-f.tell() % 4))
            f.write(np.ascontiguousarray(v, dtype="<f4").tobytes())
        f.write(struct.pack("<I", len(toks)))
        for p in toks:
            b = p.encode()
            f.write(struct.pack("<H", len(b)) + b)


def read_audio(path):
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    else:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2 ** 31
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if sr != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g)
    return x.astype(np.float32)


def real(work, out, pack, clips):
    from huggingface_hub import hf_hub_download, list_repo_files
    binary = build(work)
    repo = "TelegramMessenger/TinyASR"
    files = [f for f in list_repo_files(repo) if f.startswith(f"checkpoints/float32/{pack}/")
             and f.rsplit("/", 1)[-1] in ("config.json", "model.safetensors", "model.dequantized.safetensors", "tokens.json")]
    folder = None
    for f in files:
        folder = os.path.dirname(hf_hub_download(repo, f))
    gz = hf_hub_download(repo, f"models/{pack}.tzf.gz")
    vad = os.path.join(work, "silero_vad.onnx")
    if not os.path.exists(vad):
        with gzip.open(hf_hub_download(repo, "models/silero_vad.onnx.gz")) as g, open(vad, "wb") as o:
            shutil.copyfileobj(g, o)
    pdir = os.path.join(out, pack)
    os.makedirs(pdir, exist_ok=True)
    tz32, tzq = os.path.join(pdir, "f32.tzf"), os.path.join(pdir, "q.tzf")
    if not os.path.exists(tz32):
        f32_tzf(folder, tz32)
    if not os.path.exists(tzq):
        with gzip.open(gz) as g, open(tzq, "wb") as o:
            shutil.copyfileobj(g, o)
    meta = {"pack": pack, "folder": folder, "tzf_gz": gz, "clips": {}}
    for spec in clips:
        lang, path = spec.split(":", 1)
        name = os.path.splitext(os.path.basename(path))[0]
        x = read_audio(path)
        d = os.path.join(pdir, name)
        os.makedirs(d, exist_ok=True)
        apath = os.path.join(d, "audio.f32")
        x.astype("<f4").tofile(apath)
        cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
        codes = [cfg["text_config"][f"lang.{k}"] for k in range(cfg["runtime_config"]["n_langs"])]
        li = codes.index(lang)
        dump(binary, tz32, apath, li, d + "-f32", reps=3)
        dump(binary, tzq, apath, li, d + "-q", reps=3, env={"TINYASR_INT8": "0"})
        dump(binary, tzq, apath, li, d + "-int", reps=3, full=False, vad=vad)
        meta["clips"][name] = {"lang": lang, "index": li, "seconds": len(x) / 16000, "source": path}
    json.dump(meta, open(os.path.join(pdir, "meta.json"), "w"), indent=2)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        print(build(sys.argv[2]))
    elif mode == "fixture":
        fixture(sys.argv[2], sys.argv[3])
    elif mode == "real":
        real(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    else:
        sys.exit(__doc__)
