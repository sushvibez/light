#!/usr/bin/env python3
"""Haru-4B reference for models/haru_real_test.go: the release's own code
(github.com/higurashi-ai/Haru, haru/) on CUDA, on the real checkpoint.

    python -I scripts/verify/ref_haru_real.py <Haru checkout> <checkpoint dir> <out dir> <voice.wav> <user.wav> <f32|bf16> [first]

One offline conversation as haru/run_inference.py runs it: the voice
reference (prepare_reference: silence trimmed), the README's example card
rendered with the English template, the user's recording fed frame by
frame (padded to whole frames), DuplexSession with its defaults except
temperature 0 (greedy text; DRY on) and a fixed seed; with "first" the
model opens the conversation (speak_first). TF32 is off (the f32 run is
float32 throughout; by default PyTorch runs the codec's convolutions in
TF32 on CUDA, about 5e-4 off). Every stage is
recorded through wrappers around the release's own functions:

  ref_audio, user           the exact 24 kHz inputs
  ref_mean, ref_decoded     codec.encode of the reference (whole clip) and
                            codec.decode of those means
  card                      the card's text (meta.json) and its token ids
  embed_<i>_*               each HaruModel.embed call: tokens, model / user
                            latents (raw), masks (prompt chunks, then steps)
  hidden                    the last position's hidden state per pass (F32)
  logits                    model.logits per pass (F32, before DRY)
  head_noise, head_out      MeanFlowHead.sample's noise and output
  tokens, latents, audio    the frames (token, raw latent, decoded audio)
  enc_in / enc_mean         the codec stream's encode per user frame
  gauss                     every normal draw, in order
  *32                       ref_mean, ref_decoded, enc_mean and audio from a
                            float32 copy of the codec (as Light runs it), on
                            the same inputs (the bf16 run's codec is BF16)
"""
import json
import os
import sys
import time

import numpy as np


def main():
    src, ckpt, out, voice, userwav, which = sys.argv[1:7]
    first = len(sys.argv) > 7 and sys.argv[7] == "first"
    sys.path.insert(0, os.path.join(os.path.abspath(src), "haru"))
    import torch
    torch.set_grad_enabled(False)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from haru.audio import load_audio, prepare_reference, save_audio
    from haru.models.loaders import load_model
    from haru.prompt import card_templates, render_card, system_prompt_ids
    from haru.session import DuplexConfig, DuplexSession
    import haru.models.vibevoice_codec as vc

    dt = {"f32": torch.float32, "bf16": torch.bfloat16}[which]
    os.makedirs(out, exist_ok=True)
    t0 = time.perf_counter()
    m = load_model(ckpt, device="cuda", dtype=dt)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    card = render_card({
        "persona": "Haru is a 29-year-old nurse in Denver. She is warm, chatty and laughs easily.",
        "name": "Haru", "gender": "female", "other_name": "Sam",
        "relationship": "Old friends from high school.",
        "situation": "A phone call to catch up after a long time.",
    }, card_templates()["templates"]["en"])
    ref_audio = prepare_reference(load_audio(voice))
    user = load_audio(userwav)
    F = m.config.frame_samples
    count = max(1, -(-len(user) // F))
    user = np.pad(user, (0, count * F - len(user)))
    rec = {"ref_audio": ref_audio, "user": user,
           "card": np.array(system_prompt_ids(m.tokenizer, card), dtype=np.float32)}
    rm = m.codec.encode(torch.from_numpy(ref_audio))
    rec["ref_mean"] = rm[0].float().cpu().numpy()
    rec["ref_decoded"] = m.codec.decode(rm)[0].float().cpu().numpy()

    lists = {k: [] for k in ("hidden", "logits", "head_noise", "head_out", "enc_in", "enc_mean", "gauss")}
    embeds = []
    real_randn = torch.randn

    def randn(*a, **k):
        v = real_randn(*a, **k)
        lists["gauss"].append(v.detach().float().reshape(-1).cpu().numpy())
        return v

    orig_embed, orig_forward, orig_logits = m.embed, m.forward, m.logits

    def embed(tokens, model_latents=None, user_latents=None, model_mask=None, user_mask=None):
        e = {"tokens": tokens[0].float()}
        for k, v in (("model", model_latents), ("user", user_latents)):
            if v is not None:
                e[k] = v[0].float()
        for k, v in (("mmask", model_mask), ("umask", user_mask)):
            if v is not None:
                e[k] = v[0].float()
        embeds.append({k: v.cpu().numpy() for k, v in e.items()})
        return orig_embed(tokens, model_latents, user_latents, model_mask, user_mask)

    def forward(emb, cache):
        h = orig_forward(emb, cache)
        lists["hidden"].append(h[0, -1].float().cpu().numpy())
        return h

    def logits(hidden):
        lg = orig_logits(hidden)
        lists["logits"].append(lg[0].float().cpu().numpy())
        return lg

    m.embed, m.forward, m.logits = embed, forward, logits
    orig_sample = m.head.sample

    def sample(hidden, noise, guidance=None, steps=None):
        z = orig_sample(hidden, noise, guidance, steps)
        lists["head_noise"].append(noise[0].float().cpu().numpy())
        lists["head_out"].append(z[0].float().cpu().numpy())
        return z

    m.head.sample = sample
    orig_enc = vc.CodecStream.encode

    def enc(self, audio):
        mean = orig_enc(self, audio)
        lists["enc_in"].append(np.asarray(audio, dtype=np.float32).reshape(-1))
        lists["enc_mean"].append(mean[0, 0].float().cpu().numpy())
        return mean

    vc.CodecStream.encode = enc
    torch.randn = randn
    sess = DuplexSession(m, card, ref_audio, DuplexConfig(temperature=0.0, seed=1234, max_frames=count + 1, speak_first=first))
    times = []
    frames = [sess.start()]
    lat = [sess._latent.float().cpu().numpy()]
    for i in range(count - 1):
        frames.append(sess.step(user[i * F:(i + 1) * F]))
        lat.append(sess._latent.float().cpu().numpy())
        times.append(frames[-1].seconds)
    torch.randn = real_randn
    peak = torch.cuda.max_memory_allocated() / 2**30

    # Speed without the recording wrappers: the same session again.
    m.embed, m.forward, m.logits, m.head.sample = orig_embed, orig_forward, orig_logits, orig_sample
    vc.CodecStream.encode = orig_enc
    s2 = DuplexSession(m, card, ref_audio, DuplexConfig(temperature=0.0, seed=1234, max_frames=count + 1, speak_first=first))
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    s2.start()
    torch.cuda.synchronize()
    start_s = time.perf_counter() - t1
    clean = []
    for i in range(count - 1):
        f = s2.step(user[i * F:(i + 1) * F])
        clean.append(f.seconds)

    for k, v in lists.items():
        rec[k] = np.concatenate([x.reshape(-1) for x in v]) if k == "gauss" else np.stack(v)
    rec["tokens"] = np.array([f.token for f in frames], dtype=np.float32)
    rec["latents"] = np.stack(lat).reshape(len(frames), -1)
    rec["audio"] = np.concatenate([f.audio for f in frames])
    # The same inputs through a float32 copy of the codec.
    import copy
    c32 = copy.deepcopy(m.codec).float()
    rm32 = c32.encode(torch.from_numpy(ref_audio))
    rec["ref_mean32"] = rm32[0].float().cpu().numpy()
    rec["ref_decoded32"] = c32.decode(rm32)[0].float().cpu().numpy()
    st = vc.CodecStream(c32)
    rec["enc_mean32"] = np.stack([st.encode(torch.from_numpy(x[None]))[0, 0].float().cpu().numpy() for x in lists["enc_in"]])
    st = vc.CodecStream(c32)
    rec["audio32"] = np.concatenate([st.decode(torch.from_numpy(l.reshape(1, 1, -1)))[0].float().clamp(-1, 1).cpu().numpy()
                                     for l in rec["latents"]])
    for i, e in enumerate(embeds):
        for k, v in e.items():
            rec[f"embed_{i}_{k}"] = v
    from safetensors.numpy import save_file
    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in rec.items()}, os.path.join(out, "ref.safetensors"))
    save_audio(os.path.join(out, "reply.wav"), rec["audio"])
    text = "".join(f.text for f in frames).strip()
    meta = {"dtype": which, "frames": len(frames), "embed_calls": len(embeds), "prompt_length": sess.prompt_length,
            "card": card, "text": text, "load_s": load_s, "start_s": start_s,
            "step_ms_median": 1000 * float(np.median(clean)), "step_ms_median_recorded": 1000 * float(np.median(times)),
            "peak_gib": peak, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "speak_first": first, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "tokens": [int(f.token) for f in frames]}
    import transformers
    meta["transformers"] = transformers.__version__
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("card", "tokens")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
