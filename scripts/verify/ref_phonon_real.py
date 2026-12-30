# Reference for gradium/phonon-31m-en (Phonon S, a Pocket TTS model) with
# transformers' GradiumPhononTTSForConditionalGeneration at F32 on CPU.
#
# usage: python -I ref_phonon_real.py OUT_DIR [VOICES_DIR]
#
# For each case it writes OUT_DIR/<case>/:
#   input_ids.npy     (S,) int64 prompt ids (voice placeholders, text, audio BOS)
#   voice.npy         (125, 512) F32 voice-prompt latents
#   cond.npy          (T, 512) backbone hidden state of every generated frame
#   noise.npy         (T, 32) the Gaussian noise drawn for every frame (scaled)
#   latents.npy       (T, 32) sampled latents (normalised space)
#   eos.npy           (T,) end-of-speech logits
#   audio_latents.npy (T, 32) denormalised latents given to the codec
#   dec_tf.npy        (1, 16T, 512) codec decoder transformer output
#   audio.npy         (L,) the decoded 24 kHz waveform
#   meta.json         text, frames_after_eos, max_new_tokens, timings
# and OUT_DIR/tokens.json: tokenizer ids of a list of normalizer test strings.
import json
import math
import os
import sys
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoProcessor, GradiumPhononTTSForConditionalGeneration

REPO = "gradium/phonon-31m-en"
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.set_num_threads(int(os.environ.get("REF_THREADS", "2")))

processor = AutoProcessor.from_pretrained(REPO)
model = GradiumPhononTTSForConditionalGeneration.from_pretrained(REPO, dtype=torch.float32).eval()
codec = processor.audio_tokenizer.float().eval()

# The runtime checkpoint's own codec weights (mimi.*) against gradium/phonon-mimi.
rt = load_file(hf_hub_download(REPO, "model.safetensors"))
pm = load_file(hf_hub_download("gradium/phonon-mimi", "model.safetensors"))
pairs = [("mimi.quantizer.output_proj.weight", "latent_proj.weight"),
         ("mimi.upsample.convtr.convtr.weight", "decoder.upsample.conv.weight"),
         ("mimi.decoder.model.0.conv.weight", "decoder.decoder_seanet.layers.0.conv.weight"),
         ("mimi.decoder.model.11.conv.weight", "decoder.decoder_seanet.layers.11.conv.weight"),
         ("mimi.decoder_transformer.transformer.layers.1.linear2.weight", "decoder.decoder_transformer.layers.1.mlp.fc2.weight")]
codec_same = {a: float((rt[a].float() - pm[b].float()).abs().max()) for a, b in pairs}
print("runtime mimi vs phonon-mimi max diff:", codec_same)

voices = {"default": load_file(hf_hub_download(REPO, "default-voice.safetensors"))["speaker_wavs"][0].T.float()}
voices["easton"] = load_file(hf_hub_download("gradium/phonon-voices", "voices/LMDIYE0Oa377Qh6Z.safetensors"))["speaker_wavs"][0].T.float()

cases = [
    ("s1", "default", "Hello from Phonon, a small text to speech model that runs on a laptop.", True, 1),
    ("s2", "easton", "The quick brown fox jumps over the lazy dog, then naps in the warm afternoon sun.", True, 2),
    ("s3", "default", "Can you hear me?", True, 3),
    ("g1", "default", "Light runs this model in pure Go.", False, 0),
]

# Record what the generation loop feeds the flow head.
rec = {}
orig_sample = model.sample_latent


def sample_latent(condition, noise, num_flow_steps):
    lat = orig_sample(condition, noise, num_flow_steps)
    rec.setdefault("cond", []).append(condition[0].detach().float().numpy().copy())
    rec.setdefault("noise", []).append(noise[0].detach().float().numpy().copy())
    rec.setdefault("latents", []).append(lat[0].detach().float().numpy().copy())
    return lat


model.sample_latent = sample_latent
dec_tf = {}
codec.decoder.decoder_transformer.register_forward_hook(
    lambda mod, inp, outp: dec_tf.__setitem__("x", (outp[0] if isinstance(outp, tuple) else getattr(outp, "last_hidden_state", outp)).detach().float().numpy()))

for name, voice, text, sample, seed in cases:
    rec.clear()
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    conv = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": text}]}]
    inputs = processor.apply_chat_template(conv, tokenize=True, return_dict=True, add_generation_prompt=True,
                                           processor_kwargs={"audio_prompt_latents": [voices[voice]]})
    torch.manual_seed(seed)
    t0 = time.time()
    with torch.no_grad():
        o = model.generate(**inputs, do_sample=sample, output_scores=True)
    t_gen = time.time() - t0
    t0 = time.time()
    wav = processor.decode(o.audio_latents, o.audio_latents_mask)[0]
    t_dec = time.time() - t0
    ids = inputs["input_ids"][0].numpy().astype(np.int64)
    np.save(os.path.join(d, "input_ids.npy"), ids)
    np.save(os.path.join(d, "voice.npy"), voices[voice].numpy().astype(np.float32))
    for k in ("cond", "noise", "latents"):
        np.save(os.path.join(d, k + ".npy"), np.stack(rec[k]).astype(np.float32))
    np.save(os.path.join(d, "eos.npy"), torch.stack(o.scores)[:, 0].float().numpy())
    n = int(o.audio_latents_mask[0].sum())
    np.save(os.path.join(d, "audio_latents.npy"), o.audio_latents[0, :n].float().numpy())
    np.save(os.path.join(d, "dec_tf.npy"), dec_tf["x"])
    np.save(os.path.join(d, "audio.npy"), wav.float().numpy())
    import soundfile as sf
    sf.write(os.path.join(d, "ref.wav"), wav.float().numpy(), 24000)
    num_text = int((~torch.isin(inputs["input_ids"][0], torch.tensor([4, 5, 6]))).sum())
    meta = {"text": text, "voice": voice, "sample": sample, "seed": seed, "frames": n,
            "frames_after_eos": int(inputs["frames_after_eos"][0]),
            "max_new_tokens": math.ceil((num_text / 3 + 2) * model.config.frame_rate),
            "temperature": model.generation_config.temperature, "eos_threshold": model.generation_config.eos_threshold,
            "gen_s": t_gen, "dec_s": t_dec, "audio_s": len(wav) / 24000, "threads": torch.get_num_threads(),
            "codec_weight_diff": codec_same}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    print(name, json.dumps({k: meta[k] for k in ("frames", "frames_after_eos", "max_new_tokens", "gen_s", "dec_s", "audio_s")}), flush=True)

tests = ["hello world", "Wait... what?", "Prices: $5, (approx) ; ok", "\u201cQuoted\u201d text \u2014 dash", "it's \u2018fine\u2019",
         "Na\u00efve caf\u00e9 \u00e0 la carte", "x   y\tz", "Done!'", "a 3.5 km run , then rest .", "time 10:30 or note: this",
         "H\u2082O and x\u00b2", "\u00e9cole", "Is it 42", "  spaces around  ", "Ok \" \"", "end with quote\"\"", "tom & jerry @ 5pm #1",
         "Hello from Phonon."]
tok = processor.tokenizer
json.dump([{"text": s, "ids": tok.encode(s, add_special_tokens=False),
            "norm": tok.backend_tokenizer.normalizer.normalize_str(s)} for s in tests],
          open(os.path.join(out, "tokens.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("REF DONE")
