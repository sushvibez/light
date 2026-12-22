"""Real-weight reference for Light's ACE Music V1 Flash port.

Runs the release's own PyTorch code on the real weights and records:

- lm/: the looped language model (load_looped_model, depth 2, float32) on a
  fixed chat prompt, plan and 48 music tokens, teacher forced: the token ids
  and the logits of the last 24 positions;
- dit/: the DiT's whole-song pass (AceMusicFlashDiT.generate, full_context,
  the release's seeded noise, midpoint, bfloat16 encoders) over 300 fixed
  music tokens: the condition, the tokens and the latents, for 16 and for 2
  solver intervals;
- decoder/: the decoder (AceMusicFlashAudioDecoder.decode) on the 16-interval
  latents: 48 kHz stereo samples.

Usage: python -I ref_ace_music_real.py <ace-music-code-dir> <release-dir> <out-dir> [cuda|cpu]
"""

import json
import os
import sys
from pathlib import Path

os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"
os.environ["ACEMUSIC_ENCODER_BITS"] = "0"  # keep the text encoders in bfloat16, as Light does

import numpy as np
import torch

code, release, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
device = torch.device(sys.argv[4] if len(sys.argv) > 4 else ("cuda" if torch.cuda.is_available() else "cpu"))
sys.path.insert(0, str(code))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from acemusic.lm import contract  # noqa: E402

CAPTION = "An upbeat synth-pop song with a driving beat, bright synth leads and clear female vocals"
LYRICS = "[verse]\nCity lights are calling me\nRunning through the summer heat\n\n[chorus]\nWe are young, we are free\nDancing in the electric street\n"
PLAN = ("<think>\nbpm: 118\ncaption: An upbeat synth-pop song with a driving beat, bright synth leads and clear female\n"
        "  vocals.\nduration: 30\nkeyscale: A minor\nlanguage: en\ntimesignature: '4'\n</think>")
gen = torch.Generator().manual_seed(1234)
MUSIC_LM = torch.randint(0, 32768, (48,), generator=gen).tolist()
MUSIC_DIT = torch.randint(0, 32768, (300,), generator=gen).tolist()
SEED = 20261222

# 1. The language model.
(out / "lm").mkdir(parents=True, exist_ok=True)
from transformers import AutoTokenizer  # noqa: E402

from acemusic.backend.pytorch.lm_transformers import load_looped_model  # noqa: E402

tok = AutoTokenizer.from_pretrained(release / "lm", local_files_only=True)
chat = contract.build_chat_prompt(contract.prepare_user_prompt(CAPTION, LYRICS) + "\n\n# Reference\nnone\nuse_abc: false")
text = chat + PLAN + "\n\n" + "".join(f"<|{t:05d}|>" for t in MUSIC_LM)
ids = tok(text, add_special_tokens=False).input_ids
model, _ = load_looped_model(release / "lm", device=device, dtype=torch.float32)
model.to(device)  # the loop's buffers start on the CPU (the release's LM moves the model too)
with torch.inference_mode():
    logits = model(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0, -24:].float().cpu()
np.save(out / "lm" / "ids.npy", np.array(ids, np.int64))
np.save(out / "lm" / "logits.npy", logits.numpy())
(out / "lm" / "case.json").write_text(json.dumps({"text": text, "positions": 24}, ensure_ascii=False))
print("lm:", len(ids), "tokens; last argmax", logits.argmax(-1)[-8:].tolist())
del model
import gc  # noqa: E402

gc.collect()  # the looped model holds reference cycles; free it before the DiT loads
if device.type == "cuda":
    torch.cuda.empty_cache()

# 2. The DiT, whole song.
(out / "dit").mkdir(parents=True, exist_ok=True)
from acemusic.backend.pytorch.dit import AceMusicFlashDiT  # noqa: E402

condition = dict(caption=CAPTION, lyrics=LYRICS, duration_seconds=len(MUSIC_DIT) / 25, bpm=118,
                 timesignature="4", keyscale="A minor", vocal_language="en")
dit = AceMusicFlashDiT(release / "dit", device)
empty = np.empty((0, 128), np.float32)
latents = {}
for steps in (16, 2):
    latent, metrics = dit.generate(MUSIC_DIT, condition, empty, seed=SEED, redo=0, steps=steps, scale=1.0,
                                   sampler="midpoint", full_context=True)
    latents[steps] = torch.as_tensor(latent).float().cpu()
    np.save(out / "dit" / f"latent{steps}.npy", latents[steps].numpy())
    print(f"dit {steps} steps:", tuple(latents[steps].shape), "rms", float(latents[steps].pow(2).mean().sqrt()),
          f"{metrics.get('seconds', 0):.1f} s")
np.save(out / "dit" / "music.npy", np.array(MUSIC_DIT, np.int64))
(out / "dit" / "case.json").write_text(json.dumps({"condition": condition, "seed": SEED, "sampler": "midpoint"},
                                                   ensure_ascii=False))
del dit
if device.type == "cuda":
    torch.cuda.empty_cache()

# 3. The decoder, on the reference's own latents.
(out / "decoder").mkdir(parents=True, exist_ok=True)
from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder  # noqa: E402

dec = AceMusicFlashAudioDecoder(release / "decoder", device)
with torch.inference_mode():
    pcm = dec.decode(latents[16].to(device)).float().cpu()
np.save(out / "decoder" / "pcm.npy", pcm.numpy())
print("decoder:", tuple(pcm.shape), "rms", float(pcm.pow(2).mean().sqrt()))
