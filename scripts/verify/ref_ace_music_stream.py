"""Tiny-weight reference for Light's ACE Music streaming windows.

Renders a song of 800 music tokens window by window with the ACE Music V1
Flash code's own pieces (Apache-2.0): AceMusicFlashDiT.generate for every
window (its seeded noise, the reference overlap and the redo blend), the
Timeline's next_window / reference / accept / finish, and
AceMusicFlashAudioDecoder for each window's audio, in the order of
pipeline.render_ready and render_window (the first-piece decode included),
with every music token already written. The DiT and decoder are the tiny
random ones of ref_ace_music_dit.py and ref_ace_music_decoder.py; the text
condition is the tiny encoders' hidden states of their dit-case, so the
DiT's own tokenizer is not needed.

Records the windows, the song's latents, and every 97th stereo sample of
the song's audio (the whole song would be 12 MB).

Usage: python -I ref_ace_music_stream.py <ace-music-code-dir> <tiny-dir> <out-dir>
"""

import json
import os
import sys
from pathlib import Path

os.environ["ACEMUSIC_COMPILE"] = "0"

import numpy as np
import torch
from safetensors.torch import load_file

code, tiny, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(code))
from acemusic import timeline as tl  # noqa: E402
from acemusic.backend.pytorch import dit_tower  # noqa: E402
from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder  # noqa: E402
from acemusic.backend.pytorch.dit import AceMusicFlashDiT  # noqa: E402
from acemusic.backend.pytorch.dit_model import FlowText2Music  # noqa: E402


def lenient_refiner(layers, state, bidirectional):
    """dit_tower._load_refiner_buffers without the release's fixed (16, 2048) shape."""
    names = ("refiner_key", "refiner_value", "refiner_scale")
    if not any(key.rsplit(".", 1)[-1] in names for key in state):
        return False
    for index in range(18, 24):
        for name in names:
            layers[index].register_buffer(name, state[f"layers.{index}.{name}"])
    return True


dit_tower._load_refiner_buffers = lenient_refiner
device = torch.device("cpu")
config = json.loads((tiny / "dit" / "config.json").read_text())
tensors = load_file(str(tiny / "dit" / "weights.safetensors"))
kernels = dit_tower.load_kernels(device)


def load_tower(prefix, norm, spec):
    sub = {k.removeprefix(prefix): tensors.pop(k) for k in tuple(tensors) if k.startswith(prefix)}
    return dit_tower.Tower(spec, sub, tensors.pop(norm), device, bidirectional=True, kernels=kernels)


for key in tuple(tensors):
    if key.startswith(("prompt_encoder.", "lyrics_encoder.")) or key in ("prompt_null_emb", "lyrics_null_emb"):
        tensors.pop(key)
backbone = load_tower("model.transformer.", "model.final_norm.weight", config["tower"])
silence = tensors.pop("silence_latents")[0]
state = {k.removeprefix("model."): v for k, v in tensors.items()}
model = FlowText2Music(config["tower"]["hidden_size"], config["text_tower"]["hidden_size"], state)
model.load_state_dict(state, strict=True, assign=True)
model.transformer = backbone
model = model.eval().requires_grad_(False)

case = tiny / "dit-case"
prompt = torch.from_numpy(np.load(case / "prompt_h.npy"))[None]
lyric = torch.from_numpy(np.load(case / "lyric_h.npy"))[None]

# AceMusicFlashDiT as its __init__ leaves it, minus the tokenizer and text
# encoders: _conditions hands back the tiny encoders' hidden states.
dit = AceMusicFlashDiT.__new__(AceMusicFlashDiT)
dit.device = device
dit.settings = config["sampler"]
dit.patch = 1
dit.silence = silence
dit.model = model
dit.forward = model
dit.gdn_backend = dit.conv_backend = None
dit._conditions = lambda condition: ((prompt, lyric), {"prompt": True, "lyric": True})
decoder = AceMusicFlashAudioDecoder(tiny / "decoder", "cpu")

FRAMES, SEED, STEPS, SAMPLER, REDO = 800, 2**33 + 5, 2, "midpoint", 16
gen = torch.Generator().manual_seed(11)
vocab = state["embeddings.ace_music_token_embed.weight"].shape[0]
music = torch.randint(0, vocab, (FRAMES,), generator=gen).tolist()

timeline = tl.Timeline(REDO)
song = np.empty((0, 2), np.float32)
windows = []


def append(begin, pcm):
    global song
    assert begin == len(song), (begin, len(song))
    song = np.concatenate((song, pcm))


with torch.inference_mode():
    while True:
        window = timeline.next_window(FRAMES, True)
        if not window:
            append(*timeline.finish())
            break
        reference = timeline.reference(window)
        latent, _ = dit.generate(music[window.start : window.end], {}, torch.from_numpy(reference), seed=SEED,
                                 redo=window.redo, steps=STEPS, sampler=SAMPLER)
        latent = latent.float().numpy()
        start = 0
        if (window.start == 0 and window.overlap == 0 and window.stable_pcm_end > 0
                and timeline.committed == 0 and not len(timeline.pending)):
            first = next(decoder.iter_pcm(torch.from_numpy(latent), start_sample=0)).numpy()[: window.stable_pcm_end]
            append(0, first)
            timeline.first_packet_latent = latent[: len(first) // tl.SAMPLES_PER_FRAME].copy()
            timeline.committed = len(first)
        start = timeline.committed - window.start * tl.SAMPLES_PER_FRAME
        pcm = decoder.decode(torch.from_numpy(latent), start_sample=start).float().numpy()
        append(*timeline.accept(window, latent, pcm, pcm_start=start, codec_tail=0))
        windows.append({"start": window.start, "end": window.end, "overlap": window.overlap, "redo": window.redo,
                        "final": window.final})
        print("window", windows[-1], "latent rms", float(np.sqrt((latent**2).mean())))

np.save(out / "music.npy", np.array(music, np.int32))
np.save(out / "latent.npy", timeline.latent.astype(np.float32))
np.save(out / "pcm_every97.npy", np.ascontiguousarray(song[::97]).astype(np.float32))
(out / "case.json").write_text(json.dumps({"frames": FRAMES, "seed": SEED, "steps": STEPS, "sampler": SAMPLER,
                                           "redo": REDO, "samples": len(song), "stride": 97, "windows": windows}))
print("song:", song.shape, "rms", float(np.sqrt((song**2).mean())))
