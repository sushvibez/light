"""Real-weight reference for Light's ACE Music streaming windows.

Renders 800 fixed music tokens (32 s) window by window with the release's
own pieces, in the order of pipeline.render_ready / render_window with
every token written: Timeline.next_window / reference / accept / finish,
AceMusicFlashDiT.generate per window (the song's seed in every window, the
256-frame overlap with a 16-frame redo, midpoint, bfloat16 encoders) and
AceMusicFlashAudioDecoder per window (its float16 network, the first-piece
decode included).

Records, per window, the reference it continued and the latents it wrote;
the song's latents and its audio.

Usage: python -I ref_ace_music_stream_real.py <ace-music-code-dir> <release-dir> <out-dir> [cuda|cpu]
"""

import json
import os
import sys
from pathlib import Path

os.environ["ACEMUSIC_ENCODER_BITS"] = "0"  # keep the text encoders in bfloat16, as Light does

import numpy as np
import torch

code, release, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
device = torch.device(sys.argv[4] if len(sys.argv) > 4 else ("cuda" if torch.cuda.is_available() else "cpu"))
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(code))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from acemusic import timeline as tl  # noqa: E402
from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder  # noqa: E402
from acemusic.backend.pytorch.dit import AceMusicFlashDiT  # noqa: E402

CAPTION = "An upbeat synth-pop song with a driving beat, bright synth leads and clear female vocals"
LYRICS = "[verse]\nCity lights are calling me\nRunning through the summer heat\n\n[chorus]\nWe are young, we are free\nDancing in the electric street\n"
FRAMES, SEED, STEPS, SAMPLER, REDO = 800, 20261227, 8, "midpoint", 16
gen = torch.Generator().manual_seed(4321)
music = torch.randint(0, 32768, (FRAMES,), generator=gen).tolist()
condition = dict(caption=CAPTION, lyrics=LYRICS, duration_seconds=FRAMES / 25, bpm=118, timesignature="4",
                 keyscale="A minor", vocal_language="en")

dit = AceMusicFlashDiT(release / "dit", device)
decoder = AceMusicFlashAudioDecoder(release / "decoder", device)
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
        k = len(windows)
        reference = timeline.reference(window)
        latent, metrics = dit.generate(music[window.start : window.end], condition,
                                       torch.from_numpy(reference).to(device), seed=SEED, redo=window.redo,
                                       steps=STEPS, sampler=SAMPLER)
        latent = latent.float().cpu().numpy()
        np.save(out / f"window{k}_reference.npy", reference.astype(np.float32))
        np.save(out / f"window{k}_latent.npy", latent)
        if (window.start == 0 and window.overlap == 0 and window.stable_pcm_end > 0
                and timeline.committed == 0 and not len(timeline.pending)):
            first = next(decoder.iter_pcm(torch.from_numpy(latent).to(device), start_sample=0)).float().cpu().numpy()
            first = first[: window.stable_pcm_end]
            append(0, first)
            timeline.first_packet_latent = latent[: len(first) // tl.SAMPLES_PER_FRAME].copy()
            timeline.committed = len(first)
        start = timeline.committed - window.start * tl.SAMPLES_PER_FRAME
        pcm = decoder.decode(torch.from_numpy(latent).to(device), start_sample=start).float().cpu().numpy()
        append(*timeline.accept(window, latent, pcm, pcm_start=start, codec_tail=0))
        windows.append({"start": window.start, "end": window.end, "overlap": window.overlap, "redo": window.redo,
                        "final": window.final})
        print("window", windows[-1], f"{metrics.get('seconds', 0):.1f} s", "rms", float(np.sqrt((latent**2).mean())))

np.save(out / "music.npy", np.array(music, np.int64))
np.save(out / "latent.npy", timeline.latent.astype(np.float32))
np.save(out / "pcm.npy", song.astype(np.float32))
(out / "case.json").write_text(json.dumps({"condition": condition, "seed": SEED, "steps": STEPS, "sampler": SAMPLER,
                                           "redo": REDO, "windows": windows}, ensure_ascii=False))
print("song:", song.shape, "rms", float(np.sqrt((song**2).mean())))
