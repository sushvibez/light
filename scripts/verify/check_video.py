#!/usr/bin/env python3
"""Probes the clips video/video_test.go's TestWriteClips writes (set
LIGHT_VIDEO_OUT) with PyAV (FFmpeg's demuxers and decoders): codec, size,
rate, frame count, and each decoded frame against the test's frames.

    python scripts/verify/check_video.py <dir>
"""
import os, sys

import av
import numpy as np


def frame(i, w=160, h=96):
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    im = np.stack([255 * x // w, 255 * y // h, np.full_like(x, 40 * i)], -1).astype(np.uint8)
    im[4:14, 4 + 3 * i:14 + 3 * i] = (250, 250, 30)
    return im


for name in ("clip.avi", "clip.gif", "clip.mp4"):
    path = os.path.join(sys.argv[1], name)
    if not os.path.exists(path):
        continue
    with av.open(path) as c:
        s = c.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
        diffs = [np.abs(f.astype(int) - frame(i)[:f.shape[0], :f.shape[1]]).mean() for i, f in enumerate(frames)]
        print(f"{name}: format {c.format.name}, codec {s.codec_context.name}, {s.codec_context.width}x"
              f"{s.codec_context.height}, rate {s.average_rate}, {len(frames)} frames decoded "
              f"(header {s.frames}), duration {float(c.duration or 0) / 1e6:.3f} s, "
              f"mean |diff| {np.mean(diffs):.2f} / 255 (max frame {np.max(diffs):.2f})")
