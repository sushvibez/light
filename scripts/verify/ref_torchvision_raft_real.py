#!/usr/bin/env python3
"""Real torchvision RAFT references for models/torchvision_raft_real_test.go.

    python -I scripts/verify/ref_torchvision_raft_real.py <clip> <weights dir> <out dir> [gap]

Decodes frames 0 and gap (default 1) of <clip> at 15 fps with ffmpeg (as
Light's video.ReadFrames does) and saves them as <out dir>/frame1.png,
frame2.png; then for raft_small (C_T_V2, 12 updates), raft_large
(C_T_SKHT_V2, 12 and 32 updates) loads the state_dict from <weights dir>/<download name>
(fetched there with torch.hub when missing), reads the PNGs back with
torchvision.io.read_image, applies weights.transforms() (OpticalFlow) and
runs the model in F32 on CPU. Writes into <out dir>:

  <name>.json          {"arch", "file", "frame1", "frame2", "iters"}
  <name>_input1.npy    the preprocessed frames (1, 3, H, W)
  <name>_input2.npy
  <name>_flow1.npy     the upsampled flow after the first update (1, 2, H, W)
  <name>_flowN.npy     after the last one
  <name>_image.npy     flow_to_image of the last flow (3, H, W) as float32
"""
import json, os, subprocess, sys

import numpy as np
import torch
from PIL import Image
from torchvision.io import read_image
from torchvision.models import optical_flow as of
from torchvision.utils import flow_to_image

RUNS = [("raft_small", "raft_small", of.Raft_Small_Weights.C_T_V2, 12),
        ("raft_large", "raft_large", of.Raft_Large_Weights.C_T_SKHT_V2, 12),
        ("raft_large_32", "raft_large", of.Raft_Large_Weights.C_T_SKHT_V2, 32)]


def read_frames(path, n=2, fps=15):
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h = int(info[0]), int(info[1])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-an", "-vf", f"fps={fps}:round=up",
                          "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def main():
    clip, wdir, out = sys.argv[1:4]
    gap = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    os.makedirs(out, exist_ok=True)
    frames = read_frames(clip, gap + 1)
    paths = []
    for i, f in enumerate([frames[0], frames[gap]]):
        p = os.path.abspath(os.path.join(out, f"frame{i + 1}.png"))
        Image.fromarray(f).save(p)
        paths.append(p)
    img1, img2 = read_image(paths[0]), read_image(paths[1])
    print("frames", tuple(img1.shape))
    torch.set_num_threads(os.cpu_count())
    for name, arch, wt, iters in RUNS:
        file = os.path.join(wdir, os.path.basename(wt.url))
        if not os.path.exists(file):
            torch.hub.download_url_to_file(wt.url, file)
        m = getattr(of, arch)()
        m.load_state_dict(torch.load(file, map_location="cpu"))
        m.eval()
        x1, x2 = wt.transforms()(img1[None], img2[None])
        with torch.no_grad():
            flows = m(x1, x2, num_flow_updates=iters)
        fl = flows[-1]
        np.save(os.path.join(out, name + "_input1.npy"), x1.numpy())
        np.save(os.path.join(out, name + "_input2.npy"), x2.numpy())
        np.save(os.path.join(out, name + "_flow1.npy"), flows[0].numpy())
        np.save(os.path.join(out, name + "_flowN.npy"), fl.numpy())
        np.save(os.path.join(out, name + "_image.npy"), flow_to_image(fl[0]).numpy().astype(np.float32))
        with open(os.path.join(out, name + ".json"), "w") as f:
            json.dump({"arch": arch, "file": file, "frame1": paths[0], "frame2": paths[1], "iters": iters}, f)
        mag = fl[0].pow(2).sum(0).sqrt()
        print(name, iters, "mean", float(mag.mean()), "max", float(mag.max()))


if __name__ == "__main__":
    main()
