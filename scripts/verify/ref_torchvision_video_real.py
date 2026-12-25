#!/usr/bin/env python3
"""Real torchvision video classifier references for models/torchvision_video_real_test.go.

    python -I scripts/verify/ref_torchvision_video_real.py <clip> <weights dir> <out dir> [arch ...]

For each architecture (default: all of ENUMS) loads the KINETICS400_V1
state_dict from <weights dir>/<download name> (fetched there
with torch.hub when missing), decodes the first 16 frames of <clip> at
15 fps with ffmpeg exactly as Light's video.ReadFrames does (fps=15:round=up,
rgb24), applies weights.transforms() (VideoClassification) to them as a
uint8 (T, C, H, W) tensor, runs the model in F32 on CPU and writes into
<out dir>:

  <arch>.json      {"arch", "file", "clip", "fps", "frames", "logits", "top5": [[class, label, prob]]}
  <arch>_input.npy the preprocessed clip (1, 3, T, H, W)
"""
import json, os, subprocess, sys

import numpy as np
import torch
from torchvision.models import video as tvv

FPS, FRAMES = 15, 16
ENUMS = {"r3d_18": tvv.R3D_18_Weights, "mc3_18": tvv.MC3_18_Weights,
         "r2plus1d_18": tvv.R2Plus1D_18_Weights, "s3d": tvv.S3D_Weights,
         "swin3d_t": tvv.Swin3D_T_Weights, "swin3d_s": tvv.Swin3D_S_Weights, "swin3d_b": tvv.Swin3D_B_Weights,
         "mvit_v1_b": tvv.MViT_V1_B_Weights, "mvit_v2_s": tvv.MViT_V2_S_Weights}


def read_frames(path):
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h = int(info[0]), int(info[1])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-an", "-vf", f"fps={FPS}:round=up",
                          "-frames:v", str(FRAMES), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True, check=True).stdout
    return torch.from_numpy(np.frombuffer(raw, np.uint8).copy().reshape(-1, h, w, 3))


def main():
    clip, wdir, out = sys.argv[1:4]
    archs = sys.argv[4:] or list(ENUMS)
    os.makedirs(out, exist_ok=True)
    frames = read_frames(clip)
    print("frames", tuple(frames.shape))
    torch.set_num_threads(os.cpu_count())
    for arch in archs:
        wt = ENUMS[arch].KINETICS400_V1
        file = os.path.join(wdir, os.path.basename(wt.url))
        if not os.path.exists(file):
            torch.hub.download_url_to_file(wt.url, file)
        m = getattr(tvv, arch)()
        m.load_state_dict(torch.load(file, map_location="cpu"))
        m.eval()
        x = wt.transforms()(frames.permute(0, 3, 1, 2)).unsqueeze(0)
        with torch.no_grad():
            y = m(x)[0]
        p = torch.softmax(y, 0)
        top = torch.topk(p, 5)
        cats = wt.meta["categories"]
        top5 = [[int(i), cats[int(i)], float(v)] for v, i in zip(top.values, top.indices)]
        np.save(os.path.join(out, arch + "_input.npy"), x.numpy().astype(np.float32))
        with open(os.path.join(out, arch + ".json"), "w") as f:
            json.dump({"arch": arch, "file": file, "clip": os.path.abspath(clip), "fps": FPS, "frames": FRAMES,
                       "logits": y.tolist(), "top5": top5}, f)
        print(arch, top5)


if __name__ == "__main__":
    main()
