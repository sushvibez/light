"""Inputs and recorded randomness shared by the real-weight try-on
references (ref_idm_vton_real.py, ref_leffa_real.py, ref_catvton_real.py).

  densepose_seg(rgb, style)  DensePose R-50 FPN's fine-segmentation map of a
                             person (H x W x 3 uint8 RGB in, the same out),
                             made with detectron2's DensePose the way the
                             official demos make it: style "leffa" (Leffa's
                             DensePosePredictor.predict_seg: drawn on black,
                             score 0.5, channels reversed) or "idm" (IDM-
                             VTON's apply_net show dp_segm: drawn on the
                             grey image, score 0.8, channels reversed).
                             None when detectron2 / DensePose is not
                             installed (neither is on PyPI: pip install
                             'git+https://github.com/facebookresearch/detectron2.git'
                             and its projects/DensePose subdirectory).
  synthetic_densepose(w, h)  a flat-coloured body-part map, the stand-in
                             when DensePose cannot run (the comparison
                             with Light holds for any map; the try-on
                             only looks worse)
  torso_mask(w, h)           a rectangle over the upper body, the stand-in
                             mask when the official mask maker cannot run
  NoiseRecorder              draws a scheduler's variance noise from a
                             seeded CPU generator and keeps it per step
  keep_signature(rec)        lets pipelines still see eta / generator in a
                             recorded scheduler's step signature
  posterior_mean()           VAE encodings take the posterior mean (Light
                             does; the pipelines sample)
"""
import os

import numpy as np
import torch
from PIL import Image

DENSEPOSE_REPO = "franciszzj/Leffa"  # densepose/: the R-50 FPN s1x config and model_final_162be9.pkl


def densepose_files():
    from huggingface_hub import hf_hub_download
    cfg = hf_hub_download(DENSEPOSE_REPO, "densepose/densepose_rcnn_R_50_FPN_s1x.yaml")
    hf_hub_download(DENSEPOSE_REPO, "densepose/Base-DensePose-RCNN-FPN.yaml")
    pkl = hf_hub_download(DENSEPOSE_REPO, "densepose/model_final_162be9.pkl")
    return cfg, pkl


def densepose_seg(rgb, style="leffa"):
    try:
        from densepose import add_densepose_config
        from densepose.vis.densepose_results import DensePoseResultsFineSegmentationVisualizer
        from densepose.vis.extractor import DensePoseResultExtractor
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
    except Exception as e:  # not installed
        print(f"DensePose not available ({e})", flush=True)
        return None
    cfg_path, pkl = densepose_files()
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(cfg_path)
    cfg.MODEL.WEIGHTS = pkl
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5 if style == "leffa" else 0.8
    predictor = DefaultPredictor(cfg)
    if style == "leffa":
        img = rgb  # Leffa feeds the RGB array as it is
    else:
        img = np.ascontiguousarray(rgb[:, :, ::-1])  # convert_PIL_to_numpy(format="BGR")
    with torch.no_grad():
        out = predictor(img)["instances"]
    data = DensePoseResultExtractor()(out)
    if style == "leffa":
        canvas = np.zeros(img.shape, dtype=img.dtype)
    else:
        grey = (0.299 * img[:, :, 2] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 0]).round().astype(np.uint8)
        canvas = np.tile(grey[:, :, None], [1, 1, 3])  # cv2 BGR2GRAY, tiled
    vis = DensePoseResultsFineSegmentationVisualizer().visualize(canvas, data)
    return np.ascontiguousarray(vis[:, :, ::-1])


def synthetic_densepose(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    dp = np.zeros((h, w, 3), np.uint8)
    cx = w / 2
    torso = (np.abs(xx - cx) < 0.17 * w) & (yy > 0.2 * h) & (yy < 0.6 * h)
    arms = (np.abs(np.abs(xx - cx) - 0.24 * w) < 0.06 * w) & (yy > 0.22 * h) & (yy < 0.55 * h)
    legs = (np.abs(np.abs(xx - cx) - 0.08 * w) < 0.07 * w) & (yy >= 0.6 * h) & (yy < 0.95 * h)
    head = (xx - cx) ** 2 + (yy - 0.12 * h) ** 2 < (0.08 * w) ** 2
    dp[torso] = (40, 90, 200)
    dp[arms] = (220, 160, 30)
    dp[legs] = (90, 220, 120)
    dp[head] = (200, 60, 160)
    return dp


def torso_mask(w, h):
    m = np.zeros((h, w), np.uint8)
    m[int(0.18 * h):int(0.62 * h), int(0.2 * w):int(0.8 * w)] = 255
    return m


def binarize(mask):
    """A mask image (L) as the pipelines binarize it: >= 0.5 is repainted."""
    a = np.asarray(mask.convert("L"), dtype=np.float32) / 255
    return Image.fromarray(np.where(a >= 0.5, 255, 0).astype(np.uint8))


class NoiseRecorder:
    """Replaces randn_tensor in a scheduler module: every draw comes from a
    seeded CPU generator (moved to the request's device and dtype) and is
    kept, in order."""

    def __init__(self, module, seed):
        self.module, self.orig = module, module.randn_tensor
        self.g = torch.Generator().manual_seed(seed)
        self.draws = []
        rec = self

        def randn(shape, generator=None, device=None, dtype=None, layout=None):
            z = torch.randn(tuple(shape), generator=rec.g, dtype=torch.float32)
            rec.draws.append(z.clone())
            return z.to(device=device or "cpu", dtype=dtype or torch.float32)

        module.randn_tensor = randn

    def restore(self):
        self.module.randn_tensor = self.orig

    def tensors(self, key="noise_step"):
        return {f"{key}{i}": z for i, z in enumerate(self.draws)}


def keep_signature(rec):
    """Points the step wrapper of real_image_common.Steps at the scheduler's
    own step for inspect.signature: the pipelines pass eta and generator
    only to a step whose signature names them."""
    rec.cls.step.__wrapped__ = rec.orig


def posterior_mean():
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    DiagonalGaussianDistribution.sample = lambda self, generator=None: self.mean


def save_png(out_dir, name, img):
    os.makedirs(out_dir, exist_ok=True)
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img.save(os.path.join(out_dir, name + ".png"))
    return img
