#!/usr/bin/env python3
"""CatVTON's AutoMasker "upper" mask on a hand-drawn label map, for
cli/tryon_mask_test.go.

    python scripts/verify/ref_catvton_mask.py <out dir>

AutoMasker.cloth_agnostic_mask (CatVTON's model/cloth_masker.py; the
Zheng-Chong/CatVTON repo is gone, this follows the identical copies in
pzc163/Comfyui-CatVTON and chflame163/ComfyUI_CatVTON_Wrapper) is
transcribed below as automasker() with its cv2 calls replaced by numpy:
OpenCV is not installed here (and not downloaded), so

  - cv2.dilate (ones kernel, anchor centre, default border: outside the
    image never wins) is a k x k max filter, exact;
  - cv2.resize INTER_NEAREST by 0.25 and back by 4 picks min(floor(x * 4),
    w - 1) and floor(x / 4), exact for sides that are multiples of 4;
  - hull_mask (findContours RETR_EXTERNAL, convexHull, fillPoly) is the
    union over 8-connected components of the pixels whose centres are
    inside or on the component's convex hull; cv2's fixed-point scanline
    fill can differ on a sloped edge's pixels;
  - cv2.GaussianBlur (k x k, sigma 0, so 0.3 ((k - 1) / 2 - 1) + 0.8,
    BORDER_REFLECT_101) is the float64 separable sum rounded once; cv2's
    8-bit path uses fixed-point weights, off by at most one grey level
    (it only matters at the threshold of 25).

The demo (app.py) then blurs the mask with VaeImageProcessor.blur
(PIL GaussianBlur radius 9) and the pipeline binarises it at 0.5:
pil_gaussian_blur() ports Pillow's BoxBlur.c (three extended box blurs)
and is checked here against Pillow itself, exactly.

Light has no DensePose or SCHP: light_inputs() makes AutoMasker's three
maps from one segformer_b2_clothes map, whose 18 classes are ATR's with
the same ids (so the ATR map is the label map, and the LIP map is the same
classes renumbered: LIP's Coat, Jumpsuits, Glove and Socks never occur).
DensePose's parts come from the labels: torso = Upper-clothes and Dress;
big arms and forearms = the arms minus the hands; hands = the far end of
each arm (an 8-connected component of the two arm classes): its pixels
whose 3-4 chamfer distance inside the arm from the arm's root (its pixel
nearest the face box's centre; no face: the image's top centre) is within
one face height (no face: a tenth of the image) of the arm's farthest;
no feet (they only matter where the mask reaches the feet).

Writes parse.png (48 x 64 class ids, the hand-drawn map), for each of
384 x 512 and 768 x 1024 (the map scaled up 8 and 16 times by nearest)
mask-<w>x<h>.png (AutoMasker's mask) and final-<w>x<h>.png (after the
demo's blur and binarisation), and steps.json (kernel sizes and each
step's pixel count).
"""
import json
import os
import sys
from collections import deque

import numpy as np
from PIL import Image, ImageFilter

ATR = ['Background', 'Hat', 'Hair', 'Sunglasses', 'Upper-clothes', 'Skirt', 'Pants', 'Dress', 'Belt',
       'Left-shoe', 'Right-shoe', 'Face', 'Left-leg', 'Right-leg', 'Left-arm', 'Right-arm', 'Bag', 'Scarf']

# --- cloth_masker.py's tables (the parts "upper" uses) -------------------

DENSE_INDEX_MAP = {
    "background": [0], "torso": [1, 2], "right hand": [3], "left hand": [4], "right foot": [5], "left foot": [6],
    "right thigh": [7, 9], "left thigh": [8, 10], "right leg": [11, 13], "left leg": [12, 14],
    "left big arm": [15, 17], "right big arm": [16, 18], "left forearm": [19, 21], "right forearm": [20, 22],
    "face": [23, 24], "thighs": [7, 8, 9, 10], "legs": [11, 12, 13, 14], "hands": [3, 4], "feet": [5, 6],
    "big arms": [15, 16, 17, 18], "forearms": [19, 20, 21, 22],
}
ATR_MAPPING = {n: i for i, n in enumerate(ATR)}
LIP_MAPPING = {
    'Background': 0, 'Hat': 1, 'Hair': 2, 'Glove': 3, 'Sunglasses': 4, 'Upper-clothes': 5, 'Dress': 6, 'Coat': 7,
    'Socks': 8, 'Pants': 9, 'Jumpsuits': 10, 'Scarf': 11, 'Skirt': 12, 'Face': 13, 'Left-arm': 14, 'Right-arm': 15,
    'Left-leg': 16, 'Right-leg': 17, 'Left-shoe': 18, 'Right-shoe': 19,
}
PROTECT_BODY_PARTS = {'upper': ['Left-leg', 'Right-leg']}
PROTECT_CLOTH_PARTS = {'upper': {'ATR': ['Skirt', 'Pants'], 'LIP': ['Skirt', 'Pants']}}
MASK_CLOTH_PARTS = {'upper': ['Upper-clothes', 'Coat', 'Dress', 'Jumpsuits']}
MASK_DENSE_PARTS = {'upper': ['torso', 'big arms', 'forearms']}


def part_mask_of(part, parse, mapping):
    if isinstance(part, str):
        part = [part]
    mask = np.zeros_like(parse)
    for p in part:
        if p not in mapping:
            continue
        ids = mapping[p] if isinstance(mapping[p], list) else [mapping[p]]
        for i in ids:
            mask += (parse == i)
    return mask


# --- cv2 stand-ins ---------------------------------------------------------

def cv2_dilate(m, k, iterations=1):
    """cv2.dilate with np.ones((k, k)): a max filter; the border never wins."""
    r = k // 2
    out = m.copy()
    for _ in range(iterations):
        h, w = out.shape
        p = np.zeros((h, w + 2 * r), out.dtype)
        p[:, r:r + w] = out
        t = out.copy()
        for d in range(k):
            t = np.maximum(t, p[:, d:d + w])
        p = np.zeros((h + 2 * r, w), out.dtype)
        p[r:r + h] = t
        out = t.copy()
        for d in range(k):
            out = np.maximum(out, p[d:d + h])
    return out


def cv2_resize_nearest(m, f):
    h, w = m.shape
    nh, nw = int(round(h * f)), int(round(w * f))
    ys = np.minimum(np.floor(np.arange(nh) / f).astype(int), h - 1)
    xs = np.minimum(np.floor(np.arange(nw) / f).astype(int), w - 1)
    return m[ys][:, xs]


def components(m):
    """8-connected components of m != 0, as lists of (y, x), in scan order."""
    h, w = m.shape
    seen = np.zeros(m.shape, bool)
    out = []
    ys, xs = np.nonzero(m)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        q, comp = deque([(y0, x0)]), []
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and m[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        q.append((yy, xx))
        out.append(comp)
    return out


def convex_hull(pts):
    """Andrew's monotone chain on (x, y) points; counter-clockwise in (x, y)."""
    pts = sorted(set(pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def fill_hull(hull, shape):
    """Pixels whose centres are inside or on the polygon."""
    h, w = shape
    out = np.zeros(shape, np.uint8)
    xs = [p[0] for p in hull]
    ys = [p[1] for p in hull]
    y0, y1, x0, x1 = min(ys), max(ys), min(xs), max(xs)
    gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    if len(hull) == 1:
        inside = np.ones(gy.shape, bool)
    elif len(hull) == 2:
        (ax, ay), (bx, by) = hull
        c = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
        inside = (c == 0)  # within the box, on the segment's line
    else:
        inside = np.ones(gy.shape, bool)
        n = len(hull)
        for i in range(n):
            (ax, ay), (bx, by) = hull[i], hull[(i + 1) % n]
            inside &= (bx - ax) * (gy - ay) - (by - ay) * (gx - ax) >= 0
    out[y0:y1 + 1, x0:x1 + 1] = inside
    return out


def hull_mask(mask_area):
    binary = mask_area > 127
    out = np.zeros_like(mask_area)
    for comp in components(binary):
        # the extreme pixels of each row are enough for the hull
        rows = {}
        for y, x in comp:
            lo, hi = rows.get(y, (x, x))
            rows[y] = (min(lo, x), max(hi, x))
        pts = [(x, y) for y, (lo, hi) in rows.items() for x in (lo, hi)]
        out |= fill_hull(convex_hull(pts), mask_area.shape) * 255
    return out


def cv2_gaussian_blur(m, k):
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    i = np.arange(k) - (k - 1) / 2
    g = np.exp(-(i * i) / (2 * sigma * sigma))
    s = 0.0
    for v in g:  # summed in order, as the Go port does
        s += float(v)
    g = g / s
    r = k // 2

    def reflect101(n):
        idx = np.arange(-r, n + r)
        idx = np.abs(idx)
        idx = np.where(idx > n - 1, 2 * (n - 1) - idx, idx)
        return idx
    x = m.astype(np.float64)
    h, w = x.shape
    p = x[:, reflect101(w)]
    t = np.zeros((h, w))
    for d in range(k):
        t = t + g[d] * p[:, d:d + w]
    p = t[reflect101(h)]
    o = np.zeros((h, w))
    for d in range(k):
        o = o + g[d] * p[d:d + h]
    return np.clip(np.floor(o + 0.5), 0, 255).astype(np.uint8)


# --- AutoMasker.cloth_agnostic_mask, part "upper" ---------------------------

def automasker(densepose_mask, schp_lip_mask, schp_atr_mask, part='upper', steps=None):
    h, w = densepose_mask.shape
    dilate_kernel = max(w, h) // 250
    dilate_kernel = dilate_kernel if dilate_kernel % 2 == 1 else dilate_kernel + 1
    kernal_size = max(w, h) // 25
    kernal_size = kernal_size if kernal_size % 2 == 1 else kernal_size + 1

    hands_protect_area = part_mask_of(['hands', 'feet'], densepose_mask, DENSE_INDEX_MAP)
    hands_protect_area = cv2_dilate(hands_protect_area, dilate_kernel, iterations=1)
    hands_protect_area = hands_protect_area & \
        (part_mask_of(['Left-arm', 'Right-arm', 'Left-leg', 'Right-leg'], schp_atr_mask, ATR_MAPPING) |
         part_mask_of(['Left-arm', 'Right-arm', 'Left-leg', 'Right-leg'], schp_lip_mask, LIP_MAPPING))
    face_protect_area = part_mask_of('Face', schp_lip_mask, LIP_MAPPING)
    strong_protect_area = hands_protect_area | face_protect_area

    body_protect_area = part_mask_of(PROTECT_BODY_PARTS[part], schp_lip_mask, LIP_MAPPING) | \
        part_mask_of(PROTECT_BODY_PARTS[part], schp_atr_mask, ATR_MAPPING)
    hair_protect_area = part_mask_of(['Hair'], schp_lip_mask, LIP_MAPPING) | \
        part_mask_of(['Hair'], schp_atr_mask, ATR_MAPPING)
    cloth_protect_area = part_mask_of(PROTECT_CLOTH_PARTS[part]['LIP'], schp_lip_mask, LIP_MAPPING) | \
        part_mask_of(PROTECT_CLOTH_PARTS[part]['ATR'], schp_atr_mask, ATR_MAPPING)
    accessory_parts = ['Hat', 'Glove', 'Sunglasses', 'Bag', 'Left-shoe', 'Right-shoe', 'Scarf', 'Socks']
    accessory_protect_area = part_mask_of(accessory_parts, schp_lip_mask, LIP_MAPPING) | \
        part_mask_of(accessory_parts, schp_atr_mask, ATR_MAPPING)
    weak_protect_area = body_protect_area | cloth_protect_area | hair_protect_area | strong_protect_area | accessory_protect_area

    strong_mask_area = part_mask_of(MASK_CLOTH_PARTS[part], schp_lip_mask, LIP_MAPPING) | \
        part_mask_of(MASK_CLOTH_PARTS[part], schp_atr_mask, ATR_MAPPING)
    background_area = part_mask_of(['Background'], schp_lip_mask, LIP_MAPPING) & part_mask_of(['Background'], schp_atr_mask, ATR_MAPPING)
    mask_dense_area = part_mask_of(MASK_DENSE_PARTS[part], densepose_mask, DENSE_INDEX_MAP)
    mask_dense_area = cv2_resize_nearest(mask_dense_area.astype(np.uint8), 0.25)
    mask_dense_area = cv2_dilate(mask_dense_area, dilate_kernel, iterations=2)
    mask_dense_area = cv2_resize_nearest(mask_dense_area.astype(np.uint8), 4)

    mask_area = (np.ones_like(densepose_mask) & (~weak_protect_area) & (~background_area)) | mask_dense_area
    pre_hull = mask_area.copy()
    mask_area = hull_mask(mask_area * 255) // 255
    hull = mask_area.copy()
    mask_area = mask_area & (~weak_protect_area)
    mask_area = cv2_gaussian_blur(mask_area * 255, kernal_size)
    mask_area[mask_area < 25] = 0
    mask_area[mask_area >= 25] = 1
    blurred = mask_area.copy()
    mask_area = (mask_area | strong_mask_area) & (~strong_protect_area)
    mask_area = cv2_dilate(mask_area, dilate_kernel, iterations=1)
    if steps is not None:
        steps.update({
            'dilate_kernel': dilate_kernel, 'blur_kernel': kernal_size,
            'hands_protect': int(hands_protect_area.sum()), 'strong_protect': int(strong_protect_area.sum()),
            'weak_protect': int(weak_protect_area.sum()), 'background': int(background_area.sum()),
            'strong_mask': int(strong_mask_area.sum()), 'dense': int(mask_dense_area.sum()),
            'pre_hull': int(pre_hull.sum()), 'hull': int(hull.sum()), 'blurred': int(blurred.sum()),
            'mask': int(mask_area.sum()),
        })
    return mask_area


# --- Pillow's GaussianBlur (BoxBlur.c), for the demo's blur -----------------

def _gaussian_blur_radius(radius, passes):
    f = np.float32
    sigma2 = f(radius) * f(radius) / f(passes)
    L = f(np.sqrt(np.float64(f(12.0) * sigma2 + f(1.0))))
    l = f(np.floor((L - f(1.0)) / f(2.0)))
    a = (f(2) * l + f(1)) * (l * (l + f(1)) - f(3) * sigma2)
    a = a / (f(6) * (sigma2 - (l + f(1)) * (l + f(1))))
    return f(l + a)


def _line_box_blur(x, fr):
    """Pillow's ImagingLineBoxBlur8 along axis 1 of a uint8 array."""
    r = int(fr)
    ww = int(np.float32(1 << 24) / (fr * np.float32(2) + np.float32(1)))
    fw = ((1 << 24) - (r * 2 + 1) * ww) // 2
    h, w = x.shape
    idx = np.clip(np.arange(-r - 1, w + r + 1), 0, w - 1)
    p = x[:, idx].astype(np.int64)
    c = np.concatenate([np.zeros((h, 1), np.int64), np.cumsum(p, axis=1)], axis=1)
    acc = c[:, 2 * r + 2:2 * r + 2 + w] - c[:, 1:1 + w]  # p[x+1 .. x+2r+1]: in[x-r .. x+r]
    bulk = acc * ww + (p[:, 0:w] + p[:, 2 * r + 2:2 * r + 2 + w]) * fw
    return ((bulk + (1 << 23)) >> 24).astype(np.uint8)


def pil_gaussian_blur(m, radius, passes=3):
    fr = _gaussian_blur_radius(radius, passes)
    x = m.copy()
    for _ in range(passes):
        x = _line_box_blur(x, fr)
    x = x.T.copy()
    for _ in range(passes):
        x = _line_box_blur(x, fr)
    return x.T.copy()


# --- Light's stand-ins for DensePose and the two SCHP maps ------------------

def light_hands(seg):
    h, w = seg.shape
    arms = (seg == ATR_MAPPING['Left-arm']) | (seg == ATR_MAPPING['Right-arm'])
    fys, fxs = np.nonzero(seg == ATR_MAPPING['Face'])
    if len(fys):
        face_h = int(fys.max() - fys.min() + 1)
        cy2, cx2 = int(fys.min() + fys.max()), int(fxs.min() + fxs.max())  # twice the face box's centre
    else:
        face_h, cy2, cx2 = max(1, h // 10), -1, w - 1  # no face: the root is the arm's top (above the image's middle)
    reach = 3 * face_h
    hands = np.zeros(seg.shape, np.uint8)
    for comp in components(arms):
        cs = set(comp)
        # the root (shoulder or sleeve end): the arm pixel nearest the face, first in scan order
        root = min(comp, key=lambda p: ((2 * p[0] - cy2) ** 2 + (2 * p[1] - cx2) ** 2, p[0], p[1]))
        seeds = [root]
        dist = {p: 0 for p in seeds}
        buckets = {0: list(seeds)}
        d = 0
        while buckets:
            if d not in buckets:
                d += 1
                continue
            for (y, x) in buckets.pop(d):
                if dist[(y, x)] != d:
                    continue
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        q = (y + dy, x + dx)
                        if (dy or dx) and q in cs:
                            nd = d + (4 if dy and dx else 3)
                            if nd < dist.get(q, 1 << 30):
                                dist[q] = nd
                                buckets.setdefault(nd, []).append(q)
            d += 1
        far = max(dist.values())
        for p, v in dist.items():
            if v >= far - reach:
                hands[p] = 1
    return hands


def light_inputs(seg):
    hands = light_hands(seg)
    arms = (seg == ATR_MAPPING['Left-arm']) | (seg == ATR_MAPPING['Right-arm'])
    body = (seg == ATR_MAPPING['Upper-clothes']) | (seg == ATR_MAPPING['Dress'])
    dp = np.zeros(seg.shape, np.uint8)
    dp[body] = 1                                  # torso
    dp[arms & (hands == 0)] = 15                  # big arms (and forearms)
    dp[hands == 1] = 3                            # hands
    lip = np.zeros(seg.shape, np.uint8)
    for n, i in ATR_MAPPING.items():
        if n in LIP_MAPPING:
            lip[seg == i] = LIP_MAPPING[n]
    return dp, lip, seg.copy(), hands


# --- the hand-drawn map ------------------------------------------------------

def drawn():
    W, H = 48, 64
    m = np.zeros((H, W), np.uint8)
    A = ATR_MAPPING

    def box(n, x0, y0, x1, y1):  # inclusive
        m[y0:y1 + 1, x0:x1 + 1] = A[n]
    box('Hair', 17, 1, 30, 7)
    box('Hair', 16, 4, 17, 12)
    box('Face', 19, 5, 28, 13)
    box('Upper-clothes', 13, 14, 34, 34)       # the shirt
    box('Upper-clothes', 9, 14, 12, 21)        # short sleeves
    box('Upper-clothes', 35, 14, 38, 21)
    box('Background', 22, 14, 25, 16)          # a V-neck notch
    box('Right-arm', 9, 22, 12, 41)            # bare arms, hands at the end
    box('Left-arm', 35, 22, 38, 40)
    box('Left-arm', 39, 38, 40, 40)            # a thumb
    box('Belt', 15, 34, 32, 34)
    box('Pants', 15, 35, 32, 43)
    box('Pants', 15, 44, 22, 56)
    box('Pants', 25, 44, 32, 56)
    box('Right-leg', 16, 57, 21, 60)
    box('Left-leg', 26, 57, 31, 60)
    box('Right-shoe', 15, 61, 22, 63)
    box('Left-shoe', 25, 61, 32, 63)
    box('Bag', 40, 28, 45, 36)
    box('Upper-clothes', 3, 50, 5, 52)         # a stray blob (its own hull)
    return m


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    small = drawn()
    Image.fromarray(small, 'L').save(os.path.join(out, 'parse.png'))
    steps = {}
    for s in (8, 16):
        seg = np.kron(small, np.ones((s, s), np.uint8))
        h, w = seg.shape
        dp, lip, atr, hands = light_inputs(seg)
        st = {'hands': int(hands.sum())}
        m = automasker(dp, lip, atr, 'upper', st)
        Image.fromarray(m * 255, 'L').save(os.path.join(out, f'mask-{w}x{h}.png'))
        b = pil_gaussian_blur(m * 255, 9)
        ref = np.array(Image.fromarray(m * 255, 'L').filter(ImageFilter.GaussianBlur(9)))
        assert np.array_equal(b, ref), f'Pillow blur port: {np.abs(b.astype(int) - ref).max()} off'
        final = (b >= 128).astype(np.uint8)  # VaeImageProcessor / prepare_mask_image: >= 0.5
        st['final'] = int(final.sum())
        Image.fromarray(final * 255, 'L').save(os.path.join(out, f'final-{w}x{h}.png'))
        steps[f'{w}x{h}'] = st
        print(w, h, st)
    with open(os.path.join(out, 'steps.json'), 'w') as f:
        json.dump(steps, f, indent=1, sort_keys=True)


if __name__ == '__main__':
    main()
