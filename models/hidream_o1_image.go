package models

import (
	"fmt"
	"image"
	"math"
)

// HiDreamO1Resolutions are the sizes HiDream-O1-Image was trained at
// (PREDEFINED_RESOLUTIONS); the pipeline snaps a requested size to the one
// with the closest aspect ratio.
var HiDreamO1Resolutions = [][2]int{
	{2048, 2048}, {2304, 1728}, {1728, 2304}, {2560, 1440}, {1440, 2560},
	{2496, 1664}, {1664, 2496}, {3104, 1312}, {1312, 3104}, {2304, 1792}, {1792, 2304},
}

// HiDreamO1Snap is find_closest_resolution: the trained size (width,
// height) whose aspect ratio is closest to w / h (the first on a tie).
func HiDreamO1Snap(w, h int) (int, int) {
	r := float64(w) / float64(h)
	best, diff := HiDreamO1Resolutions[0], math.Inf(1)
	for _, s := range HiDreamO1Resolutions {
		if d := math.Abs(float64(s[0])/float64(s[1]) - r); d < diff {
			best, diff = s, d
		}
	}
	return best[0], best[1]
}

// pilBox is Pillow's BOX filter.
func pilBox(x float64) float64 {
	if x > -0.5 && x <= 0.5 {
		return 1
	}
	return 0
}

func pilResizeBox(src []uint8, w, h, ow, oh int) []uint8 {
	return pilResizeRGBWith(src, w, h, ow, oh, func(in, out int) ([]int, [][]int32) {
		return pilCoeffsWith(in, out, pilBox, 0.5)
	})
}

// HiDreamO1Resize is resize_pilimage(img, size, 32): halve with BOX while
// the short side is at least 2·size, scale with Pillow's bicubic to the
// largest multiple-of-32 size of area at most size², then centre-crop.
// Returns RGB bytes and their width and height.
func HiDreamO1Resize(img image.Image, size int) ([]uint8, int, int, error) {
	rgb, w, h := rgbBytes(img)
	for min(w, h) >= 2*size {
		rgb, w, h = pilResizeBox(rgb, w, h, w/2, h/2), w/2, h/2
	}
	const m = HiDreamO1Patch
	sMax := size * size
	scale := math.Sqrt(float64(sMax) / float64(w*h))
	rnd := func(v float64) int { return int(math.RoundToEven(v)) } // Python round()
	fw, fh := float64(w)*scale, float64(h)*scale
	cands := [][2]int{
		{rnd(fw) / m * m, rnd(fh) / m * m},
		{rnd(fw) / m * m, int(math.Floor(fh)) / m * m},
		{int(math.Floor(fw)) / m * m, rnd(fh) / m * m},
		{int(math.Floor(fw)) / m * m, int(math.Floor(fh)) / m * m},
	}
	// sorted(..., key=area, reverse=True) is stable: equal areas keep their order.
	for i := 1; i < len(cands); i++ {
		for j := i; j > 0 && cands[j][0]*cands[j][1] > cands[j-1][0]*cands[j-1][1]; j-- {
			cands[j], cands[j-1] = cands[j-1], cands[j]
		}
	}
	ns := cands[len(cands)-1]
	for _, c := range cands {
		if c[0]*c[1] <= sMax {
			ns = c
			break
		}
	}
	if ns[0] <= 0 || ns[1] <= 0 {
		return nil, 0, 0, fmt.Errorf("hidream-o1: image %dx%d is too small for %d", w, h, size)
	}
	s1, s2 := float64(w)/float64(ns[0]), float64(h)/float64(ns[1])
	var rw, rh, left, top int
	if s1 < s2 {
		rw, rh = ns[0], rnd(float64(h)/s1)
		top = (rh - ns[1]) / 2
	} else {
		rw, rh = rnd(float64(w)/s2), ns[1]
		left = (rw - ns[0]) / 2
	}
	if rw != w || rh != h {
		rgb = pilResizeRGB(rgb, w, h, rw, rh)
	}
	out := make([]uint8, ns[0]*ns[1]*3)
	for y := range ns[1] {
		copy(out[y*ns[0]*3:(y+1)*ns[0]*3], rgb[((y+top)*rw+left)*3:((y+top)*rw+left+ns[0])*3])
	}
	return out, ns[0], ns[1], nil
}

// HiDreamO1CondSize is calculate_dimensions(size, ratio): the vision
// tower's copy of a reference image, area about size², sides multiples
// of 32 (truncated).
func HiDreamO1CondSize(size int, ratio float64) (int, int) {
	w := math.Sqrt(float64(size) * float64(size) * ratio)
	h := w / ratio
	return int(w/32) * 32, int(h/32) * 32
}

// HiDreamO1Patches is the pipeline's TENSOR_TRANSFORM then "C (H p1) (W
// p2) -> (H W) (C p1 p2)": RGB bytes (w x h, multiples of 32) as F32 rows
// of 3·32·32 in [-1, 1], row-major over the patch grid.
func HiDreamO1Patches(rgb []uint8, w, h int) []float32 {
	const P = HiDreamO1Patch
	gh, gw := h/P, w/P
	out := make([]float32, gh*gw*3*P*P)
	i := 0
	for py := range gh {
		for px := range gw {
			for c := range 3 {
				for y := range P {
					for x := range P {
						v := float32(rgb[((py*P+y)*w+px*P+x)*3+c]) / 255
						out[i] = (v - 0.5) / 0.5
						i++
					}
				}
			}
		}
	}
	return out
}

// HiDreamO1Unpatch turns (gh·gw, 3072) predictions in [-1, 1] back into an
// RGBA image (round(clip((x + 1) / 2 · 255))).
func HiDreamO1Unpatch(z []float32, gw, gh int) *image.RGBA {
	const P = HiDreamO1Patch
	img := image.NewRGBA(image.Rect(0, 0, gw*P, gh*P))
	i := 0
	for py := range gh {
		for px := range gw {
			for c := range 3 {
				for y := range P {
					for x := range P {
						v := float64((z[i]+1)/2) * 255
						v = math.Round(math.Min(math.Max(v, 0), 255))
						img.Pix[((py*P+y)*gw*P+px*P+x)*4+c] = uint8(v)
						i++
					}
				}
			}
		}
	}
	for j := 3; j < len(img.Pix); j += 4 {
		img.Pix[j] = 255
	}
	return img
}

// HiDreamO1Positions is get_rope_index_fix_point for a sequence of
// len(ids) prompt tokens followed by the generation tokens: grids lists
// the images in order as (t, h, w) in position units (the prompt's
// condition images already divided by the merge size, then the target,
// then the references) with skip[i] = 1 for images that sit at the fixed
// offset (the target and references) and nGen their total length. The
// prompt's condition images appear in ids as vision_start, then image
// tokens; each generation image's run starts with its vision_start.
func HiDreamO1Positions(ids []int64, imageTok, visionStart int64, grids [][3]int, skip []int) ([3][]int64, error) {
	tokens := append([]int64(nil), ids...)
	gen := false
	for i, g := range grids {
		if skip[i] == 0 {
			continue
		}
		gen = true
		n := g[0] * g[1] * g[2]
		tokens = append(tokens, visionStart)
		for range n - 1 {
			tokens = append(tokens, imageTok)
		}
	}
	if !gen {
		return [3][]int64{}, fmt.Errorf("hidream-o1 positions: no generation image")
	}
	var out [3][]int64
	maxPos := int64(-1)
	add := func(t, h, w int64) {
		out[0], out[1], out[2] = append(out[0], t), append(out[1], h), append(out[2], w)
		maxPos = max(maxPos, t, h, w)
	}
	st, fix := 0, int64(4096)
	for i, g := range grids {
		ed := -1
		for j := st; j < len(tokens); j++ {
			if tokens[j] == imageTok {
				ed = j
				break
			}
		}
		if ed < 0 {
			return [3][]int64{}, fmt.Errorf("hidream-o1 positions: image %d has no image token", i)
		}
		textLen := max(ed-st-skip[i], 0)
		stIdx := maxPos + 1
		for k := range textLen {
			p := stIdx + int64(k)
			add(p, p, p)
		}
		base := int64(textLen) + stIdx
		if skip[i] != 0 {
			if fix > 0 {
				fix -= stIdx
			}
			base = fix + stIdx
			fix = 0
		}
		for t := range g[0] {
			for y := range g[1] {
				for x := range g[2] {
					add(base+int64(t), base+int64(y), base+int64(x))
				}
			}
		}
		st = ed + g[0]*g[1]*g[2]
	}
	if st < len(tokens) {
		stIdx := maxPos + 1
		for k := range len(tokens) - st {
			p := stIdx + int64(k)
			add(p, p, p)
		}
	}
	if len(out[0]) != len(tokens) {
		return [3][]int64{}, fmt.Errorf("hidream-o1 positions: %d positions for %d tokens", len(out[0]), len(tokens))
	}
	return out, nil
}
