package diffusion

import (
	"fmt"
	"slices"
)

// The DFR canvas layout (diffusers' pipelines/ltx2/dfr_layout.py): the
// keyframe segment grid, the temporal refine round's tiles cut on keyframe
// seams and the spatial epilogue's tiling with its blend windows.

// ltx2DFRSegmentLatents are the candidate keyframe segment lengths in
// latent frames (24 and 32 pixel frames on LTX-2.5's VAE).
var ltx2DFRSegmentLatents = []int{3, 4}

// ltx2DFREpilogueOverlap is the latent overlap of the epilogue's height and
// width tiles.
const ltx2DFREpilogueOverlap = 12

// LTX2DFRChooseSegment is choose_segment_length: the segment length in
// pixel frames that pads content frames least (ties: the longer).
func LTX2DFRChooseSegment(content, ratio int) int {
	best, bestPad := 0, -1
	for _, c := range ltx2DFRSegmentLatents {
		s := c * ratio
		pad := (s - content%s) % s
		if bestPad < 0 || pad < bestPad || (pad == bestPad && s > best) {
			best, bestPad = s, pad
		}
	}
	return best
}

// LTX2DFRCanvas is resolve_canvas: num_frames − 1 padded to whole
// segments; the padded frame count, the segment and the keyframe slot
// positions S, 2S, …, N' − 1 (pixel frames).
func LTX2DFRCanvas(frames, ratio int) (int, int, []int, error) {
	if (frames-1)%ratio != 0 {
		return 0, 0, nil, fmt.Errorf("ltx2 dfr: frames must satisfy (frames - 1) %% %d == 0, got %d", ratio, frames)
	}
	content := frames - 1
	if content < ratio {
		return 0, 0, nil, fmt.Errorf("ltx2 dfr: the canvas needs at least %d frames", ratio+1)
	}
	seg := LTX2DFRChooseSegment(content, ratio)
	padded := content + (seg-content%seg)%seg
	var pos []int
	for i := 1; i <= padded/seg; i++ {
		pos = append(pos, seg*i)
	}
	return padded + 1, seg, pos, nil
}

// ltx2Interval is DimensionInterval: a half-open tile extent with the
// lengths overlapping its neighbours.
type ltx2Interval struct{ Start, End, LeftRamp, RightRamp int }

// ltx2SplitAtSeams is split_canvas_at_seams.
func ltx2SplitAtSeams(seams []int, tiles, overlap, size int) ([]ltx2Interval, error) {
	if overlap < 0 || len(seams) < 2 || seams[0] != 0 || seams[len(seams)-1] != size-1 || tiles < 1 {
		return nil, fmt.Errorf("ltx2 dfr: seams %v, %d tiles, overlap %d on %d cells", seams, tiles, overlap, size)
	}
	for i := 1; i < len(seams); i++ {
		if seams[i] <= seams[i-1] {
			return nil, fmt.Errorf("ltx2 dfr: seams %v not increasing", seams)
		}
	}
	segs := len(seams) - 1
	tiles = min(tiles, segs)
	base, rem := segs/tiles, segs%tiles
	var out []ltx2Interval
	cur := 0
	for i := range tiles {
		n := base
		if i < rem {
			n++
		}
		resume := seams[cur] + 1
		start, left := 0, 0
		if i > 0 {
			start = max(0, resume-overlap)
			left = resume - start
		}
		cur += n
		out = append(out, ltx2Interval{start, seams[cur] + 1, left, 0})
	}
	return out, nil
}

// LTX2DFRTemporalTile is one temporal refine window: its latent interval,
// its inclusive pixel bounds, the seam keyframes it carries (Anchors) and
// the mid-segment slots it invents, in pixel frames of the round's canvas.
type LTX2DFRTemporalTile struct {
	Start, End, LeftRamp int // latent frames, half open; LeftRamp the dropped lead-in
	PixelStart, PixelEnd int
	Anchors, Slots       []int
}

// LTX2DFRTemporalTiles is temporal_tile_plan.
func LTX2DFRTemporalTiles(seamPositions []int, frames, tiles, ratio int) ([]LTX2DFRTemporalTile, error) {
	seams := []int{0}
	for _, p := range seamPositions {
		if p < 0 || p%ratio != 0 {
			return nil, fmt.Errorf("ltx2 dfr: pixel frame %d is not on the x%d latent border", p, ratio)
		}
		seams = append(seams, p/ratio)
	}
	if len(seams) < 2 {
		return nil, fmt.Errorf("ltx2 dfr: no seams")
	}
	latent := (frames-1)/ratio + 1
	ivs, err := ltx2SplitAtSeams(seams, tiles, seams[1]-seams[0]+1, latent)
	if err != nil {
		return nil, err
	}
	var out []LTX2DFRTemporalTile
	for _, iv := range ivs {
		t := LTX2DFRTemporalTile{Start: iv.Start, End: iv.End, LeftRamp: iv.LeftRamp,
			PixelStart: iv.Start * ratio, PixelEnd: (iv.End - 1) * ratio}
		marks := []int{t.PixelStart}
		for _, p := range seamPositions {
			if t.PixelStart <= p && p <= t.PixelEnd {
				t.Anchors = append(t.Anchors, p)
			}
			if t.PixelStart < p && p <= t.PixelEnd {
				marks = append(marks, p)
			}
		}
		for i := 1; i < len(marks); i++ {
			t.Slots = append(t.Slots, (marks[i-1]+marks[i])/2)
		}
		out = append(out, t)
	}
	return out, nil
}

// ltx2SplitByCount is split_by_count.
func ltx2SplitByCount(size, tiles, overlap int) ([]ltx2Interval, error) {
	if tiles == 1 {
		return []ltx2Interval{{0, size, 0, 0}}, nil
	}
	total := size + overlap*(tiles-1)
	ts, rem := total/tiles, total%tiles
	if ts <= overlap {
		return nil, fmt.Errorf("ltx2 dfr: tile size %d not above the overlap %d (%d cells, %d tiles)", ts, overlap, size, tiles)
	}
	stride := ts - overlap
	var out []ltx2Interval
	for i := range tiles {
		shift, grow := min(i, rem), 0
		if i < rem {
			grow = 1
		}
		iv := ltx2Interval{i*stride + shift, i*stride + ts + shift + grow, overlap, overlap}
		if i == 0 {
			iv.LeftRamp = 0
		}
		if i == tiles-1 {
			iv.RightRamp = 0
		}
		out = append(out, iv)
	}
	return out, nil
}

// ltx2Linspace is torch.linspace(a, b, n) in F32.
func ltx2Linspace(a, b float32, n int) []float32 {
	out := make([]float32, n)
	if n == 1 {
		out[0] = a
		return out
	}
	step := (b - a) / float32(n-1)
	for i := range n {
		if i < n/2 {
			out[i] = a + step*float32(i)
		} else {
			out[i] = b - step*float32(n-1-i)
		}
	}
	return out
}

// ltx2Trapezoid is trapezoidal_mask_1d.
func ltx2Trapezoid(n, left, right int) []float32 {
	m := make([]float32, n)
	for i := range m {
		m[i] = 1
	}
	if left > 0 {
		r := ltx2Linspace(0, 1, left+2)[1 : left+1]
		for i := range left {
			m[i] *= r[i]
		}
	}
	if right > 0 {
		r := ltx2Linspace(1, 0, right+2)[1 : right+1]
		for i := range right {
			m[n-right+i] *= r[i]
		}
	}
	return m
}

// ltx2Rect is rectangular_mask_1d.
func ltx2Rect(n, left int) []float32 {
	m := make([]float32, n)
	for i := range m {
		if i >= left {
			m[i] = 1
		}
	}
	return m
}

// LTX2DFRTile is one spatial epilogue tile (LTX2DFREpilogueTile): half-open
// latent ranges and the separable (F, H, W) blend window over them;
// adjacent windows sum to one.
type LTX2DFRTile struct {
	F0, F1, H0, H1, W0, W1 int
	Weight                 []float32 // (F1−F0)·(H1−H0)·(W1−W0)
}

// LTX2DFREpilogueTiles is epilogue_tiles: height and width split in two
// with trapezoidal overlaps, frames cut on frameSeams (latent frames).
func LTX2DFREpilogueTiles(F, H, W, frameTiles int, frameSeams []int) ([]LTX2DFRTile, error) {
	fo := 0
	if frameTiles > 1 && len(frameSeams) > 0 {
		fo = frameSeams[0] + 1
	}
	type axis struct{ size, tiles, overlap int }
	axes := []axis{{F, frameTiles, fo}, {H, 2, ltx2DFREpilogueOverlap}, {W, 2, ltx2DFREpilogueOverlap}}
	for i, a := range axes {
		if a.tiles > 1 && a.size < a.tiles {
			axes[i].tiles, axes[i].overlap = 1, 0
		} else if a.tiles > 1 && a.overlap > a.size-a.tiles {
			axes[i].overlap = a.size - a.tiles
		}
	}
	var interior []int
	for _, c := range frameSeams {
		if c > 0 && c < F-1 && !slices.Contains(interior, c) {
			interior = append(interior, c)
		}
	}
	slices.Sort(interior)
	cut := axes[0].tiles > 1 && len(interior) > 0
	var fiv []ltx2Interval
	var err error
	if cut {
		fiv, err = ltx2SplitAtSeams(append(append([]int{0}, interior...), F-1), axes[0].tiles, axes[0].overlap, F)
	} else {
		fiv, err = ltx2SplitByCount(axes[0].size, axes[0].tiles, axes[0].overlap)
	}
	if err != nil {
		return nil, err
	}
	hiv, err := ltx2SplitByCount(axes[1].size, axes[1].tiles, axes[1].overlap)
	if err != nil {
		return nil, err
	}
	wiv, err := ltx2SplitByCount(axes[2].size, axes[2].tiles, axes[2].overlap)
	if err != nil {
		return nil, err
	}
	var out []LTX2DFRTile
	for _, f := range fiv {
		for _, h := range hiv {
			for _, w := range wiv {
				nf, nh, nw := f.End-f.Start, h.End-h.Start, w.End-w.Start
				var fm []float32
				if cut {
					fm = ltx2Rect(nf, f.LeftRamp)
				} else {
					fm = ltx2Trapezoid(nf, f.LeftRamp, f.RightRamp)
				}
				hm, wm := ltx2Trapezoid(nh, h.LeftRamp, h.RightRamp), ltx2Trapezoid(nw, w.LeftRamp, w.RightRamp)
				wt := make([]float32, 0, nf*nh*nw)
				for _, a := range fm {
					for _, b := range hm {
						for _, c := range wm {
							wt = append(wt, a*b*c)
						}
					}
				}
				out = append(out, LTX2DFRTile{f.Start, f.End, h.Start, h.End, w.Start, w.End, wt})
			}
		}
	}
	return out, nil
}

// ltx2DFRTokenPlan is one tile's token plan (LTX2DFRTokenPlan): the kept
// token indices (base tokens first), one blend weight each, and their
// positions rebased on the tile's first base token ((len(keep), 3, 2)).
type ltx2DFRTokenPlan struct {
	keep    []int
	weights []float32
	coords  []float32
}

// ltx2DFRTilePlan is video_tile_plan: per tile the base tokens in its
// window plus every appended token whose positions overlap the window on
// all three axes, appended tokens weighted 1 / (tiles keeping them).
// coords are the packed sequence's (S, 3, 2).
func ltx2DFRTilePlan(tiles []LTX2DFRTile, coords []float32, F, H, W int) ([]ltx2DFRTokenPlan, error) {
	per := H * W
	nb := F * per
	S := len(coords) / 6
	plans := make([]ltx2DFRTokenPlan, len(tiles))
	keepers := make([]int, S-nb)
	starts := make([][3]float32, len(tiles))
	kept := make([][]bool, len(tiles))
	for ti, t := range tiles {
		var base []int
		for f := t.F0; f < t.F1; f++ {
			for h := t.H0; h < t.H1; h++ {
				for w := t.W0; w < t.W1; w++ {
					base = append(base, f*per+h*W+w)
				}
			}
		}
		var st, en [3]float32
		for a := range 3 {
			for i, b := range base {
				s, e := coords[6*b+2*a], coords[6*b+2*a+1]
				if i == 0 || s < st[a] {
					st[a] = s
				}
				if i == 0 || e > en[a] {
					en[a] = e
				}
			}
		}
		starts[ti] = st
		kept[ti] = make([]bool, S-nb)
		for j := range S - nb {
			c := coords[6*(nb+j):]
			ok := true
			for a := range 3 {
				if !(c[2*a] < en[a] && c[2*a+1] > st[a]) {
					ok = false
				}
			}
			if ok {
				kept[ti][j] = true
				keepers[j]++
			}
		}
		plans[ti].keep = base
	}
	for j, n := range keepers {
		if n == 0 {
			return nil, fmt.Errorf("ltx2 dfr: conditioning token %d falls outside every tile", j)
		}
	}
	for ti, t := range tiles {
		p := &plans[ti]
		p.weights = append([]float32(nil), t.Weight...)
		for j, k := range kept[ti] {
			if k {
				p.keep = append(p.keep, nb+j)
				p.weights = append(p.weights, 1/float32(keepers[j]))
			}
		}
		p.coords = make([]float32, 0, 6*len(p.keep))
		for _, i := range p.keep {
			for a := range 3 {
				p.coords = append(p.coords, coords[6*i+2*a]-starts[ti][a], coords[6*i+2*a+1]-starts[ti][a])
			}
		}
	}
	return plans, nil
}
