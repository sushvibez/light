package cli

import (
	"math"
	"slices"

	"github.com/sushvibez/light/models"
)

// CatVTON's mask for tops (-mask-style catvton): the recipe of its own
// mask maker, AutoMasker.cloth_agnostic_mask(part="upper") in CatVTON's
// model/cloth_masker.py, run as its demo runs it (on the person cropped to
// 3:4 and resized to the try-on size), on the clothes parser's labels.
// AutoMasker reads three maps: DensePose's body parts and SCHP's ATR and LIP
// parses. segformer_b2_clothes's 18 classes are ATR's (same names and ids),
// so the ATR map is the label map; the LIP map would be the same classes
// renumbered (LIP's Coat, Jumpsuits, Glove and Socks never occur), so it
// adds nothing. DensePose's parts come from the labels:
//
//   - torso: Upper-clothes and Dress;
//   - big arms and forearms: the arm classes minus the hands;
//   - hands: the far end of each arm (catvtonHands);
//   - feet: none (AutoMasker keeps them out of the mask; a top's mask does
//     not reach them).
//
// The recipe, with k = max(w, h)/250 and b = max(w, h)/25 (each made odd):
//
//  1. strong protect: the hands dilated by k, within the arms and legs,
//     and the face;
//  2. weak protect: strong, the legs, Skirt, Pants, Hair, and the
//     accessories (Hat, Sunglasses, Bag, shoes, Scarf);
//  3. dense: torso and arms at a quarter size (nearest), dilated by k
//     twice, back to full size (nearest);
//  4. (not weak and not background) or dense; the convex hull of each
//     8-connected piece, filled; minus weak;
//  5. a b x b Gaussian blur (sigma 0.3 ((b-1)/2 - 1) + 0.8), >= 25 of 255;
//  6. or Upper-clothes and Dress, minus strong protect; dilated by k.
//
// The demo then blurs that with PIL's GaussianBlur(9) and the pipeline
// binarises it at 0.5 (catvtonDemoBlur). scripts/verify/ref_catvton_mask.py
// is the reference.

// The class groups AutoMasker's "upper" recipe reads.
var (
	atrArms = []string{"Left-arm", "Right-arm"}
	atrLegs = []string{"Left-leg", "Right-leg"}
	atrBody = []string{"Upper-clothes", "Dress"} // DensePose's torso; also AutoMasker's strong mask
	// with the legs, the weak protect area (besides the strong one)
	atrWeak = []string{"Skirt", "Pants", "Hair", "Hat", "Sunglasses", "Bag", "Left-shoe", "Right-shoe", "Scarf"}
)

// catvtonSize is CatVTON's W x H for -size: 3:4, multiples of 8.
func catvtonSize(size int) (int, int) {
	H := size / 8 * 8
	return H * 3 / 4 / 8 * 8, H
}

func countTrue(m []bool) int {
	n := 0
	for _, v := range m {
		if v {
			n++
		}
	}
	return n
}

// catvtonTopMask is -mask-style catvton's mask for a person of w x h
// parsed as labels (class ids named by names): the labels cropped as
// CatVTON crops the person and resized to W x H (nearest), AutoMasker's
// "upper" mask, the top's -length over the person's bottoms (kept, at the
// person's size), and the demo's blur. Returns the mask at W x H, the same
// at the person's size (nearest; false outside the crop) and the pixels
// -length added.
func catvtonTopMask(labels []uint8, names []string, kept []bool, w, h, W, H int, reach float64) (crop, person []bool, added int) {
	x0, y0, x1, y1 := models.CatVTONCropBox(w, h, W, H)
	cw, ch := x1-x0, y1-y0
	lab := make([]uint8, W*H)
	kc := make([]bool, W*H)
	for y := range H {
		for x := range W {
			i := (y0+y*ch/H)*w + x0 + x*cw/W
			lab[y*W+x], kc[y*W+x] = labels[i], kept[i]
		}
	}
	m := catvtonUpperMask(lab, names, W, H, nil)
	mb := make([]bool, W*H)
	for i, v := range m {
		mb[i] = v == 1
	}
	added = coverBottoms(mb, kc, W, H, reach)
	for i, v := range mb {
		m[i] = 0
		if v {
			m[i] = 1
		}
	}
	crop = catvtonDemoBlur(m, W, H)
	person = make([]bool, w*h)
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			person[y*w+x] = crop[((y-y0)*H/ch)*W+(x-x0)*W/cw]
		}
	}
	return crop, person, added
}

// autoMaskSteps are a run's kernel sizes and each step's pixel count.
type autoMaskSteps struct {
	DilateKernel, BlurKernel                                                int
	Hands, HandsProtect, StrongProtect, WeakProtect, Background, StrongMask int
	Dense, PreHull, Hull, Blurred, Mask                                     int
}

// classMask is 1 where the label is one of names.
func classMask(lab []uint8, labels []string, names ...string) []uint8 {
	want := make([]bool, 256)
	for i, l := range labels {
		if slices.Contains(names, l) {
			want[i] = true
		}
	}
	m := make([]uint8, len(lab))
	for i, l := range lab {
		if want[l] {
			m[i] = 1
		}
	}
	return m
}

func count(m []uint8) int {
	n := 0
	for _, v := range m {
		if v != 0 {
			n++
		}
	}
	return n
}

func oddKernel(v int) int {
	if v%2 == 0 {
		return v + 1
	}
	return v
}

// catvtonUpperMask is AutoMasker's "upper" mask (1: repaint) for a label
// map (segformer_b2_clothes classes named by labels) at w x h; st, if not
// nil, receives the steps.
func catvtonUpperMask(lab []uint8, labels []string, w, h int, st *autoMaskSteps) []uint8 {
	n := w * h
	k := oddKernel(max(w, h) / 250)
	b := oddKernel(max(w, h) / 25)
	arms := classMask(lab, labels, atrArms...)
	legs := classMask(lab, labels, atrLegs...)
	body := classMask(lab, labels, atrBody...)
	face := classMask(lab, labels, "Face")
	bg := classMask(lab, labels, "Background")
	hands := catvtonHands(lab, labels, w, h)

	handsProt := maxFilter(hands, w, h, k)
	strong, weak, dense := make([]uint8, n), classMask(lab, labels, append(slices.Clone(atrLegs), atrWeak...)...), make([]uint8, n)
	for i := range n {
		handsProt[i] &= arms[i] | legs[i]
		strong[i] = handsProt[i] | face[i]
		weak[i] |= strong[i]
		if body[i] == 1 || (arms[i] == 1 && hands[i] == 0) {
			dense[i] = 1
		}
	}
	// A quarter size by nearest (cv2.resize fx=0.25: min(4x, w-1)), dilated
	// twice, and back (fx=4: x/4).
	sw, sh := int(math.RoundToEven(float64(w)*0.25)), int(math.RoundToEven(float64(h)*0.25))
	small := make([]uint8, sw*sh)
	for y := range sh {
		for x := range sw {
			small[y*sw+x] = dense[min(4*y, h-1)*w+min(4*x, w-1)]
		}
	}
	small = maxFilter(maxFilter(small, sw, sh, k), sw, sh, k)
	for y := range h {
		for x := range w {
			dense[y*w+x] = small[min(y/4, sh-1)*sw+min(x/4, sw-1)]
		}
	}
	m := make([]uint8, n)
	for i := range n {
		if (weak[i] == 0 && bg[i] == 0) || dense[i] == 1 {
			m[i] = 1
		}
	}
	pre := count(m)
	m = hullFill(m, w, h)
	hull := count(m)
	g := make([]uint8, n)
	for i := range n {
		if m[i] == 1 && weak[i] == 0 {
			g[i] = 255
		}
	}
	g = gaussianBlurCV(g, w, h, b)
	blurred := 0
	for i := range n {
		m[i] = 0
		if g[i] >= 25 {
			m[i] = 1
			blurred++
		}
		if (m[i] == 1 || body[i] == 1) && strong[i] == 0 {
			m[i] = 1
		} else {
			m[i] = 0
		}
	}
	m = maxFilter(m, w, h, k)
	if st != nil {
		*st = autoMaskSteps{DilateKernel: k, BlurKernel: b, Hands: count(hands), HandsProtect: count(handsProt),
			StrongProtect: count(strong), WeakProtect: count(weak), Background: count(bg), StrongMask: count(body),
			Dense: count(dense), PreHull: pre, Hull: hull, Blurred: blurred, Mask: count(m)}
	}
	return m
}

// catvtonHands stands in for DensePose's hands: for each 8-connected piece
// of the arm classes, the pixels whose 3-4 chamfer distance inside the arm
// from its root (the arm's pixel nearest the face box's centre, first in
// scan order; no face: the image's top centre) is within a face height (no
// face: h/10) of the arm's farthest. A hand is about as long as the face.
func catvtonHands(lab []uint8, labels []string, w, h int) []uint8 {
	arms := classMask(lab, labels, atrArms...)
	face := classMask(lab, labels, "Face")
	fy0, fy1, fx0, fx1 := h, -1, w, -1
	for i, v := range face {
		if v == 1 {
			y, x := i/w, i%w
			fy0, fy1, fx0, fx1 = min(fy0, y), max(fy1, y), min(fx0, x), max(fx1, x)
		}
	}
	faceH, cy2, cx2 := max(1, h/10), -1, w-1 // twice the centre
	if fy1 >= 0 {
		faceH, cy2, cx2 = fy1-fy0+1, fy0+fy1, fx0+fx1
	}
	reach := 3 * faceH
	hands := make([]uint8, w*h)
	comp := make([]int32, w*h) // component id + 1
	dist := make([]int32, w*h)
	var buckets [][]int
	var stack, pix []int
	id := int32(0)
	for s := range w * h {
		if arms[s] == 0 || comp[s] != 0 {
			continue
		}
		id++
		comp[s] = id
		stack, pix = append(stack[:0], s), pix[:0]
		for len(stack) > 0 {
			p := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			pix = append(pix, p)
			y, x := p/w, p%w
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					yy, xx := y+dy, x+dx
					if yy >= 0 && yy < h && xx >= 0 && xx < w && arms[yy*w+xx] == 1 && comp[yy*w+xx] == 0 {
						comp[yy*w+xx] = id
						stack = append(stack, yy*w+xx)
					}
				}
			}
		}
		root, best := -1, 0
		for _, p := range pix {
			y, x := p/w, p%w
			d := (2*y-cy2)*(2*y-cy2) + (2*x-cx2)*(2*x-cx2)
			if root < 0 || d < best || (d == best && p < root) {
				root, best = p, d
			}
		}
		for _, p := range pix {
			dist[p] = math.MaxInt32
		}
		dist[root] = 0
		buckets = append(buckets[:0], []int{root})
		far := int32(0)
		for d := 0; d < len(buckets); d++ {
			for _, p := range buckets[d] {
				if dist[p] != int32(d) {
					continue
				}
				far = int32(d)
				y, x := p/w, p%w
				for dy := -1; dy <= 1; dy++ {
					for dx := -1; dx <= 1; dx++ {
						yy, xx := y+dy, x+dx
						if (dy == 0 && dx == 0) || yy < 0 || yy >= h || xx < 0 || xx >= w || comp[yy*w+xx] != id {
							continue
						}
						nd := d + 3
						if dy != 0 && dx != 0 {
							nd = d + 4
						}
						q := yy*w + xx
						if int32(nd) < dist[q] {
							dist[q] = int32(nd)
							for len(buckets) <= nd {
								buckets = append(buckets, nil)
							}
							buckets[nd] = append(buckets[nd], q)
						}
					}
				}
			}
			buckets[d] = buckets[d][:0]
		}
		for _, p := range pix {
			if dist[p] >= far-int32(reach) {
				hands[p] = 1
			}
		}
	}
	return hands
}

// maxFilter is cv2.dilate with a k x k kernel of ones: the maximum over the
// window, the outside never counting.
func maxFilter(m []uint8, w, h, k int) []uint8 {
	r := k / 2
	t, out := make([]uint8, len(m)), make([]uint8, len(m))
	for y := range h {
		for x := range w {
			v := uint8(0)
			for xx := max(0, x-r); xx <= min(w-1, x+r); xx++ {
				v = max(v, m[y*w+xx])
			}
			t[y*w+x] = v
		}
	}
	for y := range h {
		for x := range w {
			v := uint8(0)
			for yy := max(0, y-r); yy <= min(h-1, y+r); yy++ {
				v = max(v, t[yy*w+x])
			}
			out[y*w+x] = v
		}
	}
	return out
}

// hullFill is AutoMasker's hull_mask (findContours RETR_EXTERNAL,
// convexHull, fillPoly): every 8-connected piece of m replaced by its
// filled convex hull (the pixels whose centres are inside it or on its
// edge).
func hullFill(m []uint8, w, h int) []uint8 {
	out := make([]uint8, len(m))
	seen := make([]bool, len(m))
	var stack []int
	for s := range m {
		if m[s] == 0 || seen[s] {
			continue
		}
		seen[s] = true
		stack = append(stack[:0], s)
		lo, hi := map[int]int{}, map[int]int{} // each row's extreme x
		for len(stack) > 0 {
			p := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			y, x := p/w, p%w
			if v, ok := lo[y]; !ok || x < v {
				lo[y] = x
			}
			if v, ok := hi[y]; !ok || x > v {
				hi[y] = x
			}
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					yy, xx := y+dy, x+dx
					if yy >= 0 && yy < h && xx >= 0 && xx < w && m[yy*w+xx] != 0 && !seen[yy*w+xx] {
						seen[yy*w+xx] = true
						stack = append(stack, yy*w+xx)
					}
				}
			}
		}
		var pts [][2]int
		for y, x := range lo {
			pts = append(pts, [2]int{x, y}, [2]int{hi[y], y})
		}
		fillHull(out, convexHull(pts), w)
	}
	return out
}

// convexHull is Andrew's monotone chain over (x, y) points, without
// collinear points.
func convexHull(pts [][2]int) [][2]int {
	slices.SortFunc(pts, func(a, b [2]int) int {
		if a[0] != b[0] {
			return a[0] - b[0]
		}
		return a[1] - b[1]
	})
	pts = slices.Compact(pts)
	if len(pts) <= 2 {
		return pts
	}
	cross := func(o, a, b [2]int) int { return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0]) }
	var lo, hi [][2]int
	for _, p := range pts {
		for len(lo) >= 2 && cross(lo[len(lo)-2], lo[len(lo)-1], p) <= 0 {
			lo = lo[:len(lo)-1]
		}
		lo = append(lo, p)
	}
	for i := len(pts) - 1; i >= 0; i-- {
		p := pts[i]
		for len(hi) >= 2 && cross(hi[len(hi)-2], hi[len(hi)-1], p) <= 0 {
			hi = hi[:len(hi)-1]
		}
		hi = append(hi, p)
	}
	return append(lo[:len(lo)-1], hi[:len(hi)-1]...)
}

// fillHull sets the pixels whose centres are inside or on the hull (one or
// two points: the point, or the segment's pixels on its line).
func fillHull(out []uint8, hull [][2]int, w int) {
	x0, y0, x1, y1 := hull[0][0], hull[0][1], hull[0][0], hull[0][1]
	for _, p := range hull {
		x0, y0, x1, y1 = min(x0, p[0]), min(y0, p[1]), max(x1, p[0]), max(y1, p[1])
	}
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			in := true
			switch len(hull) {
			case 1:
			case 2:
				a, b := hull[0], hull[1]
				in = (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]) == 0
			default:
				for i := range hull {
					a, b := hull[i], hull[(i+1)%len(hull)]
					if (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]) < 0 {
						in = false
						break
					}
				}
			}
			if in {
				out[y*w+x] = 1
			}
		}
	}
}

// gaussianBlurCV is cv2.GaussianBlur(m, (k, k), 0) in float64 (sigma
// 0.3 ((k-1)/2 - 1) + 0.8, BORDER_REFLECT_101), rounded once; OpenCV's
// 8-bit path uses fixed-point weights instead (at most a grey level off).
func gaussianBlurCV(m []uint8, w, h, k int) []uint8 {
	sigma := 0.3*(float64(k-1)*0.5-1) + 0.8
	g := make([]float64, k)
	s := 0.0
	for i := range k {
		d := float64(i) - float64(k-1)/2
		g[i] = math.Exp(-(d * d) / (2 * sigma * sigma))
		s += g[i]
	}
	for i := range g {
		g[i] /= s
	}
	r := k / 2
	refl := func(i, n int) int {
		if i < 0 {
			i = -i
		}
		if i > n-1 {
			i = 2*(n-1) - i
		}
		return i
	}
	t := make([]float64, w*h)
	for y := range h {
		for x := range w {
			acc := 0.0
			for d := range k {
				acc += g[d] * float64(m[y*w+refl(x+d-r, w)])
			}
			t[y*w+x] = acc
		}
	}
	out := make([]uint8, w*h)
	for y := range h {
		for x := range w {
			acc := 0.0
			for d := range k {
				acc += g[d] * t[refl(y+d-r, h)*w+x]
			}
			out[y*w+x] = uint8(min(255, max(0, math.Floor(acc+0.5))))
		}
	}
	return out
}

// catvtonDemoBlur is what CatVTON's demo does to AutoMasker's mask:
// VaeImageProcessor.blur (PIL's GaussianBlur, radius 9) and the pipeline's
// binarisation at 0.5 (>= 128 of 255).
func catvtonDemoBlur(m []uint8, w, h int) []bool {
	g := make([]uint8, len(m))
	for i, v := range m {
		g[i] = 255 * v
	}
	g = pilGaussianBlur(g, w, h, 9, 3)
	out := make([]bool, len(m))
	for i, v := range g {
		out[i] = v >= 128
	}
	return out
}

// pilGaussianBlur is Pillow's GaussianBlur on an L image (BoxBlur.c):
// passes extended box blurs along the rows, then along the columns, each
// rounding to 8 bits, the edges repeated.
func pilGaussianBlur(m []uint8, w, h int, radius float32, passes int) []uint8 {
	sigma2 := radius * radius / float32(passes)
	L := float32(math.Sqrt(float64(12*sigma2 + 1)))
	l := float32(math.Floor(float64((L - 1) / 2)))
	a := (2*l + 1) * (l*(l+1) - 3*sigma2)
	a /= 6 * (sigma2 - (l+1)*(l+1))
	fr := l + a
	x := slices.Clone(m)
	for range passes {
		x = pilLineBlur(x, w, h, fr)
	}
	t := make([]uint8, len(x)) // transposed
	for y := range h {
		for i := range w {
			t[i*h+y] = x[y*w+i]
		}
	}
	for range passes {
		t = pilLineBlur(t, h, w, fr)
	}
	for y := range h {
		for i := range w {
			x[y*w+i] = t[i*h+y]
		}
	}
	return x
}

// pilLineBlur is ImagingLineBoxBlur8 over each row of a w x h image.
func pilLineBlur(m []uint8, w, h int, fr float32) []uint8 {
	r := int(fr)
	ww := uint64(float32(1<<24) / (fr*2 + 1))
	fw := (uint64(1<<24) - uint64(2*r+1)*ww) / 2
	out := make([]uint8, len(m))
	at := func(row []uint8, i int) uint64 { return uint64(row[min(max(i, 0), w-1)]) }
	for y := range h {
		row := m[y*w : (y+1)*w]
		acc := uint64(0)
		for i := -r; i <= r; i++ {
			acc += at(row, i)
		}
		for x := range w {
			if x > 0 {
				acc += at(row, x+r) - at(row, x-r-1)
			}
			bulk := acc*ww + (at(row, x-r-1)+at(row, x+r+1))*fw
			out[y*w+x] = uint8((bulk + 1<<23) >> 24)
		}
	}
	return out
}
