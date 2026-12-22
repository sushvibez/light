package models

import (
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Pixal3D (TencentARC/Pixal3D, MIT) is TRELLIS.2 with pixel-aligned image
// conditioning: each flow block's cross attention to the image tokens
// (only DINOv3's CLS and register tokens here) is summed with a per-block
// proj_linear of image features back-projected to the block's voxel
// tokens (image_attn_mode "proj", see Trellis2Flow.ForwardProj). The
// features are DinoV3ProjFeatureExtractor's: the voxel grid's centres in
// [−1, 1]³, rotated into Blender's frame and scaled by 1 / (2 ·
// mesh_scale), are projected through a pinhole camera looking along +y
// from (0, −distance, 0) (horizontal field of view camera_angle_x, a 32 mm
// sensor) and the DINOv3 patch-token map is sampled there bilinearly
// (grid_sample, align_corners false, border padding). The shape and
// texture stages concatenate a second sample from NAF's upsampling of the
// patch map (valeoai/NAF, Apache-2.0): neighbourhood attention from the
// pixels of a small conv encoder of the image to the patch tokens.

// Pixal3DCamera is the pipeline's camera_params.
type Pixal3DCamera struct {
	FOV       float64 // camera_angle_x, radians
	Distance  float64
	MeshScale float64 // 0: 1
}

// Pixal3DDistance is inference.py's distance_from_fov: the camera distance
// at which the grid point (−1, 0, 0) projects to pixel −extend of a
// res-pixel image (res 512, extend 0 in the released inference).
func Pixal3DDistance(fov, meshScale float64, res, extend int) float64 {
	if meshScale == 0 {
		meshScale = 1
	}
	t := float32(math.Tan(float64(float32(fov / 2))))
	f := float32(16) / t * float32(res) / 32
	xw := float64(float32(-1) / float32(meshScale) / 2)
	xndc := float64(-extend) - float64(res)/2
	return float64(f) * xw / xndc
}

// pixal3dLinspace is torch.linspace(−1, 1, R) in F32.
func pixal3dLinspace(R int) []float32 {
	v := make([]float32, R)
	if R == 1 {
		v[0] = -1
		return v
	}
	step := float32(2) / float32(R-1)
	half := R / 2
	for i := range R {
		if i < half {
			v[i] = -1 + float32(i)*step
		} else {
			v[i] = 1 - float32(R-1-i)*step
		}
	}
	return v
}

// Pixal3DProject is ProjGrid's projection of the voxels coords of an R³
// grid (index (x, y, z) of meshgrid "ij") for a res-pixel image:
// grid_sample's normalised positions (x, y in [−1, 1] at the image edges)
// as project_points_to_image_batch computes them in F32.
func Pixal3DProject(cam Pixal3DCamera, res, R int, coords [][3]int32) [][2]float32 {
	ms := float32(cam.MeshScale)
	if ms == 0 {
		ms = 1
	}
	lin := pixal3dLinspace(R)
	half := float32(cam.FOV) / 2
	fl := float32(16) / float32(math.Tan(float64(half)))
	fp := fl * float32(res) / 32
	d := float32(cam.Distance)
	out := make([][2]float32, len(coords))
	for i, c := range coords {
		gx, gy, gz := lin[c[0]], lin[c[1]], lin[c[2]]
		// (x, y, z) @ rot^T = (x, −z, y), then / scale / 2.
		wx, wy, wz := gx/ms/2, -gz/ms/2, gy/ms/2
		// world to camera (the front view's inverse): (x, z, −y − d).
		xc, yc, zc := wx, wz, -wy-d
		den := -zc + 1e-8
		xn, yn := fp*xc/den, fp*yc/den
		px, py := xn+float32(res)/2, -yn+float32(res)/2
		out[i] = [2]float32{(px+0.5)/float32(res)*2 - 1, (py+0.5)/float32(res)*2 - 1}
	}
	return out
}

// pixal3dCorners is grid_sample's bilinear stencil (align_corners false,
// border padding) of a normalised position on an H × W map: the four
// pixels (y, x) and their weights.
func pixal3dCorners(p [2]float32, H, W int) (ys, xs [4]int, ws [4]float32) {
	unnorm := func(v float32, n int) float32 {
		u := ((v+1)*float32(n) - 1) / 2
		return min(max(u, 0), float32(n-1))
	}
	ix, iy := unnorm(p[0], W), unnorm(p[1], H)
	x0, y0 := int(math.Floor(float64(ix))), int(math.Floor(float64(iy)))
	tx, ty := ix-float32(x0), iy-float32(y0)
	x1, y1 := min(x0+1, W-1), min(y0+1, H-1)
	// nw, ne, sw, se as grid_sampler_2d weights them.
	ys, xs = [4]int{y0, y0, y1, y1}, [4]int{x0, x1, x0, x1}
	ws = [4]float32{(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty}
	// A corner past the edge has weight 0 (only at ix = W − 1 exactly).
	if x0+1 > W-1 {
		ws[1], ws[3] = 0, 0
	}
	if y0+1 > H-1 {
		ws[2], ws[3] = 0, 0
	}
	return
}

// Pixal3DSample samples a host feature map fm (H, W, C) at the positions
// (Pixal3DProject's): (len(pos), C).
func Pixal3DSample(fm []float32, H, W, C int, pos [][2]float32) []float32 {
	out := make([]float32, len(pos)*C)
	pixal3dParallel(len(pos), func(i int) {
		ys, xs, ws := pixal3dCorners(pos[i], H, W)
		o := out[i*C : (i+1)*C]
		for k := range 4 {
			if ws[k] == 0 {
				continue
			}
			row := fm[(ys[k]*W+xs[k])*C:][:C]
			for c, v := range row {
				o[c] += ws[k] * v
			}
		}
	})
	return out
}

func pixal3dParallel(n int, f func(i int)) {
	w := min(runtime.GOMAXPROCS(0), max(n/64, 1))
	var wg sync.WaitGroup
	for k := range w {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := k; i < n; i += w {
				f(i)
			}
		}()
	}
	wg.Wait()
}

// --- NAF ---------------------------------------------------------------------------

// NAFConfig is NAF's constructor arguments (the released model: dim 256,
// 4 attention and 4 RoPE heads, a 9 × 9 window, RoPE base 100).
type NAFConfig struct {
	Dim, HeadsAttn, HeadsRope, Kernel int
	RopeBase                          float64
}

type nafEncBlock struct{ N1W, N1B, C1W, C1B, N2W, N2B, C2W, C2B *tensor.Tensor }

type nafEncoder struct {
	InW, InB *tensor.Tensor
	Blocks   []nafEncBlock
	K        int // kernel size (1 or 3, reflect padding)
}

// NAF is valeoai/NAF's NAF module (Neighborhood Attention Filtering): a
// feature upsampler guided by the image.
type NAF struct {
	Cfg      NAFConfig
	Enc, Sem nafEncoder
	Periods  []float32 // RoPE periods, (Dim / HeadsRope) / 4
	dev      device.Device
}

// LoadNAF loads NAF weights (naf_release.pth from the valeoai/NAF
// release, or a .safetensors state dict) onto dev. Dim comes from the
// weights; heads, window and RoPE base are the released defaults.
func LoadNAF(path string, dev device.Device) (*NAF, error) {
	var sd map[string]*tensor.Tensor
	var err error
	if strings.EqualFold(filepath.Ext(path), ".safetensors") {
		sd, _, err = safetensors.LoadFiles([]string{path}, device.CPU())
	} else {
		sd, err = pth.Load(path, "", device.CPU())
	}
	if err != nil {
		return nil, fmt.Errorf("naf %s: %w", path, err)
	}
	return LoadNAFFrom(sd, NAFConfig{HeadsAttn: 4, HeadsRope: 4, Kernel: 9, RopeBase: 100}, dev)
}

// LoadNAFFrom builds NAF from a state dict (cfg.Dim 0: from the weights).
func LoadNAFFrom(sd map[string]*tensor.Tensor, cfg NAFConfig, dev device.Device) (*NAF, error) {
	l := &idolLoader{hf: sd, dev: dev}
	w := sd["image_encoder.encoder.0.weight"]
	if w == nil {
		return nil, fmt.Errorf("naf: missing image_encoder.encoder.0.weight (not a NAF state dict)")
	}
	if cfg.Dim == 0 {
		cfg.Dim = 2 * w.Dim(0)
	}
	if cfg.Dim%(4*cfg.HeadsRope) != 0 || cfg.Dim%cfg.HeadsAttn != 0 || cfg.Kernel%2 == 0 {
		return nil, fmt.Errorf("naf: dim %d, heads %d / %d, kernel %d", cfg.Dim, cfg.HeadsAttn, cfg.HeadsRope, cfg.Kernel)
	}
	n := &NAF{Cfg: cfg, dev: dev}
	enc := func(p string, k int) nafEncoder {
		e := nafEncoder{InW: l.param(p + ".0.weight"), InB: l.param(p + ".0.bias"), K: k}
		for i := 1; ; i++ {
			b := fmt.Sprintf("%s.%d", p, i)
			if _, ok := sd[b+".conv1.weight"]; !ok {
				break
			}
			e.Blocks = append(e.Blocks, nafEncBlock{
				N1W: l.param(b + ".norm1.weight"), N1B: l.param(b + ".norm1.bias"),
				C1W: l.param(b + ".conv1.weight"), C1B: l.param(b + ".conv1.bias"),
				N2W: l.param(b + ".norm2.weight"), N2B: l.param(b + ".norm2.bias"),
				C2W: l.param(b + ".conv2.weight"), C2B: l.param(b + ".conv2.bias")})
		}
		return e
	}
	n.Enc, n.Sem = enc("image_encoder.encoder", 1), enc("image_encoder.sem_encoder", 3)
	if l.err != nil {
		return nil, fmt.Errorf("naf: %w", l.err)
	}
	dh := cfg.Dim / cfg.HeadsRope
	if _, ok := sd["image_encoder.rope.periods"]; ok {
		n.Periods = l.host("image_encoder.rope.periods")
	} else {
		n.Periods = make([]float32, dh/4)
		for i := range n.Periods {
			n.Periods[i] = float32(math.Pow(cfg.RopeBase, float64(float32(2*i)/float32(dh/2))))
		}
	}
	if l.err != nil || len(n.Periods) != dh/4 {
		return nil, fmt.Errorf("naf: rope periods %d, want %d (%v)", len(n.Periods), dh/4, l.err)
	}
	return n, nil
}

func (e *nafEncoder) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	conv := func(x, w, b *tensor.Tensor) *tensor.Tensor {
		if e.K > 1 {
			p := e.K / 2
			x = o.do(func() (*tensor.Tensor, error) { return reflectPad(x, 2, p) })
			x = o.do(func() (*tensor.Tensor, error) { return reflectPad(x, 3, p) })
		}
		return o.do(func() (*tensor.Tensor, error) { return ops.Conv2d(x, w, b, [2]int{1, 1}, [2]int{0, 0}) })
	}
	gn := func(x, w, b *tensor.Tensor) *tensor.Tensor {
		return o.un(ops.SiLU, o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(x, w, b, 8, 1e-5) }))
	}
	x = conv(x, e.InW, e.InB)
	for _, b := range e.Blocks {
		// EncBlock with residual=False and equal widths: no skip.
		x = conv(gn(x, b.N1W, b.N1B), b.C1W, b.C1B)
		x = conv(gn(x, b.N2W, b.N2B), b.C2W, b.C2B)
	}
	return x
}

// NAFMap is NAF's upsampled feature map (C, OH, OW) of a low-resolution
// map (C, H, W), evaluated lazily per pixel on the host.
type NAFMap struct {
	OH, OW, H, W, C int
	cfg             NAFConfig
	q               []float32 // (OH·OW, Dim) the queries (encoder + RoPE)
	k               []float32 // (H·W, Dim) the keys (queries average-pooled)
	v               []float32 // (H·W, C) the values (the low-resolution features)
	winY, winX      [][]int   // per output row / column: the window's low-resolution indices
}

// Upsample runs NAF's image encoder on image (1, 3, S, S) in [0, 1] (on
// the device) and prepares the attention from its output pixels (OH, OW)
// to the low-resolution features lr (H, W, C) on the host.
func (n *NAF) Upsample(image *tensor.Tensor, lr []float32, H, W, C, OH, OW int) (*NAFMap, error) {
	cfg := n.Cfg
	if image.Rank() != 4 || image.Dim(0) != 1 || image.Dim(1) != 3 {
		return nil, fmt.Errorf("naf: image %v, want (1, 3, H, W)", image.Shape())
	}
	if len(lr) != H*W*C || C%cfg.HeadsAttn != 0 {
		return nil, fmt.Errorf("naf: %d low-resolution values for %d x %d x %d (%d heads)", len(lr), H, W, C, cfg.HeadsAttn)
	}
	if OH < H || OW < W {
		return nil, fmt.Errorf("naf: output %dx%d smaller than the features' %dx%d", OH, OW, H, W)
	}
	if image.Dim(2) > 4*OH || image.Dim(3) > 4*OW {
		return nil, fmt.Errorf("naf: image %dx%d over 4x the output %dx%d (the encoder's bilinear pre-resize is not ported)",
			image.Dim(2), image.Dim(3), OH, OW)
	}
	o := &iop{}
	x := o.cat(1, n.Enc.forward(o, image), n.Sem.forward(o, image))
	if o.err == nil && (x.Dim(2) != OH || x.Dim(3) != OW) {
		x = o.do(func() (*tensor.Tensor, error) { return ops.AdaptiveAvgPool2d(x, OH, OW) })
	}
	if o.err != nil {
		return nil, fmt.Errorf("naf encoder: %w", o.err)
	}
	host := o.toHost(x)
	if o.err != nil {
		return nil, o.err
	}
	D, P := cfg.Dim, OH*OW
	m := &NAFMap{OH: OH, OW: OW, H: H, W: W, C: C, cfg: cfg, v: lr}
	// (D, OH·OW) → (OH·OW, D) with RoPE per head: x·cos + rotate_half(x)·sin,
	// angles 2π·[y | x coord] / period (coords (i + 0.5) / n · 2 − 1), the
	// [u, v] frequencies tiled twice.
	m.q = make([]float32, P*D)
	dh := D / cfg.HeadsRope
	nf := len(n.Periods)
	coord := func(i, n int) float32 { return (float32(i)+0.5)/float32(n)*2 - 1 }
	twoPi := float32(2 * math.Pi)
	pixal3dParallel(OH, func(y int) {
		ang := make([]float32, dh)
		cs, sn := make([]float32, dh), make([]float32, dh)
		cy := coord(y, OH)
		for xx := range OW {
			cx := coord(xx, OW)
			for f := range nf {
				ang[f] = twoPi * cy / n.Periods[f]
				ang[nf+f] = twoPi * cx / n.Periods[f]
			}
			copy(ang[2*nf:], ang[:2*nf])
			for i := range dh {
				cs[i] = float32(math.Cos(float64(ang[i])))
				sn[i] = float32(math.Sin(float64(ang[i])))
			}
			p := y*OW + xx
			row := m.q[p*D : (p+1)*D]
			for h := range cfg.HeadsRope {
				base := h * dh
				for i := range dh {
					v := host[(base+i)*P+p]
					var r float32
					if i < dh/2 {
						r = -host[(base+i+dh/2)*P+p]
					} else {
						r = host[(base+i-dh/2)*P+p]
					}
					row[base+i] = v*cs[i] + r*sn[i]
				}
			}
		}
	})
	// Keys: adaptive_avg_pool2d of the rotated queries to (H, W).
	m.k = make([]float32, H*W*D)
	pixal3dParallel(H, func(i int) {
		y0, y1 := i*OH/H, ((i+1)*OH+H-1)/H
		acc := make([]float64, D)
		for j := range W {
			x0, x1 := j*OW/W, ((j+1)*OW+W-1)/W
			clear(acc)
			for y := y0; y < y1; y++ {
				for xx := x0; xx < x1; xx++ {
					for c, v := range m.q[(y*OW+xx)*D:][:D] {
						acc[c] += float64(v)
					}
				}
			}
			cnt := float64((y1 - y0) * (x1 - x0))
			for c := range D {
				m.k[(i*W+j)*D+c] = float32(acc[c] / cnt)
			}
		}
	})
	m.winY, m.winX = nafWindows(OH, H, cfg.Kernel), nafWindows(OW, W, cfg.Kernel)
	return m, nil
}

// nafWindows is, per position i of an output axis of length n, the
// low-resolution indices of its neighbourhood: NATTEN's window (dilation d
// = n / lr: the k positions of i's dilation group around it, clamped
// inside the group) mapped through the nearest-exact resize of the keys
// and values from lr to n.
func nafWindows(n, lr, k int) [][]int {
	d := max(n/lr, 1)
	wl, wr := k/2, k/2+k%2-1
	scale := float32(lr) / float32(n)
	out := make([][]int, n)
	for i := range n {
		r, ig := i%d, i/d
		L := n/d + 1 - (r+d-n%d)/d
		lead := min(ig, L-1)
		s := max(lead-wl, 0)
		if lead+wr >= L {
			s += L - wr - lead - 1
		}
		w := make([]int, k)
		for t := range k {
			p := (s+t)*d + r
			w[t] = min(int(math.Floor(float64((float32(p)+0.5)*scale))), lr-1)
		}
		out[i] = w
	}
	return out
}

// Accumulate adds wt × the upsampled feature at pixel (y, x) to out (C).
func (m *NAFMap) Accumulate(y, x int, wt float32, out []float32) {
	cfg := m.cfg
	D, nh := cfg.Dim, cfg.HeadsAttn
	dq, dv := D/nh, m.C/nh
	k2 := cfg.Kernel * cfg.Kernel
	idx := make([]int, 0, k2)
	for _, a := range m.winY[y] {
		for _, b := range m.winX[x] {
			idx = append(idx, a*m.W+b)
		}
	}
	q := m.q[(y*m.OW+x)*D:][:D]
	scale := 1 / math.Sqrt(float64(dq))
	s := make([]float64, k2)
	for h := range nh {
		qh := q[h*dq : (h+1)*dq]
		mx := math.Inf(-1)
		for t, j := range idx {
			kh := m.k[j*D+h*dq:][:dq]
			var dot float64
			for c, v := range qh {
				dot += float64(v) * float64(kh[c])
			}
			s[t] = dot * scale
			mx = math.Max(mx, s[t])
		}
		var sum float64
		for t := range s {
			s[t] = math.Exp(s[t] - mx)
			sum += s[t]
		}
		oh := out[h*dv : (h+1)*dv]
		for t, j := range idx {
			a := float32(s[t] / sum * float64(wt))
			for c, v := range m.v[j*m.C+h*dv:][:dv] {
				oh[c] += a * v
			}
		}
	}
}

// Sample is Pixal3DSample on the upsampled map (evaluating only the
// pixels the positions need): (len(pos), C).
func (m *NAFMap) Sample(pos [][2]float32) []float32 {
	C := m.C
	out := make([]float32, len(pos)*C)
	pixal3dParallel(len(pos), func(i int) {
		ys, xs, ws := pixal3dCorners(pos[i], m.OH, m.OW)
		for k := range 4 {
			if ws[k] != 0 {
				m.Accumulate(ys[k], xs[k], ws[k], out[i*C:(i+1)*C])
			}
		}
	})
	return out
}

// Pixel is the upsampled feature (C) at pixel (y, x).
func (m *NAFMap) Pixel(y, x int) []float32 {
	out := make([]float32, m.C)
	m.Accumulate(y, x, 1, out)
	return out
}

// --- conditioning --------------------------------------------------------------------

// Pixal3DImage is DinoV3ProjFeatureExtractor's output before the
// projection: the global tokens (1, 1 + registers, D) and the patch map
// (H, W, D) on the host, plus NAF's upsampling of it when the stage uses
// one.
type Pixal3DImage struct {
	Global   *tensor.Tensor
	Patch    []float32
	H, W, D  int
	ImageRes int // the encoder's input size (the projection's image_resolution)
	NAF      *NAFMap
}

// Pixal3DEncode splits DINOv3's normalised tokens (1, 1 + reg + H·W, D)
// (IdolImageTokens of DINOv3.Hidden at a res-pixel image) into the global
// tokens and the patch map.
func Pixal3DEncode(tokens *tensor.Tensor, registers, res, patch int) (*Pixal3DImage, error) {
	H := res / patch
	if tokens.Rank() != 3 || tokens.Dim(0) != 1 || tokens.Dim(1) != 1+registers+H*H {
		return nil, fmt.Errorf("pixal3d: tokens %v for a %d px image (patch %d, %d registers)", tokens.Shape(), res, patch, registers)
	}
	D := tokens.Dim(2)
	o := &iop{}
	g := o.narrow(tokens, 1, 0, 1+registers)
	g = o.reshape(g, 1, 1+registers, D)
	p := o.toHost(o.narrow(tokens, 1, 1+registers, H*H))
	if o.err != nil {
		return nil, o.err
	}
	return &Pixal3DImage{Global: g, Patch: p, H: H, W: H, D: D, ImageRes: res}, nil
}

// Project is the projected features of the voxels coords of an R³ grid:
// the patch map's sample, then NAF's when set, (len(coords), D or 2·D).
func (im *Pixal3DImage) Project(cam Pixal3DCamera, R int, coords [][3]int32) []float32 {
	pos := Pixal3DProject(cam, im.ImageRes, R, coords)
	lr := Pixal3DSample(im.Patch, im.H, im.W, im.D, pos)
	if im.NAF == nil {
		return lr
	}
	hr := im.NAF.Sample(pos)
	D := im.D
	out := make([]float32, len(coords)*2*D)
	for i := range coords {
		copy(out[i*2*D:], lr[i*D:(i+1)*D])
		copy(out[i*2*D+D:], hr[i*D:(i+1)*D])
	}
	return out
}
