package models

import (
	"fmt"
	"image"
	"math"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Torchvision's RAFT optical flow (torchvision.models.optical_flow
// raft_large, raft_small): a feature encoder (instance norm) on both
// frames and a context encoder (batch norm for large, none for small) on
// the first, all-pairs correlation of the 1/8 feature maps with a 4-level
// average-pooled pyramid, then num_flow_updates iterations of: the
// correlation looked up around the current estimate (bilinear, zero
// outside, a (2r + 1)² window per level), the motion encoder, the ConvGRU
// (large: a 1 x 5 and a 5 x 1 GRU; small: one 3 x 3), the flow head; the
// 1/8 flow upsampled with the learned convex mask (large) or bilinearly
// (small). Widths, the radius and the GRU kernels come from the weights.
// The correlation pyramid, its lookup and the upsampling run on the host.

// TVFlowWeights is one torchvision optical flow weights enum.
type TVFlowWeights struct {
	Arch, Name, URL string
	Default         bool
}

// File is the weights' file name (the URL's last element).
func (w TVFlowWeights) File() string { return w.URL[strings.LastIndex(w.URL, "/")+1:] }

var tvFlowWeightsTable = []TVFlowWeights{
	{Arch: "raft_large", Name: "C_T_V1", URL: "https://download.pytorch.org/models/raft_large_C_T_V1-22a6c225.pth"},
	{Arch: "raft_large", Name: "C_T_V2", URL: "https://download.pytorch.org/models/raft_large_C_T_V2-1bb1363a.pth"},
	{Arch: "raft_large", Name: "C_T_SKHT_V1", URL: "https://download.pytorch.org/models/raft_large_C_T_SKHT_V1-0b8c9e55.pth"},
	{Arch: "raft_large", Name: "C_T_SKHT_V2", URL: "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth", Default: true},
	{Arch: "raft_large", Name: "C_T_SKHT_K_V1", URL: "https://download.pytorch.org/models/raft_large_C_T_SKHT_K_V1-4a6a5039.pth"},
	{Arch: "raft_large", Name: "C_T_SKHT_K_V2", URL: "https://download.pytorch.org/models/raft_large_C_T_SKHT_K_V2-b5c70766.pth"},
	{Arch: "raft_small", Name: "C_T_V1", URL: "https://download.pytorch.org/models/raft_small_C_T_V1-ad48884c.pth"},
	{Arch: "raft_small", Name: "C_T_V2", URL: "https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth", Default: true},
}

// TVFlowArchs lists the optical flow architectures.
func TVFlowArchs() []string { return []string{"raft_large", "raft_small"} }

// TVFlowWeightsFor lists the weights torchvision publishes for arch.
func TVFlowWeightsFor(arch string) []TVFlowWeights {
	var out []TVFlowWeights
	for _, w := range tvFlowWeightsTable {
		if w.Arch == arch {
			out = append(out, w)
		}
	}
	return out
}

// TVRAFTDefaultIters is RAFT.forward's default num_flow_updates.
const TVRAFTDefaultIters = 12

type raftBlock struct {
	Convs []*tvConv // convnormrelu1..2 (ResidualBlock) or 1..3 (BottleneckBlock)
	Down  *tvConv
}

type raftEncoder struct {
	Stem   *tvConv
	Blocks []*raftBlock
	Out    *tvConv
	IN     bool // instance norm after every conv (no affine)
}

type raftGRU struct{ Z, R, Q *tvConv }

// TVRAFT is a torchvision RAFT model.
type TVRAFT struct {
	Arch    string
	Weights TVFlowWeights
	Radius  int
	Levels  int
	Hidden  int

	feat, ctx                             *raftEncoder
	corr1, corr2, flow1, flow2, motionOut *tvConv
	grus                                  []*raftGRU
	head1, head2                          *tvConv
	maskA, maskB                          *tvConv
	dev                                   device.Device
	ones                                  map[int][2]*tensor.Tensor
}

// convK loads a conv with stride s and "same" padding from its kernel.
func (l *tvLoader) convK(name, bn string, s int) *tvConv {
	if l.err != nil {
		return nil
	}
	wt, ok := l.hf[name+".weight"]
	if !ok {
		l.fail("missing %s.weight", name)
		return nil
	}
	kh, kw := wt.Dim(2), wt.Dim(3)
	return l.convP(name, bn, [2]int{s, s}, [2]int{(kh - 1) / 2, (kw - 1) / 2}, 1e-5)
}

// raftEnc loads a FeatureEncoder under p.
func (l *tvLoader) raftEnc(p string, in bool) *raftEncoder {
	bnOf := func(q string) string {
		if l.has(q + ".1.running_mean") {
			return q + ".1"
		}
		return ""
	}
	e := &raftEncoder{IN: in, Stem: l.convK(p+".convnormrelu.0", bnOf(p+".convnormrelu"), 2)}
	for i, s := range []int{1, 2, 2} {
		for j := range 2 {
			q := fmt.Sprintf("%s.layer%d.%d.", p, i+1, j)
			st := 1
			if j == 0 {
				st = s
			}
			b := &raftBlock{}
			if l.has(q + "convnormrelu3.0.weight") {
				b.Convs = []*tvConv{l.convK(q+"convnormrelu1.0", bnOf(q+"convnormrelu1"), 1),
					l.convK(q+"convnormrelu2.0", bnOf(q+"convnormrelu2"), st), l.convK(q+"convnormrelu3.0", bnOf(q+"convnormrelu3"), 1)}
			} else {
				b.Convs = []*tvConv{l.convK(q+"convnormrelu1.0", bnOf(q+"convnormrelu1"), st), l.convK(q+"convnormrelu2.0", bnOf(q+"convnormrelu2"), 1)}
			}
			if l.has(q + "downsample.0.weight") {
				b.Down = l.convK(q+"downsample.0", bnOf(q+"downsample"), st)
			}
			e.Blocks = append(e.Blocks, b)
		}
	}
	e.Out = l.convK(p+".conv", "", 1)
	return e
}

// LoadTorchvisionRAFT loads raft_large or raft_small from its state_dict.
func LoadTorchvisionRAFT(arch, path string, dev device.Device) (*TVRAFT, error) {
	if arch != "raft_large" && arch != "raft_small" {
		return nil, fmt.Errorf("torchvision: unknown optical flow architecture %q (have raft_large, raft_small)", arch)
	}
	l, err := newTVLoader(path, dev)
	if err != nil {
		return nil, err
	}
	m := &TVRAFT{Arch: arch, Levels: 4, dev: dev}
	m.feat = l.raftEnc("feature_encoder", true)
	m.ctx = l.raftEnc("context_encoder", false)
	const u = "update_block."
	m.corr1 = l.convK(u+"motion_encoder.convcorr1.0", "", 1)
	if l.has(u + "motion_encoder.convcorr2.0.weight") {
		m.corr2 = l.convK(u+"motion_encoder.convcorr2.0", "", 1)
	}
	m.flow1 = l.convK(u+"motion_encoder.convflow1.0", "", 1)
	m.flow2 = l.convK(u+"motion_encoder.convflow2.0", "", 1)
	m.motionOut = l.convK(u+"motion_encoder.conv.0", "", 1)
	for i := 1; l.has(fmt.Sprintf("%srecurrent_block.convgru%d.convz.weight", u, i)); i++ {
		g := fmt.Sprintf("%srecurrent_block.convgru%d.", u, i)
		m.grus = append(m.grus, &raftGRU{Z: l.convK(g+"convz", "", 1), R: l.convK(g+"convr", "", 1), Q: l.convK(g+"convq", "", 1)})
	}
	m.head1 = l.convK(u+"flow_head.conv1", "", 1)
	m.head2 = l.convK(u+"flow_head.conv2", "", 1)
	if l.has("mask_predictor.conv.weight") {
		m.maskA = l.convK("mask_predictor.convrelu.0", "", 1)
		m.maskB = l.convK("mask_predictor.conv", "", 1)
	}
	if l.err != nil {
		return nil, fmt.Errorf("torchvision %s: %w", arch, l.err)
	}
	if len(m.grus) == 0 {
		return nil, fmt.Errorf("torchvision %s: no recurrent_block.convgru1", arch)
	}
	m.Hidden = m.head1.W.Dim(1)
	side := math.Sqrt(float64(m.corr1.W.Dim(1)) / float64(m.Levels))
	m.Radius = int(math.Round(side-1)) / 2
	if (2*m.Radius+1)*(2*m.Radius+1)*m.Levels != m.corr1.W.Dim(1) {
		return nil, fmt.Errorf("torchvision %s: %d correlation channels are not %d levels of a square window", arch, m.corr1.W.Dim(1), m.Levels)
	}
	base := strings.ToLower(filepath.Base(path))
	for _, w := range TVFlowWeightsFor(arch) {
		if w.Default && m.Weights.Name == "" {
			m.Weights = w
		}
		if strings.HasPrefix(base, strings.ToLower(strings.TrimSuffix(w.File(), ".pth"))) {
			m.Weights = w
			break
		}
	}
	return m, nil
}

// instNorm is InstanceNorm2d (eps 1e-5, no affine).
func (m *TVRAFT) instNorm(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C := x.Dim(1)
	gb, ok := m.ones[C]
	if !ok {
		on, ze := make([]float32, C), make([]float32, C)
		for i := range on {
			on[i] = 1
		}
		g, err := tensor.New(on, []int{C}, m.dev)
		if err == nil {
			var b *tensor.Tensor
			if b, err = tensor.New(ze, []int{C}, m.dev); err == nil {
				gb = [2]*tensor.Tensor{g, b}
			}
		}
		if err != nil {
			o.err = err
			return nil
		}
		if m.ones == nil {
			m.ones = map[int][2]*tensor.Tensor{}
		}
		m.ones[C] = gb
	}
	return o.do(func() (*tensor.Tensor, error) { return ops.InstanceNorm2d(x, gb[0], gb[1], 1e-5) })
}

func (m *TVRAFT) encode(o *iop, e *raftEncoder, x *tensor.Tensor) *tensor.Tensor {
	cnr := func(c *tvConv, x *tensor.Tensor, relu bool) *tensor.Tensor {
		y := c.forward(o, x)
		if e.IN {
			y = m.instNorm(o, y)
		}
		if relu {
			y = o.un(ops.Relu, y)
		}
		return y
	}
	x = cnr(e.Stem, x, true)
	for _, b := range e.Blocks {
		y := x
		for _, c := range b.Convs {
			y = cnr(c, y, true)
		}
		r := x
		if b.Down != nil {
			r = cnr(b.Down, x, false)
		}
		x = o.un(ops.Relu, o.add(r, y))
	}
	return e.Out.forward(o, x)
}

// TVFlowPreprocess is torchvision's OpticalFlow preset on row-major RGB
// bytes: (1, 3, h, w) in [−1, 1].
func TVFlowPreprocess(rgb []uint8, w, h int, dev device.Device) (*tensor.Tensor, error) {
	px := make([]float32, 3*w*h)
	for c := range 3 {
		for i := range w * h {
			px[c*w*h+i] = (float32(rgb[3*i+c])/255 - 0.5) / 0.5
		}
	}
	return tensor.New(px, []int{1, 3, h, w}, dev)
}

// RAFTResult is the flow after every update: each (B, 2, H, W) in input
// pixels (x then y), as RAFT.forward returns them.
type RAFTResult struct {
	B, H, W int
	Flows   [][]float32
}

// Forward runs RAFT on normalised frames (B, 3, H, W) (H and W multiples
// of 8, at least 128) for iters updates.
func (m *TVRAFT) Forward(img1, img2 *tensor.Tensor, iters int) (*RAFTResult, error) {
	B, H, W := img1.Dim(0), img1.Dim(2), img1.Dim(3)
	if H%8 != 0 || W%8 != 0 {
		return nil, fmt.Errorf("raft: frames %dx%d are not multiples of 8", W, H)
	}
	if mn := 8 * 2 * (1 << (m.Levels - 1)); H < mn || W < mn {
		return nil, fmt.Errorf("raft: frames %dx%d are smaller than %d", W, H, mn)
	}
	o := &iop{}
	f1 := m.encode(o, m.feat, img1)
	f2 := m.encode(o, m.feat, img2)
	cx := m.encode(o, m.ctx, img1)
	if o.err != nil {
		return nil, o.err
	}
	h, w, C := f1.Dim(2), f1.Dim(3), f1.Dim(1)
	if h != H/8 || w != W/8 {
		return nil, fmt.Errorf("raft: features %dx%d for %dx%d frames", w, h, W, H)
	}
	// corr = f1ᵀ f2 / √C: (B, h·w, h·w)
	a := o.f2cont(o.perm(o.reshape(f1, B, C, h*w), 0, 2, 1))
	corr := o.do(func() (*tensor.Tensor, error) { return ops.MatMul(a, o.reshape(f2, B, C, h*w)) })
	corr = o.affine(corr, float64(1/float32(math.Sqrt(float64(C)))), 0)
	pyr := m.pyramid(o, corr, B*h*w, h, w)
	hid := o.un(ops.Tanh, o.narrowC(cx, 1, 0, m.Hidden))
	ctx := o.un(ops.Relu, o.narrowC(cx, 1, m.Hidden, cx.Dim(1)-m.Hidden))
	if o.err != nil {
		return nil, o.err
	}
	n := h * w
	coords1 := make([]float32, B*2*n) // (B, 2, h, w): x, y
	for b := range B {
		for y := range h {
			for x := range w {
				coords1[(b*2)*n+y*w+x] = float32(x)
				coords1[(b*2+1)*n+y*w+x] = float32(y)
			}
		}
	}
	flowLow := func() []float32 {
		f := make([]float32, len(coords1))
		for b := range B {
			for y := range h {
				for x := range w {
					f[(b*2)*n+y*w+x] = coords1[(b*2)*n+y*w+x] - float32(x)
					f[(b*2+1)*n+y*w+x] = coords1[(b*2+1)*n+y*w+x] - float32(y)
				}
			}
		}
		return f
	}
	res := &RAFTResult{B: B, H: H, W: W}
	for range iters {
		cf, err := tensor.New(m.lookup(pyr, coords1, B, h, w), []int{B, m.Levels * (2*m.Radius + 1) * (2*m.Radius + 1), h, w}, m.dev)
		if err != nil {
			return nil, err
		}
		ft, err := tensor.New(flowLow(), []int{B, 2, h, w}, m.dev)
		if err != nil {
			return nil, err
		}
		// motion encoder
		c := o.un(ops.Relu, m.corr1.forward(o, cf))
		if m.corr2 != nil {
			c = o.un(ops.Relu, m.corr2.forward(o, c))
		}
		f := o.un(ops.Relu, m.flow2.forward(o, o.un(ops.Relu, m.flow1.forward(o, ft))))
		mo := o.cat(1, o.un(ops.Relu, m.motionOut.forward(o, o.cat(1, c, f))), ft)
		x := o.cat(1, ctx, mo)
		for _, g := range m.grus {
			hx := o.cat(1, hid, x)
			z := o.un(ops.Sigmoid, g.Z.forward(o, hx))
			r := o.un(ops.Sigmoid, g.R.forward(o, hx))
			q := o.un(ops.Tanh, g.Q.forward(o, o.cat(1, o.mul(r, hid), x)))
			hid = o.add(o.mul(o.affine(z, -1, 1), hid), o.mul(z, q))
		}
		delta := m.head2.forward(o, o.un(ops.Relu, m.head1.forward(o, hid)))
		var mask *tensor.Tensor
		if m.maskA != nil {
			mask = o.affine(m.maskB.forward(o, o.un(ops.Relu, m.maskA.forward(o, hid))), 0.25, 0)
		}
		dh := o.toHost(delta)
		if o.err != nil {
			return nil, o.err
		}
		for i := range coords1 {
			coords1[i] += dh[i]
		}
		fl := flowLow()
		if mask != nil {
			mh := o.toHost(mask)
			if o.err != nil {
				return nil, o.err
			}
			res.Flows = append(res.Flows, raftConvexUp(fl, mh, B, h, w))
		} else {
			up, err := raftBilinearUp(fl, B, h, w, m.dev)
			if err != nil {
				return nil, err
			}
			res.Flows = append(res.Flows, up)
		}
	}
	return res, nil
}

// raftLevel is one correlation pyramid level: N maps of h x w.
type raftLevel struct {
	h, w int
	v    []float32
}

// pyramid is build_pyramid on the host: the volume and 3 AvgPool2d(2, 2).
func (m *TVRAFT) pyramid(o *iop, corr *tensor.Tensor, N, h, w int) []raftLevel {
	v := o.toHost(corr)
	if o.err != nil {
		return nil
	}
	lv := []raftLevel{{h, w, v}}
	for range m.Levels - 1 {
		p := lv[len(lv)-1]
		nh, nw := p.h/2, p.w/2
		nv := make([]float32, N*nh*nw)
		for i := range N {
			src, dst := p.v[i*p.h*p.w:], nv[i*nh*nw:]
			for y := range nh {
				for x := range nw {
					a := src[(2*y)*p.w+2*x] + src[(2*y)*p.w+2*x+1]
					b := src[(2*y+1)*p.w+2*x] + src[(2*y+1)*p.w+2*x+1]
					dst[y*nw+x] = (a + b) / 4
				}
			}
		}
		lv = append(lv, raftLevel{nh, nw, nv})
	}
	return lv
}

// lookup is index_pyramid: (B, levels·(2r+1)², h, w), channel
// level·side² + i·side + j sampling x + (i − r), y + (j − r) at the
// level's scale (grid_sample, bilinear, align_corners, zeros outside).
func (m *TVRAFT) lookup(pyr []raftLevel, coords []float32, B, h, w int) []float32 {
	r := m.Radius
	side := 2*r + 1
	K := m.Levels * side * side
	n := h * w
	out := make([]float32, B*K*n)
	for b := range B {
		for p := range n {
			cx, cy := coords[(b*2)*n+p], coords[(b*2+1)*n+p]
			mp := b*n + p
			for li, lv := range pyr {
				mapv := lv.v[mp*lv.h*lv.w : (mp+1)*lv.h*lv.w]
				sx, sy := float32((lv.w-1))/2, float32((lv.h-1))/2
				for i := range side {
					for j := range side {
						x := cx + float32(i-r)
						y := cy + float32(j-r)
						// absolute -> normalised (raft's grid_sample) -> grid_sample's unnormalise
						ix := (2*x/float32(lv.w-1) - 1 + 1) * sx
						iy := float32(0)
						if lv.h > 1 {
							iy = (2*y/float32(lv.h-1) - 1 + 1) * sy
						} else {
							iy = (y + 1) * sy
						}
						out[(b*K+li*side*side+i*side+j)*n+p] = bilinearZero(mapv, lv.w, lv.h, ix, iy)
					}
				}
				cx, cy = cx/2, cy/2
			}
		}
	}
	return out
}

// bilinearZero samples v (h x w) at (x, y) with zero padding.
func bilinearZero(v []float32, w, h int, x, y float32) float32 {
	x0f, y0f := float32(math.Floor(float64(x))), float32(math.Floor(float64(y)))
	x0, y0 := int(x0f), int(y0f)
	fx, fy := x-x0f, y-y0f
	at := func(xx, yy int) float32 {
		if xx < 0 || yy < 0 || xx >= w || yy >= h {
			return 0
		}
		return v[yy*w+xx]
	}
	return at(x0, y0)*(1-fx)*(1-fy) + at(x0+1, y0)*fx*(1-fy) + at(x0, y0+1)*(1-fx)*fy + at(x0+1, y0+1)*fx*fy
}

// raftConvexUp is upsample_flow with up_mask (B, 9·64, h, w): each output
// pixel a softmax-weighted sum of 8·flow's 3 x 3 neighbourhood.
func raftConvexUp(flow, mask []float32, B, h, w int) []float32 {
	const f = 8
	H, W, n := h*f, w*f, h*w
	out := make([]float32, B*2*H*W)
	var wts [9]float32
	for b := range B {
		for y := range h {
			for x := range w {
				for a := range f {
					for c := range f {
						mx := float32(math.Inf(-1))
						for k := range 9 {
							wts[k] = mask[((b*9+k)*f*f+a*f+c)*n+y*w+x]
							mx = max(mx, wts[k])
						}
						var s float32
						for k := range 9 {
							wts[k] = float32(math.Exp(float64(wts[k] - mx)))
							s += wts[k]
						}
						for ch := range 2 {
							var acc float32
							for k := range 9 {
								yy, xx := y+k/3-1, x+k%3-1
								if yy < 0 || xx < 0 || yy >= h || xx >= w {
									continue
								}
								acc += wts[k] / s * (f * flow[(b*2+ch)*n+yy*w+xx])
							}
							out[((b*2+ch)*H+y*f+a)*W+x*f+c] = acc
						}
					}
				}
			}
		}
	}
	return out
}

// raftBilinearUp is upsample_flow without a mask: 8 · bilinear
// (align_corners) to 8h x 8w.
func raftBilinearUp(flow []float32, B, h, w int, dev device.Device) ([]float32, error) {
	t, err := tensor.New(flow, []int{B, 2, h, w}, device.CPU())
	if err != nil {
		return nil, err
	}
	u, err := ops.UpsampleBilinear2d(t, 8*h, 8*w, true)
	if err != nil {
		return nil, err
	}
	if u, err = u.Contiguous(); err != nil {
		return nil, err
	}
	v := append([]float32(nil), tensor.MustSlice[float32](u)...)
	for i := range v {
		v[i] *= 8
	}
	return v, nil
}

// FlowImages computes the flow from frame a to frame b (the same size)
// with the OpticalFlow preset; sizes that are not multiples of 8 are
// replicate-padded evenly (as the RAFT demo's InputPadder) and the flow
// cropped back. Returns (2, H, W): x then y displacement in pixels.
func (m *TVRAFT) FlowImages(a, b image.Image, iters int) ([]float32, int, int, error) {
	ra, w, h := rgbBytes(a)
	rb, wb, hb := rgbBytes(b)
	if wb != w || hb != h {
		return nil, 0, 0, fmt.Errorf("raft: frames are %dx%d and %dx%d", w, h, wb, hb)
	}
	ph, pw := (8-h%8)%8, (8-w%8)%8
	top, left := ph/2, pw/2
	if ph+pw > 0 {
		ra = replicatePadRGB(ra, w, h, left, pw-left, top, ph-top)
		rb = replicatePadRGB(rb, w, h, left, pw-left, top, ph-top)
	}
	W, H := w+pw, h+ph
	x1, err := TVFlowPreprocess(ra, W, H, m.dev)
	if err != nil {
		return nil, 0, 0, err
	}
	x2, err := TVFlowPreprocess(rb, W, H, m.dev)
	if err != nil {
		return nil, 0, 0, err
	}
	res, err := m.Forward(x1, x2, iters)
	if err != nil {
		return nil, 0, 0, err
	}
	fl := res.Flows[len(res.Flows)-1]
	if ph+pw == 0 {
		return fl, w, h, nil
	}
	out := make([]float32, 2*w*h)
	for c := range 2 {
		for y := range h {
			copy(out[(c*h+y)*w:(c*h+y+1)*w], fl[(c*H+y+top)*W+left:(c*H+y+top)*W+left+w])
		}
	}
	return out, w, h, nil
}

func replicatePadRGB(src []uint8, w, h, l, r, t, b int) []uint8 {
	W, H := w+l+r, h+t+b
	out := make([]uint8, W*H*3)
	for y := range H {
		sy := min(max(y-t, 0), h-1)
		for x := range W {
			sx := min(max(x-l, 0), w-1)
			copy(out[(y*W+x)*3:(y*W+x)*3+3], src[(sy*w+sx)*3:(sy*w+sx)*3+3])
		}
	}
	return out
}

// FlowToImage is torchvision.utils.flow_to_image on one flow (2, H, W):
// the flow normalised by its largest norm, hue from the Middlebury colour
// wheel by direction, saturation by magnitude.
func FlowToImage(flow []float32, w, h int) *image.RGBA {
	n := w * h
	var mx float32
	for i := range n {
		mx = max(mx, float32(math.Sqrt(float64(flow[i]*flow[i]+flow[n+i]*flow[n+i]))))
	}
	den := mx + float32(math.Nextafter32(1, 2)-1)
	wheel := flowColorWheel()
	nc := len(wheel)
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := range n {
		u, v := flow[i]/den, flow[n+i]/den
		norm := float32(math.Sqrt(float64(u*u + v*v)))
		a := float32(math.Atan2(float64(-v), float64(-u)) / math.Pi)
		fk := (a + 1) / 2 * float32(nc-1)
		k0 := int(math.Floor(float64(fk)))
		k1 := k0 + 1
		if k1 == nc {
			k1 = 0
		}
		f := fk - float32(k0)
		for c := range 3 {
			c0, c1 := wheel[k0][c]/255, wheel[k1][c]/255
			col := (1-f)*c0 + f*c1
			col = 1 - norm*(1-col)
			img.Pix[i*4+c] = uint8(math.Floor(float64(255 * col)))
		}
		img.Pix[i*4+3] = 255
	}
	return img
}

// flowColorWheel is _make_colorwheel (55 RGB entries).
func flowColorWheel() [][3]float32 {
	const RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
	fl := func(i, n int) float32 { return float32(math.Floor(float64(float32(255*i) / float32(n)))) }
	var w [][3]float32
	for i := range RY {
		w = append(w, [3]float32{255, fl(i, RY), 0})
	}
	for i := range YG {
		w = append(w, [3]float32{255 - fl(i, YG), 255, 0})
	}
	for i := range GC {
		w = append(w, [3]float32{0, 255, fl(i, GC)})
	}
	for i := range CB {
		w = append(w, [3]float32{0, 255 - fl(i, CB), 255})
	}
	for i := range BM {
		w = append(w, [3]float32{fl(i, BM), 0, 255})
	}
	for i := range MR {
		w = append(w, [3]float32{255, 0, 255 - fl(i, MR)})
	}
	return w
}
