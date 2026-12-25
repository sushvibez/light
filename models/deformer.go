package models

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// DeFormer (Meta, facebook/DeFormer, CC BY-NC 4.0): music source separation
// of a stereo mix into 12 instrument stems in one pass. A rectangular-window
// STFT (nfft 4096, hop 1024, normalized) feeds a band-split encoder (per
// level: low / mid / high frequency bands, each down-sampled by its own
// strided conv and refined by gated 1-D convs over time, then a 3x3 merge
// conv); De-Mix expands the latent into K slot streams and runs axial joint
// attention (time, then frequency, over the K streams concatenated, with
// QK-RMSNorm and two-axis "FIS" RoPE); one shared decoder (joint attention
// over decoder stream and encoder skip along time, band-split transposed
// convs, a per-slot last up-sampler) and the iSTFT give each stem. The
// network runs on fixed 4 s windows; Separate covers a song by overlap-add
// with a floored Hann window, as the release's Separator.

// DeFormerSources are the stems in output order.
var DeFormerSources = []string{"drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar",
	"wind", "pitched_perc", "keys", "sitar", "sfx", "strings"}

// DeFormerConfig is the release's DeFormerConfig (the checkpoint's "config").
type DeFormerConfig struct {
	Sources        []string
	SampleRate     int
	AudioChannels  int
	SegmentSamples int
	Dims           []int
	NFFT, HopSize  int
	BandRatios     []float64
	BandStrides    []int
	BandKernels    []int
	BandDepths     []int
	BandCompress   []float64
	ConvKernel     int
	SlotWidth      int
	NDemixLayers   int
	MLPRatio       float64
}

// DefaultDeFormerConfig is the paper configuration (the dataclass defaults).
func DefaultDeFormerConfig() DeFormerConfig {
	return DeFormerConfig{
		Sources: append([]string(nil), DeFormerSources...), SampleRate: 44100, AudioChannels: 2,
		SegmentSamples: 176400, Dims: []int{4, 240, 480, 960}, NFFT: 4096, HopSize: 1024,
		BandRatios: []float64{0.175, 0.392, 0.433}, BandStrides: []int{1, 4, 16}, BandKernels: []int{3, 4, 16},
		BandDepths: []int{3, 2, 1}, BandCompress: []float64{4, 4, 4}, ConvKernel: 3, SlotWidth: 896,
		NDemixLayers: 6, MLPRatio: 4,
	}
}

// parseDeFormerConfig fills the defaults with the fields of a checkpoint's
// config dict (as pth.Value returns it).
func parseDeFormerConfig(raw map[string]any) (DeFormerConfig, error) {
	c := DefaultDeFormerConfig()
	num := func(v any) (float64, error) {
		switch x := v.(type) {
		case int64:
			return float64(x), nil
		case float64:
			return x, nil
		case bool:
			if x {
				return 1, nil
			}
			return 0, nil
		}
		return 0, fmt.Errorf("not a number: %T", v)
	}
	list := func(v any) ([]float64, error) {
		xs, ok := v.([]any)
		if !ok {
			return nil, fmt.Errorf("not a list: %T", v)
		}
		out := make([]float64, len(xs))
		for i, x := range xs {
			f, err := num(x)
			if err != nil {
				return nil, err
			}
			out[i] = f
		}
		return out, nil
	}
	ints := func(f []float64) []int {
		out := make([]int, len(f))
		for i, v := range f {
			out[i] = int(v)
		}
		return out
	}
	for k, v := range raw {
		var err error
		var f float64
		var fs []float64
		switch k {
		case "sources":
			xs, ok := v.([]any)
			if !ok {
				return c, fmt.Errorf("deformer config: sources is %T", v)
			}
			c.Sources = c.Sources[:0]
			for _, x := range xs {
				s, ok := x.(string)
				if !ok {
					return c, fmt.Errorf("deformer config: source %v", x)
				}
				c.Sources = append(c.Sources, s)
			}
		case "sample_rate", "audio_channels", "segment_samples", "nfft", "hop_size", "conv_kernel",
			"slot_width", "n_demix_layers", "mlp_ratio":
			if f, err = num(v); err == nil {
				switch k {
				case "sample_rate":
					c.SampleRate = int(f)
				case "audio_channels":
					c.AudioChannels = int(f)
				case "segment_samples":
					c.SegmentSamples = int(f)
				case "nfft":
					c.NFFT = int(f)
				case "hop_size":
					c.HopSize = int(f)
				case "conv_kernel":
					c.ConvKernel = int(f)
				case "slot_width":
					c.SlotWidth = int(f)
				case "n_demix_layers":
					c.NDemixLayers = int(f)
				case "mlp_ratio":
					c.MLPRatio = f
				}
			}
		case "dims", "band_ratios", "band_strides", "band_kernels", "band_depths", "band_compress":
			if fs, err = list(v); err == nil {
				switch k {
				case "dims":
					c.Dims = ints(fs)
				case "band_ratios":
					c.BandRatios = fs
				case "band_strides":
					c.BandStrides = ints(fs)
				case "band_kernels":
					c.BandKernels = ints(fs)
				case "band_depths":
					c.BandDepths = ints(fs)
				case "band_compress":
					c.BandCompress = fs
				}
			}
		}
		if err != nil {
			return c, fmt.Errorf("deformer config: %s: %w", k, err)
		}
	}
	if len(c.Dims) < 2 || c.Dims[0] != 2*c.AudioChannels || len(c.BandRatios) != 3 || len(c.BandStrides) != 3 ||
		len(c.BandKernels) != 3 || len(c.BandDepths) != 3 || len(c.BandCompress) != 3 {
		return c, fmt.Errorf("deformer config: unexpected sizes (dims %v, %d channels, bands %v / %v / %v)",
			c.Dims, c.AudioChannels, c.BandRatios, c.BandStrides, c.BandKernels)
	}
	return c, nil
}

// STFTPadding is the right padding that makes the STFT frame count odd.
func (c DeFormerConfig) STFTPadding() int {
	pad := c.HopSize - c.SegmentSamples%c.HopSize
	if (c.SegmentSamples+pad)/c.HopSize%2 == 0 {
		pad += c.HopSize
	}
	return pad
}

// dfBandSizes is band_sizes: bins per band, edges rounded up.
func dfBandSizes(n int, ratios []float64) []int {
	low := int(math.Ceil(float64(n) * ratios[0]))
	mid := int(math.Ceil(float64(n) * (ratios[0] + ratios[1])))
	return []int{low, mid - low, n - mid}
}

// dfBandPadding is band_padding: (before, after) bins before a band's conv.
func dfBandPadding(n, stride, kernel int) (int, int) {
	total := kernel - 1
	if stride != 1 {
		total = ((-n)%stride + stride) % stride
	}
	return total / 2, total - total/2
}

// LatentShape is (Fr, T) at the bottleneck.
func (c DeFormerConfig) LatentShape() (int, int) {
	nTime := (c.SegmentSamples+c.STFTPadding())/c.HopSize + 1
	nFreq := c.NFFT/2 + 1
	for range len(c.Dims) - 1 {
		sum := 0
		for b, n := range dfBandSizes(nFreq, c.BandRatios) {
			before, after := dfBandPadding(n, c.BandStrides[b], c.BandKernels[b])
			sum += (n+before+after-c.BandKernels[b])/c.BandStrides[b] + 1
		}
		nFreq = sum
	}
	return nFreq, nTime
}

// dfPickHeads is pick_num_heads: the head count whose head dim is a
// multiple of 4 and closest to 64 (more heads on a tie).
func dfPickHeads(dim int) int {
	best := 0
	for h := 1; h <= dim; h++ {
		if dim%h != 0 || (dim/h)%4 != 0 {
			continue
		}
		if best == 0 {
			best = h
			continue
		}
		d, bd := abs(dim/h-64), abs(dim/best-64)
		if d < bd || (d == bd && h > best) {
			best = h
		}
	}
	return best
}

// ---------------------------------------------------------------------------
// Layers

type dfGatedLayer struct {
	normInG, normInB *tensor.Tensor
	expandW, expandB *tensor.Tensor // (2h, C, k), (2h)
	depthwise        *kDWConv
	normHG, normHB   *tensor.Tensor
	projectW, projB  *tensor.Tensor // (C, h, 1), (C)
	k                int
}

// groupNorm1 is GroupNorm(1, C) over x (N, C, T).
func groupNorm1(x, g, b *tensor.Tensor) (*tensor.Tensor, error) {
	N, C, T := x.Dim(0), x.Dim(1), x.Dim(2)
	x4, err := dfReshape(x, N, C, 1, T)
	if err != nil {
		return nil, err
	}
	y, err := ops.GroupNorm(x4, g, b, 1, 1e-5)
	if err != nil {
		return nil, err
	}
	return dfReshape(y, N, C, T)
}

// forward is the residual update of x (N, C, T).
func (l *dfGatedLayer) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := groupNorm1(x, l.normInG, l.normInB)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Conv1d(h, l.expandW, l.expandB, 1, l.k/2); err != nil {
		return nil, err
	}
	half := h.Dim(1) / 2
	a, err := h.Narrow(1, 0, half)
	if err != nil {
		return nil, err
	}
	g, err := h.Narrow(1, half, half)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Sigmoid(g); err != nil {
		return nil, err
	}
	if h, err = ops.Mul(a, g); err != nil {
		return nil, err
	}
	if h, err = l.depthwise.forward(h); err != nil {
		return nil, err
	}
	if h, err = groupNorm1(h, l.normHG, l.normHB); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return ops.Conv1d(h, l.projectW, l.projB, 1, 0)
}

type dfDown struct {
	convW, convB []*tensor.Tensor // per band (Cout, Cin, k, 1)
	mixers       [][]*dfGatedLayer
	mergeW       *tensor.Tensor
	mergeB       *tensor.Tensor
}

// forward is BandSplitDown: x (B, Cin, F, T) → out, skip (B, Cout, F', T),
// the band sizes after and before.
func (d *dfDown) forward(c *DeFormerConfig, x *tensor.Tensor) (out, skip *tensor.Tensor, sizes, sizesIn []int, err error) {
	sizesIn = dfBandSizes(x.Dim(2), c.BandRatios)
	bands, err := ops.Split(x, sizesIn, 2)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	outs := make([]*tensor.Tensor, 3)
	for b, band := range bands {
		before, after := dfBandPadding(band.Dim(2), c.BandStrides[b], c.BandKernels[b])
		if band, err = ops.Pad(band, 2, before, after); err != nil {
			return nil, nil, nil, nil, err
		}
		y, err := ops.Conv2d(band, d.convW[b], d.convB[b], [2]int{c.BandStrides[b], 1}, [2]int{0, 0})
		if err != nil {
			return nil, nil, nil, nil, err
		}
		// The gated-conv stack runs over time on every frequency row.
		B, C, f, T := y.Dim(0), y.Dim(1), y.Dim(2), y.Dim(3)
		rows, err := permuteC(y, 0, 2, 1, 3)
		if err != nil {
			return nil, nil, nil, nil, err
		}
		if rows, err = dfReshape(rows, B*f, C, T); err != nil {
			return nil, nil, nil, nil, err
		}
		for _, l := range d.mixers[b] {
			u, err := l.forward(rows)
			if err != nil {
				return nil, nil, nil, nil, err
			}
			if rows, err = ops.Add(rows, u); err != nil {
				return nil, nil, nil, nil, err
			}
		}
		if rows, err = dfReshape(rows, B, f, C, T); err != nil {
			return nil, nil, nil, nil, err
		}
		if rows, err = permuteC(rows, 0, 2, 1, 3); err != nil {
			return nil, nil, nil, nil, err
		}
		if outs[b], err = ops.GeluErf(rows); err != nil {
			return nil, nil, nil, nil, err
		}
		sizes = append(sizes, f)
	}
	if skip, err = ops.Concat(outs, 2); err != nil {
		return nil, nil, nil, nil, err
	}
	out, err = ops.Conv2d(skip, d.mergeW, d.mergeB, [2]int{1, 1}, [2]int{1, 1})
	return out, skip, sizes, sizesIn, err
}

// dfConvT is a ConvTranspose2d with kernel (k, 1) and stride (s, 1) over the
// frequency axis, as one matmul (Cin → k·Cout per bin) and an overlap-add
// of the k taps (s == k: no overlap, s == 1: shifted sums).
type dfConvT struct {
	wt   *tensor.Tensor // (Cin, k·Cout), column j·Cout+o = weight[:, o, j, 0]
	b    *tensor.Tensor // (1, Cout, 1, 1)
	w    *tensor.Tensor // (Cin, Cout, k, 1) for other strides
	bias *tensor.Tensor // (Cout)
	k, s int
	cout int
}

func (c *dfConvT) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if c.s != c.k && c.s != 1 {
		return ops.ConvTranspose2d(x, c.w, c.bias, ops.ConvTranspose2dOpts{Stride: [2]int{c.s, 1}})
	}
	N, Cin, f, T := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	rows, err := permuteC(x, 0, 2, 3, 1) // (N, f, T, Cin)
	if err != nil {
		return nil, err
	}
	if rows, err = dfReshape(rows, N*f*T, Cin); err != nil {
		return nil, err
	}
	y, err := ops.MatMul(rows, c.wt) // (N·f·T, k·Cout)
	if err != nil {
		return nil, err
	}
	if y, err = dfReshape(y, N, f, T, c.k, c.cout); err != nil {
		return nil, err
	}
	var out *tensor.Tensor
	if c.s == c.k {
		// Output bin i·k + j is tap j of input bin i.
		if out, err = permuteC(y, 0, 4, 1, 3, 2); err != nil { // (N, Cout, f, k, T)
			return nil, err
		}
		if out, err = dfReshape(out, N, c.cout, f*c.k, T); err != nil {
			return nil, err
		}
	} else {
		taps, err := permuteC(y, 3, 0, 4, 1, 2) // (k, N, Cout, f, T)
		if err != nil {
			return nil, err
		}
		for j := range c.k {
			t, err := taps.Narrow(0, j, 1)
			if err != nil {
				return nil, err
			}
			if t, err = contig(t); err != nil {
				return nil, err
			}
			if t, err = dfReshape(t, N, c.cout, f, T); err != nil {
				return nil, err
			}
			if t, err = ops.Pad(t, 2, j, c.k-1-j); err != nil {
				return nil, err
			}
			if out == nil {
				out = t
			} else if out, err = ops.Add(out, t); err != nil {
				return nil, err
			}
		}
	}
	return ops.Add(out, c.b)
}

type dfUp struct {
	convs []*dfConvT
}

// forward is BandSplitUp: x (B, Cin, sum(sizes), T) → (B, Cout, sum(sizesOut), T).
func (u *dfUp) forward(x *tensor.Tensor, sizes, sizesOut []int) (*tensor.Tensor, error) {
	bands, err := ops.Split(x, sizes, 2)
	if err != nil {
		return nil, err
	}
	outs := make([]*tensor.Tensor, len(bands))
	for b, band := range bands {
		up, err := u.convs[b].forward(band)
		if err != nil {
			return nil, err
		}
		target := sizesOut[b]
		start := abs(target-up.Dim(2)) / 2
		if outs[b], err = up.Narrow(2, start, target); err != nil {
			return nil, err
		}
	}
	return ops.Concat(outs, 2)
}

// dfAttn is ResidualAttention: x + JointAttention(LayerNorm(x)) over
// n_streams concatenated streams, with its RoPE tables.
type dfAttn struct {
	lnG, lnB  *tensor.Tensor
	qkv, out  *kLinear
	qN, kN    *tensor.Tensor
	heads, hd int
	cos, sinS *tensor.Tensor // (L, hd); sinS carries the rotation's signs
	nStreams  int
	nTokens   int
}

// dfRoPETables builds FIS-RoPE's cos and signed sin for n_streams streams of
// n_tokens tokens: axis 0 is the flat position, axis 1 the in-stream one,
// each over half the head dim, adjacent channel pairs rotated (torch's
// float32 arithmetic).
func dfRoPETables(nStreams, nTokens, hd int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	axis := hd / 2
	inv := make([]float32, axis/2)
	for i := range inv {
		e := float32(2*i) / float32(axis)
		inv[i] = float32(1 / float64(float32(math.Pow(10000, float64(e)))))
	}
	L := nStreams * nTokens
	cos := make([]float32, L*hd)
	sin := make([]float32, L*hd)
	for s := range nStreams {
		for t := range nTokens {
			l := s*nTokens + t
			ids := [2]float32{float32(l), float32(t)}
			for c := range hd {
				a := ids[c/axis] * inv[(c%axis)/2]
				cos[l*hd+c] = float32(math.Cos(float64(a)))
				sv := float32(math.Sin(float64(a)))
				if c%2 == 0 {
					sv = -sv
				}
				sin[l*hd+c] = sv
			}
		}
	}
	ct, err := tensor.New(cos, []int{L, hd}, dev)
	if err != nil {
		return nil, nil, err
	}
	st, err := tensor.New(sin, []int{L, hd}, dev)
	return ct, st, err
}

// rotate is x·cos + pairswap(x)·sinS for x (B, H, L, hd).
func (a *dfAttn) rotate(x *tensor.Tensor) (*tensor.Tensor, error) {
	B, H, L, hd := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	p, err := dfReshape(x, B, H, L, hd/2, 2)
	if err != nil {
		return nil, err
	}
	if p, err = ops.Flip(p, 4); err != nil {
		return nil, err
	}
	if p, err = dfReshape(p, B, H, L, hd); err != nil {
		return nil, err
	}
	if p, err = ops.Mul(p, a.sinS); err != nil {
		return nil, err
	}
	y, err := ops.Mul(x, a.cos)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, p)
}

// forward maps x (B, L, C) to x + attention.
func (a *dfAttn) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	B, L, C := x.Dim(0), x.Dim(1), x.Dim(2)
	h, err := contig(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.LayerNorm(h, a.lnG, a.lnB, 1e-5); err != nil {
		return nil, err
	}
	if h, err = a.qkv.forward(h); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, B, L, 3, a.heads, a.hd); err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 2, 0, 3, 1, 4); err != nil {
		return nil, err
	}
	qkv, err := ops.Chunk(h, 3, 0)
	if err != nil {
		return nil, err
	}
	for i := range qkv {
		if qkv[i], err = contig(qkv[i]); err != nil {
			return nil, err
		}
		if qkv[i], err = dfReshape(qkv[i], B, a.heads, L, a.hd); err != nil {
			return nil, err
		}
	}
	q, k, v := qkv[0], qkv[1], qkv[2]
	if q, err = ops.RMSNorm(q, a.qN, 1e-6); err != nil {
		return nil, err
	}
	if k, err = ops.RMSNorm(k, a.kN, 1e-6); err != nil {
		return nil, err
	}
	if q, err = a.rotate(q); err != nil {
		return nil, err
	}
	if k, err = a.rotate(k); err != nil {
		return nil, err
	}
	o, err := dfAttention(q, k, v)
	if err != nil {
		return nil, err
	}
	if o, err = permuteC(o, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if o, err = dfReshape(o, B, L, C); err != nil {
		return nil, err
	}
	if o, err = a.out.forward(o); err != nil {
		return nil, err
	}
	return ops.Add(x, o)
}

// dfScoreBudget bounds the attention scores computed at once (floats).
const dfScoreBudget = 1 << 26

// dfAttention is unmasked softmax(q·kᵀ/√D)·v for (B, H, L, D): batched
// GEMMs on CUDA, elsewhere SDPA over groups of rows whose scores fit
// dfScoreBudget.
func dfAttention(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	if ops.AttentionGEMMOK(q, k, v) {
		return ops.AttentionGEMM(q, k, v)
	}
	B, H, L := q.Dim(0), q.Dim(1), q.Dim(2)
	rows := max(1, dfScoreBudget/(H*L*L))
	if rows >= B {
		return nn.SDPA(q, k, v, nil)
	}
	var outs []*tensor.Tensor
	for b0 := 0; b0 < B; b0 += rows {
		n := min(rows, B-b0)
		var parts [3]*tensor.Tensor
		for i, t := range []*tensor.Tensor{q, k, v} {
			p, err := t.Narrow(0, b0, n)
			if err != nil {
				return nil, err
			}
			if parts[i], err = p.Contiguous(); err != nil {
				return nil, err
			}
		}
		o, err := nn.SDPA(parts[0], parts[1], parts[2], nil)
		if err != nil {
			return nil, err
		}
		outs = append(outs, o)
	}
	return ops.Concat(outs, 0)
}

// dfMLP is ResidualMLP: x + Linear(GELU(Linear(LayerNorm(x)))).
type dfMLP struct {
	lnG, lnB *tensor.Tensor
	fc1, fc2 *kLinear
}

func (m *dfMLP) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := contig(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.LayerNorm(h, m.lnG, m.lnB, 1e-5); err != nil {
		return nil, err
	}
	if h, err = m.fc1.forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.GeluErf(h); err != nil {
		return nil, err
	}
	if h, err = m.fc2.forward(h); err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

type dfAxialBlock struct {
	timeAttn, freqAttn *dfAttn
	mlp                *dfMLP
}

// forward runs one De-Mix layer on x (B, K, Fr, T, W).
func (b *dfAxialBlock) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	B, K, Fr, T, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	h, err := permuteC(x, 0, 2, 1, 3, 4)
	if err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, B*Fr, K*T, W); err != nil {
		return nil, err
	}
	if h, err = b.timeAttn.forward(h); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, B, Fr, K, T, W); err != nil {
		return nil, err
	}
	// (B, Fr, K, T, W) → (B, T, K, Fr, W)
	if h, err = permuteC(h, 0, 3, 2, 1, 4); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, B*T, K*Fr, W); err != nil {
		return nil, err
	}
	if h, err = b.freqAttn.forward(h); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, B, T, K, Fr, W); err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 0, 2, 3, 1, 4); err != nil {
		return nil, err
	}
	return b.mlp.forward(h)
}

type dfFusion struct {
	attn *dfAttn
	mlp  *dfMLP
	proj *kLinear
}

// forward is JointFusionLayer: x, skip (B, C, Fr, T) → (B, C, Fr, T).
func (f *dfFusion) forward(x, skip *tensor.Tensor) (*tensor.Tensor, error) {
	B, C, Fr, T := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	h, err := ops.Stack([]*tensor.Tensor{x, skip}, 1) // (B, 2, C, Fr, T)
	if err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 0, 3, 1, 4, 2); err != nil { // (B, Fr, 2, T, C)
		return nil, err
	}
	if h, err = dfReshape(h, B*Fr, 2*T, C); err != nil {
		return nil, err
	}
	if h, err = f.attn.forward(h); err != nil {
		return nil, err
	}
	if h, err = f.mlp.forward(h); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, B*Fr, 2, T, C); err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, B*Fr, T, 2*C); err != nil {
		return nil, err
	}
	if h, err = f.proj.forward(h); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, B, Fr, T, C); err != nil {
		return nil, err
	}
	return permuteC(h, 0, 3, 1, 2)
}

func permuteC(x *tensor.Tensor, perm ...int) (*tensor.Tensor, error) {
	y, err := x.Permute(perm...)
	if err != nil {
		return nil, err
	}
	return y.Contiguous()
}

// ---------------------------------------------------------------------------
// Model

// DeFormer is a loaded release checkpoint.
type DeFormer struct {
	Cfg          DeFormerConfig
	dev          device.Device
	nFreq, nTime int

	enc      []*dfDown
	expand   *kLinear
	embed    *tensor.Tensor // (K, 1, 1, W)
	affScale *tensor.Tensor // (K, 1, 1, C)
	affShift *tensor.Tensor
	blocks   []*dfAxialBlock
	contract *kLinear
	fusions  []*dfFusion
	ups      []*dfUp // the shared up-samplers
	readout  []*dfUp // the last up-sampler, one per slot
}

// LoadDeFormer reads a release checkpoint (torch.save of {"format_version",
// "config", "model"}) onto dev, in float32.
func LoadDeFormer(path string, dev device.Device) (*DeFormer, error) {
	raw, ok, err := pth.Value(path, "config")
	if err != nil {
		return nil, err
	}
	cfgMap, isMap := raw.(map[string]any)
	if !ok || !isMap {
		return nil, fmt.Errorf("deformer: %s has no config dict", path)
	}
	if v, ok, err := pth.Value(path, "format_version"); err == nil && ok {
		if n, isInt := v.(int64); isInt && n > 1 {
			return nil, fmt.Errorf("deformer: checkpoint format %d is newer than this port (1)", n)
		}
	}
	cfg, err := parseDeFormerConfig(cfgMap)
	if err != nil {
		return nil, err
	}
	sd, err := pth.Load(path, "model", device.CPU())
	if err != nil {
		return nil, err
	}
	return newDeFormer(cfg, sd, dev)
}

func newDeFormer(cfg DeFormerConfig, sd map[string]*tensor.Tensor, dev device.Device) (*DeFormer, error) {
	m := &DeFormer{Cfg: cfg, dev: dev}
	m.nFreq, m.nTime = cfg.LatentShape()
	used := map[string]bool{}
	var lerr error
	get := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		t, ok := sd[name]
		if !ok {
			lerr = fmt.Errorf("deformer: missing weight %s", name)
			return nil
		}
		used[name] = true
		if t, lerr = dfF32(t); lerr != nil {
			return nil
		}
		var out *tensor.Tensor
		out, lerr = t.To(dev)
		return out
	}
	reshape := func(t *tensor.Tensor, dims ...int) *tensor.Tensor {
		if lerr != nil || t == nil {
			return nil
		}
		var out *tensor.Tensor
		out, lerr = dfReshape(t, dims...)
		return out
	}
	lin := func(p string) *kLinear {
		w := get(p + ".weight")
		b := get(p + ".bias")
		if lerr != nil {
			return nil
		}
		wt, err := transposeC(w)
		if err != nil {
			lerr = err
			return nil
		}
		return &kLinear{wt: wt, b: b}
	}
	attn := func(p string, nStreams, nTokens int) *dfAttn {
		a := &dfAttn{lnG: get(p + ".norm.weight"), lnB: get(p + ".norm.bias"), qkv: lin(p + ".attn.qkv"),
			out: lin(p + ".attn.out"), qN: get(p + ".attn.q_norm.scale"), kN: get(p + ".attn.k_norm.scale"),
			nStreams: nStreams, nTokens: nTokens}
		if lerr != nil {
			return nil
		}
		C := a.lnG.Dim(0)
		a.heads = dfPickHeads(C)
		if a.heads == 0 {
			lerr = fmt.Errorf("deformer: width %d has no head count", C)
			return nil
		}
		a.hd = C / a.heads
		a.cos, a.sinS, lerr = dfRoPETables(nStreams, nTokens, a.hd, dev)
		return a
	}
	mlp := func(p string) *dfMLP {
		return &dfMLP{lnG: get(p + ".norm.weight"), lnB: get(p + ".norm.bias"), fc1: lin(p + ".mlp.0"), fc2: lin(p + ".mlp.2")}
	}
	convT := func(p string, b int) *dfConvT {
		w := get(fmt.Sprintf("%s.band_convs.%d.weight", p, b))
		bias := get(fmt.Sprintf("%s.band_convs.%d.bias", p, b))
		if lerr != nil {
			return nil
		}
		cin, cout, k := w.Dim(0), w.Dim(1), w.Dim(2)
		c := &dfConvT{w: w, bias: bias, k: k, s: cfg.BandStrides[b], cout: cout}
		// (Cin, Cout, k, 1) → (Cin, k, Cout) → (Cin, k·Cout)
		wt := reshape(w, cin, cout, k)
		if lerr != nil {
			return nil
		}
		if wt, lerr = permuteC(wt, 0, 2, 1); lerr != nil {
			return nil
		}
		c.wt = reshape(wt, cin, k*cout)
		c.b = reshape(bias, 1, cout, 1, 1)
		return c
	}

	K := len(cfg.Sources)
	nLevels := len(cfg.Dims) - 1
	for i := range nLevels {
		p := fmt.Sprintf("encoder.%d", i)
		d := &dfDown{mergeW: get(p + ".merge.weight"), mergeB: get(p + ".merge.bias")}
		for b := range 3 {
			d.convW = append(d.convW, get(fmt.Sprintf("%s.band_convs.%d.weight", p, b)))
			d.convB = append(d.convB, get(fmt.Sprintf("%s.band_convs.%d.bias", p, b)))
			var layers []*dfGatedLayer
			for l := range cfg.BandDepths[b] {
				q := fmt.Sprintf("%s.band_mixers.%d.layers.%d", p, b, l)
				g := &dfGatedLayer{normInG: get(q + ".norm_in.weight"), normInB: get(q + ".norm_in.bias"),
					expandW: get(q + ".expand.weight"), expandB: get(q + ".expand.bias"),
					normHG: get(q + ".norm_hidden.weight"), normHB: get(q + ".norm_hidden.bias"),
					projectW: get(q + ".project.weight"), projB: get(q + ".project.bias"), k: cfg.ConvKernel}
				dw := get(q + ".depthwise.weight") // (h, 1, k)
				dwb := get(q + ".depthwise.bias")
				if lerr != nil {
					return nil, lerr
				}
				hdim, k := dw.Dim(0), dw.Dim(2)
				dwc := &kDWConv{k: k, dil: 1, pad: k / 2, b: reshape(dwb, 1, hdim, 1)}
				dw2, err := permuteC(reshape(dw, hdim, k), 1, 0)
				if err != nil {
					return nil, err
				}
				for j := range k {
					tap, err := dw2.Narrow(0, j, 1)
					if err != nil {
						return nil, err
					}
					dwc.taps = append(dwc.taps, reshape(tap, 1, hdim, 1))
				}
				g.depthwise = dwc
				layers = append(layers, g)
			}
			d.mixers = append(d.mixers, layers)
		}
		m.enc = append(m.enc, d)
	}
	m.expand = lin("bottleneck.expand")
	m.embed = get("bottleneck.embed")
	m.affScale = get("bottleneck.affine_scale")
	m.affShift = get("bottleneck.affine_shift")
	m.contract = lin("bottleneck.contract")
	for j := range cfg.NDemixLayers {
		p := fmt.Sprintf("bottleneck.blocks.%d", j)
		m.blocks = append(m.blocks, &dfAxialBlock{timeAttn: attn(p+".time_attn", K, m.nTime),
			freqAttn: attn(p+".freq_attn", K, m.nFreq), mlp: mlp(p + ".mlp")})
	}
	for i := range nLevels {
		p := fmt.Sprintf("fusions.%d", i)
		m.fusions = append(m.fusions, &dfFusion{attn: attn(p+".attn", 2, m.nTime), mlp: mlp(p + ".mlp"), proj: lin(p + ".proj")})
	}
	for i := range nLevels - 1 {
		u := &dfUp{}
		for b := range 3 {
			u.convs = append(u.convs, convT(fmt.Sprintf("upsamplers.%d", i), b))
		}
		m.ups = append(m.ups, u)
	}
	for k := range K {
		u := &dfUp{}
		for b := range 3 {
			u.convs = append(u.convs, convT(fmt.Sprintf("upsamplers.%d.slots.%d", nLevels-1, k), b))
		}
		m.readout = append(m.readout, u)
	}
	if lerr != nil {
		return nil, lerr
	}
	for name := range sd {
		if !used[name] {
			return nil, fmt.Errorf("deformer: unused weight %s", name)
		}
	}
	return m, nil
}

func dfF32(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t.DType() == dtype.F32 {
		return t, nil
	}
	return ops.Cast(t, dtype.F32)
}

// dfLevel is one encoder level's skip and band sizes (after, before).
type dfLevel struct {
	skip           *tensor.Tensor
	sizes, sizesIn []int
}

// deformerTrace holds a window's intermediate tensors (tests only).
type deformerTrace struct {
	spec, latent, slots *tensor.Tensor
	skips               []*tensor.Tensor
	stemsSpec           []*tensor.Tensor // per slot (1, 2C, F, T)
}

// Spectrogram is the model's STFT of one padded window: chans (C, L+pad) →
// (1, 2C, F, T), channel-major with re / im fastest.
func (m *DeFormer) spectrogram(chans [][]float32) (*tensor.Tensor, error) {
	c := m.Cfg
	var data []float32
	F, T := 0, 0
	for _, x := range chans {
		re, im, frames, bins, err := audio.STFT(x, c.NFFT, c.HopSize, nil, true)
		if err != nil {
			return nil, err
		}
		data = append(data, re...)
		data = append(data, im...)
		F, T = bins, frames
	}
	return tensor.New(data, []int{1, 2 * len(chans), F, T}, m.dev)
}

// SeparateWindow runs the network on one window of SegmentSamples samples
// per channel and returns stems[k][c] of the same length.
func (m *DeFormer) SeparateWindow(chans [][]float32) ([][][]float32, error) {
	return m.separateWindow(chans, nil)
}

func (m *DeFormer) separateWindow(chans [][]float32, tr *deformerTrace) ([][][]float32, error) {
	c := m.Cfg
	L := c.SegmentSamples
	if len(chans) != c.AudioChannels {
		return nil, fmt.Errorf("deformer: %d channels, the model takes %d", len(chans), c.AudioChannels)
	}
	pad := c.STFTPadding()
	padded := make([][]float32, len(chans))
	for i, x := range chans {
		if len(x) != L {
			return nil, fmt.Errorf("deformer: window of %d samples, the model takes %d", len(x), L)
		}
		padded[i] = make([]float32, L+pad)
		copy(padded[i], x)
	}
	spec, err := m.spectrogram(padded)
	if err != nil {
		return nil, err
	}
	// Encoder.
	x := spec
	levels := make([]dfLevel, len(m.enc))
	for i, d := range m.enc {
		var lv dfLevel
		if x, lv.skip, lv.sizes, lv.sizesIn, err = d.forward(&c, x); err != nil {
			return nil, err
		}
		levels[i] = lv
	}
	// De-Mix: (1, C, Fr, T) → (1, K, Fr, T, C).
	K, W := len(c.Sources), m.embed.Dim(3)
	_, C, Fr, T := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	h, err := permuteC(x, 0, 2, 3, 1)
	if err != nil {
		return nil, err
	}
	if h, err = m.expand.forward(h); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, 1, Fr, T, K, W); err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 0, 3, 1, 2, 4); err != nil {
		return nil, err
	}
	if h, err = ops.Add(h, m.embed); err != nil {
		return nil, err
	}
	for _, b := range m.blocks {
		if h, err = b.forward(h); err != nil {
			return nil, err
		}
	}
	if h, err = m.contract.forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.Mul(h, m.affScale); err != nil {
		return nil, err
	}
	slots, err := ops.Add(h, m.affShift)
	if err != nil {
		return nil, err
	}
	if tr != nil {
		tr.spec, tr.latent, tr.slots = spec, x, slots
		for _, lv := range levels {
			tr.skips = append(tr.skips, lv.skip)
		}
	}
	// The shared decoder, one slot at a time (each slot is an independent
	// row of the release's slot-folded batch).
	sl, err := permuteC(slots, 0, 1, 4, 2, 3) // (1, K, C, Fr, T)
	if err != nil {
		return nil, err
	}
	stems := make([][][]float32, K)
	for k := range K {
		y, err := sl.Narrow(1, k, 1)
		if err != nil {
			return nil, err
		}
		if y, err = contig(y); err != nil {
			return nil, err
		}
		if y, err = dfReshape(y, 1, C, Fr, T); err != nil {
			return nil, err
		}
		for i, f := range m.fusions {
			lv := levels[len(levels)-1-i]
			if y, err = f.forward(y, lv.skip); err != nil {
				return nil, err
			}
			up := m.readout[k]
			if i < len(m.ups) {
				up = m.ups[i]
			}
			if y, err = up.forward(y, lv.sizes, lv.sizesIn); err != nil {
				return nil, err
			}
		}
		if tr != nil {
			tr.stemsSpec = append(tr.stemsSpec, y)
		}
		host, err := kHost(y)
		if err != nil {
			return nil, err
		}
		F, Tn := y.Dim(2), y.Dim(3)
		stems[k] = make([][]float32, c.AudioChannels)
		for ch := range c.AudioChannels {
			re := host[(2*ch)*F*Tn : (2*ch+1)*F*Tn]
			im := host[(2*ch+1)*F*Tn : (2*ch+2)*F*Tn]
			wav, err := audio.ISTFT(re, im, Tn, c.NFFT, c.HopSize, nil, true)
			if err != nil {
				return nil, err
			}
			stems[k][ch] = wav[:L]
		}
	}
	return stems, nil
}

// DeFormerWindowStarts is Separator._window_starts: offsets of the windows
// covering n samples, hop round(seg·(1-overlap)), the last flush with the end.
func DeFormerWindowStarts(n, seg int, overlap float64) []int {
	hop := max(1, int(math.RoundToEven(float64(seg)*(1-overlap))))
	var starts []int
	for s := 0; s <= max(n-seg, 0); s += hop {
		starts = append(starts, s)
	}
	if starts[len(starts)-1]+seg < n {
		starts = append(starts, n-seg)
	}
	return starts
}

// SeparateSong is Separator.separate_tensor: chans (C, N) at the model's
// rate → stems[k][c] (N samples), windows overlap-added with a periodic
// Hann window floored at 1e-2 and divided by the realised weight sum.
// progress, if set, is called after each window.
func (m *DeFormer) SeparateSong(chans [][]float32, overlap float64, progress func(done, total int)) ([][][]float32, error) {
	if overlap < 0 || overlap >= 1 {
		return nil, fmt.Errorf("deformer: overlap %g outside [0, 1)", overlap)
	}
	seg := m.Cfg.SegmentSamples
	n := len(chans[0])
	N := max(n, seg)
	wav := make([][]float32, len(chans))
	for i, x := range chans {
		if len(x) != n {
			return nil, fmt.Errorf("deformer: channels of %d and %d samples", n, len(x))
		}
		wav[i] = make([]float32, N)
		copy(wav[i], x)
	}
	weight := make([]float32, seg)
	for i := range weight {
		w := float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(seg)))
		weight[i] = max(w, 1e-2)
	}
	K := len(m.Cfg.Sources)
	acc := make([][][]float32, K)
	for k := range acc {
		acc[k] = make([][]float32, len(chans))
		for c := range acc[k] {
			acc[k][c] = make([]float32, N)
		}
	}
	norm := make([]float32, N)
	starts := DeFormerWindowStarts(N, seg, overlap)
	win := make([][]float32, len(chans))
	for wi, s := range starts {
		for c := range chans {
			win[c] = wav[c][s : s+seg]
		}
		stems, err := m.SeparateWindow(win)
		if err != nil {
			return nil, err
		}
		for k := range K {
			for c := range chans {
				a := acc[k][c][s : s+seg]
				for i, v := range stems[k][c] {
					a[i] += v * weight[i]
				}
			}
		}
		for i := range seg {
			norm[s+i] += weight[i]
		}
		if progress != nil {
			progress(wi+1, len(starts))
		}
	}
	for k := range K {
		for c := range chans {
			a := acc[k][c]
			for i := range a {
				a[i] /= max(norm[i], 1e-8)
			}
			acc[k][c] = a[:n]
		}
	}
	return acc, nil
}

// Separate is Separator.separate: chans (C, N) at rate → stems[k][c] at the
// same rate and length. Mono is duplicated to stereo; other rates are
// resampled to the model's (torchaudio's sinc resampler) and back.
func (m *DeFormer) Separate(chans [][]float32, rate int, overlap float64, progress func(done, total int)) ([][][]float32, error) {
	if len(chans) == 1 && m.Cfg.AudioChannels == 2 {
		chans = [][]float32{chans[0], chans[0]}
	}
	if len(chans) != m.Cfg.AudioChannels {
		return nil, fmt.Errorf("deformer: %d channels, the model takes %d", len(chans), m.Cfg.AudioChannels)
	}
	nIn := len(chans[0])
	sr := m.Cfg.SampleRate
	in := chans
	if rate != sr {
		in = make([][]float32, len(chans))
		for c, x := range chans {
			y, err := audio.ResampleSinc(x, rate, sr)
			if err != nil {
				return nil, err
			}
			in[c] = y
		}
	}
	out, err := m.SeparateSong(in, overlap, progress)
	if err != nil {
		return nil, err
	}
	for k := range out {
		for c, x := range out[k] {
			if rate != sr {
				if x, err = audio.ResampleSinc(x, sr, rate); err != nil {
					return nil, err
				}
			}
			if len(x) > nIn {
				x = x[:nIn]
			}
			out[k][c] = x
		}
	}
	return out, nil
}

// dfReshape is Reshape after making x contiguous from offset 0.
func dfReshape(x *tensor.Tensor, dims ...int) (*tensor.Tensor, error) {
	x, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	return x.Reshape(dims...)
}
