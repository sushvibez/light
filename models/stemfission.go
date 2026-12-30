package models

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// Stem Fission (Meta, facebook/stem-fission, MIT): music source separation
// conditioned on a pre-trained audio encoder. The encoder (a PupuM2D-style
// transformer over 4×16 log-mel patches at 24 kHz, 2-D rotary positions)
// gives every layer's features, pooled to 128 channels per patch and
// interpolated to the separator's 100 Hz frames. A separator works on 8 s
// chunks at 44.1 kHz: STFT (2048 / 441, Hann), a spectral encoder (3×3
// conv, learned band queries attending over the 1025 bins), axial
// transformer layers over time and bands (rotary attention with per-head
// sigmoid gates, optional depthwise gated convs, a U-Net of time strides),
// each layer plus an adapter of the encoder features, and a spectral decoder
// whose complex masks multiply the input spectra before the iSTFT. v1-Large
// has one separator per stem (vocals, drums, bass; other is the rest), each
// refining estimates that sum to the mix over three passes; v1-Small
// separates four stems in one pass; dereverb-v1-Large splits isolated
// vocals into dry vocals and reverb. Songs are cut into overlapping chunks
// cross-faded back together, as the release's StemSeparator.

const (
	sfRate     = 44100
	sfChannels = 2
	sfNFFT     = 2048
	sfHop      = 441
	sfFreqs    = sfNFFT/2 + 1
	sfHeadDim  = 64
	sfChunk    = 8 * sfRate

	sfEncRate    = 24000
	sfEncNFFT    = 1024
	sfEncHop     = 240
	sfMels       = 128
	sfMelMean    = -4.089994845986366
	sfMelStd     = 2.0242277159094813
	sfPatchT     = 4
	sfPatchF     = 16
	sfPatches    = sfMels / sfPatchF
	sfStepLength = sfPatchT * sfEncHop
	sfPooled     = 128
	sfFeatureDim = sfPatches * sfPooled
)

// StemFissionEncoderConfig is the release's EncoderConfig.
type StemFissionEncoderConfig struct {
	Dim, Depth, Heads int
	LoudestChannel    bool // encode the louder channel instead of the mean of both
}

// StemFissionSeparatorConfig is the release's SeparatorConfig.
type StemFissionSeparatorConfig struct {
	Stems, Dim, Heads, Bands   int
	SpectralDim, SpectralHeads int
	FeatureLayers, FeatureDim  int
	RefinementPasses           int
	Strides                    []int
	ConvKernel                 int
	ValueGain, BandBias        bool
}

// StemFissionSeparatorFile is one separator checkpoint and its output
// stems in order.
type StemFissionSeparatorFile struct {
	Stems []string
	File  string
}

// StemFissionRelease is a released model (the release's models.Model).
type StemFissionRelease struct {
	Stems          []string
	Encoder        StemFissionEncoderConfig
	EncoderWeights string
	Separator      StemFissionSeparatorConfig
	Separators     []StemFissionSeparatorFile
	Residual       string // stem computed as the input minus every separated one
	ExtendEdges    bool   // songs extended by reflection beyond both ends
	DefaultQuality string
}

// Files lists the checkpoints a model needs for stems (all when empty).
func (r StemFissionRelease) Files(stems []string) []string {
	files := []string{r.EncoderWeights}
	for _, s := range r.neededSeparators(stems) {
		files = append(files, s.File)
	}
	return files
}

func (r StemFissionRelease) neededSeparators(stems []string) []StemFissionSeparatorFile {
	if len(stems) == 0 {
		stems = r.Stems
	}
	var out []StemFissionSeparatorFile
	for _, s := range r.Separators {
		if slices.Contains(stems, r.Residual) || slices.ContainsFunc(s.Stems, func(n string) bool { return slices.Contains(stems, n) }) {
			out = append(out, s)
		}
	}
	return out
}

func sfLargeSeparator() StemFissionSeparatorConfig {
	return StemFissionSeparatorConfig{Stems: 1, Dim: 512, Heads: 8, Bands: 256, SpectralDim: 192, SpectralHeads: 8,
		FeatureLayers: 33, FeatureDim: 1024, Strides: []int{1, 1, 1, 1, 1, 1, 1, 1}}
}

// StemFissionModels are the release's MODELS.
var StemFissionModels = map[string]StemFissionRelease{
	"v1-Large": {
		Stems:          []string{"vocals", "drums", "bass", "other"},
		Encoder:        StemFissionEncoderConfig{Dim: 1280, Depth: 32, Heads: 16},
		EncoderWeights: "stem-fission-v1-Large-encoder-8045edcd.pt",
		Separator: func() StemFissionSeparatorConfig {
			c := sfLargeSeparator()
			c.RefinementPasses = 3
			return c
		}(),
		Separators: []StemFissionSeparatorFile{
			{[]string{"vocals"}, "stem-fission-v1-Large-vocals-9b7b98a7.pt"},
			{[]string{"drums"}, "stem-fission-v1-Large-drums-d6cba0a7.pt"},
			{[]string{"bass"}, "stem-fission-v1-Large-bass-ebeedc44.pt"},
		},
		Residual: "other", ExtendEdges: true, DefaultQuality: "highest",
	},
	"v1-Small": {
		Stems:          []string{"vocals", "drums", "bass", "other"},
		Encoder:        StemFissionEncoderConfig{Dim: 1024, Depth: 24, Heads: 16},
		EncoderWeights: "stem-fission-v1-Small-encoder-da2aaa09.pt",
		Separator: StemFissionSeparatorConfig{Stems: 4, Dim: 384, Heads: 6, Bands: 128, SpectralDim: 128, SpectralHeads: 4,
			FeatureLayers: 25, FeatureDim: 1024, Strides: []int{1, 2, 4, 8, 8, 4, 2, 1}, ConvKernel: 9, ValueGain: true},
		Separators: []StemFissionSeparatorFile{
			{[]string{"drums", "bass", "other", "vocals"}, "stem-fission-v1-Small-separator-967e9642.pt"},
		},
		ExtendEdges: true, DefaultQuality: "medium",
	},
	"dereverb-v1-Large": {
		Stems:          []string{"vocals", "reverb"},
		Encoder:        StemFissionEncoderConfig{Dim: 1280, Depth: 32, Heads: 16, LoudestChannel: true},
		EncoderWeights: "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
		Separator: func() StemFissionSeparatorConfig {
			c := sfLargeSeparator()
			c.ValueGain, c.BandBias = true, true
			return c
		}(),
		Separators: []StemFissionSeparatorFile{{[]string{"vocals"}, "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt"}},
		Residual:   "reverb", ExtendEdges: false, DefaultQuality: "highest",
	},
}

// StemFissionQuality maps a quality setting to refinement passes per chunk
// and the number of chunks covering each sample.
var StemFissionQuality = map[string][2]int{"medium": {1, 2}, "high": {3, 2}, "highest": {3, 4}}

// sfBudget bounds the floats of the largest intermediate of one row chunk
// (attention scores, im2col columns, feed-forward hiddens).
var sfBudget = 1 << 26

// ---------------------------------------------------------------------------
// Shared pieces

// sfRotate is x·cos + pairswap(x)·sinS for x (..., L, hd): each adjacent
// channel pair rotated as a complex number (the release's apply_rotary).
func sfRotate(x, cos, sinS *tensor.Tensor) (*tensor.Tensor, error) {
	dims := x.Shape().Dims()
	hd := dims[len(dims)-1]
	pd := append(slices.Clone(dims[:len(dims)-1]), hd/2, 2)
	p, err := dfReshape(x, pd...)
	if err != nil {
		return nil, err
	}
	if p, err = ops.Flip(p, len(pd)-1); err != nil {
		return nil, err
	}
	if p, err = dfReshape(p, dims...); err != nil {
		return nil, err
	}
	if p, err = ops.Mul(p, sinS); err != nil {
		return nil, err
	}
	y, err := ops.Mul(x, cos)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, p)
}

// sfRotaryTables expands angles (L, hd/2) into cos and signed sin (L, hd).
func sfRotaryTables(angles []float32, L, hd int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	cos := make([]float32, L*hd)
	sin := make([]float32, L*hd)
	for l := range L {
		for c := range hd / 2 {
			a := float64(angles[l*hd/2+c])
			cv, sv := float32(math.Cos(a)), float32(math.Sin(a))
			cos[l*hd+2*c], cos[l*hd+2*c+1] = cv, cv
			sin[l*hd+2*c], sin[l*hd+2*c+1] = -sv, sv
		}
	}
	ct, err := tensor.New(cos, []int{L, hd}, dev)
	if err != nil {
		return nil, nil, err
	}
	st, err := tensor.New(sin, []int{L, hd}, dev)
	return ct, st, err
}

// sfLinspace is torch.linspace(start, end, n) in float32 (its two-sided
// formula: the first half counts up from start, the rest down from end).
func sfLinspace(start, end float32, n int) []float32 {
	out := make([]float32, n)
	if n == 1 {
		out[0] = start
		return out
	}
	step := (end - start) / float32(n-1)
	for i := range n {
		if i < n/2 {
			out[i] = start + step*float32(i)
		} else {
			out[i] = end - step*float32(n-i-1)
		}
	}
	return out
}

// sfRows runs fn over row chunks [a, b) of n rows, each of at most chunk
// rows, and concatenates the results along axis.
func sfRows(n, chunk, axis int, fn func(a, b int) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	chunk = max(1, chunk)
	if chunk >= n {
		return fn(0, n)
	}
	var outs []*tensor.Tensor
	for a := 0; a < n; a += chunk {
		o, err := fn(a, min(a+chunk, n))
		if err != nil {
			return nil, err
		}
		outs = append(outs, o)
	}
	return ops.Concat(outs, axis)
}

// sfNarrow is a contiguous Narrow.
func sfNarrow(x *tensor.Tensor, dim, start, n int) (*tensor.Tensor, error) {
	y, err := x.Narrow(dim, start, n)
	if err != nil {
		return nil, err
	}
	return y.Contiguous()
}

// sfDWConv is a depthwise Conv1d along axis 1 of channels-last x (S, L, D):
// taps[j] (D) per kernel tap, zero padding pad on both sides, the given
// stride.
func sfDWConv(x *tensor.Tensor, taps []*tensor.Tensor, bias *tensor.Tensor, pad, stride int) (*tensor.Tensor, error) {
	S, L, D := x.Dim(0), x.Dim(1), x.Dim(2)
	k := len(taps)
	n := (L+2*pad-k)/stride + 1
	Lp := L + 2*pad
	extra := (stride - Lp%stride) % stride
	xp, err := ops.Pad(x, 1, pad, pad+extra)
	if err != nil {
		return nil, err
	}
	Lp += extra
	if xp, err = dfReshape(xp, S, Lp/stride, stride, D); err != nil {
		return nil, err
	}
	var acc *tensor.Tensor
	for j, tap := range taps {
		v, err := xp.Narrow(1, j/stride, n)
		if err != nil {
			return nil, err
		}
		if v, err = v.Narrow(2, j%stride, 1); err != nil {
			return nil, err
		}
		if v, err = dfReshape(v, S, n, D); err != nil {
			return nil, err
		}
		p, err := ops.Mul(v, tap)
		if err != nil {
			return nil, err
		}
		if acc == nil {
			acc = p
		} else if acc, err = ops.Add(acc, p); err != nil {
			return nil, err
		}
	}
	if bias != nil {
		return ops.Add(acc, bias)
	}
	return acc, nil
}

// sfConv3 is a 3×3 Conv2d with padding 1 over x (1, C, H, W), run in
// chunks of rows (each with its one-row halo) to bound im2col memory.
func sfConv3(x, w, b *tensor.Tensor) (*tensor.Tensor, error) {
	C, H, W := x.Dim(1), x.Dim(2), x.Dim(3)
	rows := max(1, sfBudget/(W*C*9+W*w.Dim(0)))
	return sfRows(H, rows, 2, func(a, e int) (*tensor.Tensor, error) {
		lo, hi := max(a-1, 0), min(e+1, H)
		xs, err := sfNarrow(x, 2, lo, hi-lo)
		if err != nil {
			return nil, err
		}
		top, bot := 0, 0
		if a == 0 {
			top = 1
		}
		if e == H {
			bot = 1
		}
		if top+bot > 0 {
			if xs, err = ops.Pad(xs, 2, top, bot); err != nil {
				return nil, err
			}
		}
		return ops.Conv2d(xs, w, b, [2]int{1, 1}, [2]int{0, 1})
	})
}

// sfLoader reads a release state dict.
type sfLoader struct {
	sd   map[string]*tensor.Tensor
	used map[string]bool
	dev  device.Device
	err  error
	name string
}

func newSFLoader(path string, dev device.Device) (*sfLoader, error) {
	sd, err := pth.Load(path, "", device.CPU())
	if err != nil {
		return nil, err
	}
	return &sfLoader{sd: sd, used: map[string]bool{}, dev: dev, name: filepath.Base(path)}, nil
}

func (l *sfLoader) get(name string) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t, ok := l.sd[name]
	if !ok {
		l.err = fmt.Errorf("stem-fission: %s has no weight %s", l.name, name)
		return nil
	}
	l.used[name] = true
	if t.DType() != dtype.F32 {
		if t, l.err = ops.Cast(t, dtype.F32); l.err != nil {
			return nil
		}
	}
	var out *tensor.Tensor
	out, l.err = t.To(l.dev)
	return out
}

func (l *sfLoader) reshape(t *tensor.Tensor, dims ...int) *tensor.Tensor {
	if l.err != nil || t == nil {
		return nil
	}
	var out *tensor.Tensor
	out, l.err = dfReshape(t, dims...)
	return out
}

func (l *sfLoader) lin(p string, bias bool) *kLinear {
	w := l.get(p + ".weight")
	var b *tensor.Tensor
	if bias {
		b = l.get(p + ".bias")
	}
	if l.err != nil {
		return nil
	}
	wt, err := transposeC(w)
	if err != nil {
		l.err = err
		return nil
	}
	return &kLinear{wt: wt, b: b}
}

func (l *sfLoader) ln(p string) *kLN {
	return &kLN{g: l.get(p + ".weight"), b: l.get(p + ".bias"), eps: 1e-5}
}

// taps splits a depthwise Conv1d weight (D, 1, k) into k (D) tensors.
func (l *sfLoader) taps(p string) ([]*tensor.Tensor, *tensor.Tensor) {
	w := l.get(p + ".weight")
	b := l.get(p + ".bias")
	if l.err != nil {
		return nil, nil
	}
	D, k := w.Dim(0), w.Dim(2)
	wt, err := permuteC(l.reshape(w, D, k), 1, 0)
	if err != nil {
		l.err = err
		return nil, nil
	}
	taps := make([]*tensor.Tensor, k)
	for j := range k {
		if taps[j], l.err = sfNarrow(wt, 0, j, 1); l.err != nil {
			return nil, nil
		}
		taps[j] = l.reshape(taps[j], D)
	}
	return taps, b
}

func (l *sfLoader) finish() error {
	if l.err != nil {
		return l.err
	}
	for name := range l.sd {
		if !l.used[name] {
			return fmt.Errorf("stem-fission: unused weight %s in %s", name, l.name)
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Audio encoder

type sfEncBlock struct {
	attnLN, ffLN       *kLN
	qkv, out, ffIn, ff *kLinear
}

type sfEncoder struct {
	cfg     StemFissionEncoderConfig
	dev     device.Device
	patch   *kLinear // the (4, 16) patch conv as a (64 → dim) linear
	patchLN *kLN
	blocks  []*sfEncBlock
	norm    *kLN
	ones    *tensor.Tensor // (FEATURE_DIM) for the features' plain layer norm
	zeros   *tensor.Tensor
	filters [][]float32
	window  []float64
}

// sfHann is torch.hann_window(n) (periodic) in float32 arithmetic.
func sfHann(n int) []float64 {
	w := make([]float64, n)
	step := float32(2 * math.Pi / float64(n))
	for i := range w {
		c := float32(math.Cos(float64(float32(i) * step)))
		w[i] = float64(c*-0.5 + 0.5)
	}
	return w
}

func loadSFEncoder(path string, cfg StemFissionEncoderConfig, dev device.Device) (*sfEncoder, error) {
	if cfg.Dim%sfPooled != 0 || cfg.Dim%cfg.Heads != 0 || (cfg.Dim/cfg.Heads)%4 != 0 {
		return nil, fmt.Errorf("stem-fission: encoder width %d with %d heads", cfg.Dim, cfg.Heads)
	}
	l, err := newSFLoader(path, dev)
	if err != nil {
		return nil, err
	}
	e := &sfEncoder{cfg: cfg, dev: dev, filters: audio.MelFilterBank(sfMels, sfEncNFFT, sfEncRate, 0, sfEncRate/2),
		window: sfHann(sfEncNFFT)}
	w := l.reshape(l.get("patch_embedding.weight"), cfg.Dim, sfPatchT*sfPatchF)
	b := l.get("patch_embedding.bias")
	if l.err == nil {
		var wt *tensor.Tensor
		if wt, err = transposeC(w); err != nil {
			return nil, err
		}
		e.patch = &kLinear{wt: wt, b: b}
	}
	e.patchLN = l.ln("patch_norm")
	for i := range cfg.Depth {
		p := fmt.Sprintf("blocks.%d.", i)
		e.blocks = append(e.blocks, &sfEncBlock{attnLN: l.ln(p + "attention_norm"), qkv: l.lin(p+"qkv", true),
			out: l.lin(p+"attention_out", true), ffLN: l.ln(p + "feed_forward_norm"),
			ffIn: l.lin(p+"feed_forward_in", true), ff: l.lin(p+"feed_forward_out", true)})
	}
	e.norm = l.ln("norm")
	if err := l.finish(); err != nil {
		return nil, err
	}
	if e.ones, err = tensor.Ones(dtype.F32, []int{sfFeatureDim}, dev); err != nil {
		return nil, err
	}
	if e.zeros, err = tensor.Zeros(dtype.F32, []int{sfFeatureDim}, dev); err != nil {
		return nil, err
	}
	return e, nil
}

// downmix is the mean of the channels, or the louder one.
func (e *sfEncoder) downmix(chans [][]float32) []float32 {
	if e.cfg.LoudestChannel {
		best, bestE := 0, -1.0
		for c, x := range chans {
			var s float64
			for _, v := range x {
				s += float64(v) * float64(v)
			}
			if s > bestE {
				best, bestE = c, s
			}
		}
		return slices.Clone(chans[best])
	}
	out := make([]float32, len(chans[0]))
	for i := range out {
		var s float32
		for _, x := range chans {
			s += x[i]
		}
		out[i] = s / float32(len(chans))
	}
	return out
}

// logMel is log_mel_spectrogram for mono audio at 24 kHz: (frames, 128),
// frames = len/240.
func (e *sfEncoder) logMel(x []float32) ([]float32, int, error) {
	pad := (sfEncNFFT - sfEncHop) / 2
	n := len(x)
	padded := make([]float32, n+2*pad)
	for i := range padded {
		j := i - pad
		if j < 0 {
			j = -j
		} else if j >= n {
			j = 2*(n-1) - j
		}
		padded[i] = x[j]
	}
	re, im, frames, bins, err := audio.STFTValid(padded, sfEncNFFT, sfEncHop, e.window)
	if err != nil {
		return nil, 0, err
	}
	mag := make([]float32, bins)
	mel := make([]float32, frames*sfMels)
	for t := range frames {
		for k := range bins {
			r, i := re[k*frames+t], im[k*frames+t]
			mag[k] = float32(math.Sqrt(float64(r*r + i*i + 1e-9)))
		}
		for m, row := range e.filters {
			var s float32
			for k, f := range row {
				s += mag[k] * f
			}
			v := float32(math.Log(float64(max(s, 1e-5))))
			mel[t*sfMels+m] = (v - float32(sfMelMean)) / float32(sfMelStd)
		}
	}
	return mel, frames, nil
}

// rotary is the 2-D rotary embedding of the (step, patch) grid.
func (e *sfEncoder) rotary(steps int) (*tensor.Tensor, *tensor.Tensor, error) {
	hd := e.cfg.Dim / e.cfg.Heads
	q := hd / 4
	exps := sfLinspace(0, float32(math.Log2(112)), q)
	freq := make([]float32, q)
	for i, x := range exps {
		freq[i] = float32(math.Pi) * float32(math.Pow(2, float64(x)))
	}
	st := sfLinspace(-1, 1, steps)
	pt := sfLinspace(-1, 1, sfPatches)
	L := steps * sfPatches
	angles := make([]float32, L*hd/2)
	for s := range steps {
		for p := range sfPatches {
			row := angles[(s*sfPatches+p)*hd/2:]
			for i := range q {
				row[i] = st[s] * freq[i]
				row[q+i] = pt[p] * freq[i]
			}
		}
	}
	return sfRotaryTables(angles, L, hd, e.dev)
}

func (b *sfEncBlock) forward(x, cos, sin *tensor.Tensor, heads int) (*tensor.Tensor, error) {
	L, D := x.Dim(0), x.Dim(1)
	hd := D / heads
	h, err := b.attnLN.forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = b.qkv.forward(h); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, 1, L, 3, heads, hd); err != nil {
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
		if qkv[i], err = dfReshape(qkv[i], 1, heads, L, hd); err != nil {
			return nil, err
		}
	}
	q, err := sfRotate(qkv[0], cos, sin)
	if err != nil {
		return nil, err
	}
	k, err := sfRotate(qkv[1], cos, sin)
	if err != nil {
		return nil, err
	}
	o, err := dfAttention(q, k, qkv[2])
	if err != nil {
		return nil, err
	}
	if o, err = permuteC(o, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if o, err = dfReshape(o, L, D); err != nil {
		return nil, err
	}
	if o, err = b.out.forward(o); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, o); err != nil {
		return nil, err
	}
	if h, err = b.ffLN.forward(x); err != nil {
		return nil, err
	}
	if h, err = b.ffIn.forward(h); err != nil {
		return nil, err
	}
	gv, err := ops.Chunk(h, 2, 1)
	if err != nil {
		return nil, err
	}
	g, err := ops.SiLU(gv[0])
	if err != nil {
		return nil, err
	}
	if h, err = ops.Mul(g, gv[1]); err != nil {
		return nil, err
	}
	if h, err = b.ff.forward(h); err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

// pool averages each token's channels down to 128 and joins a step's
// patches: (steps·8, dim) → (steps, 1024).
func (e *sfEncoder) pool(x *tensor.Tensor) (*tensor.Tensor, error) {
	L := x.Dim(0)
	p, err := dfReshape(x, L, sfPooled, e.cfg.Dim/sfPooled)
	if err != nil {
		return nil, err
	}
	if p, err = ops.Mean(p, ops.ReduceOptions{Axes: []int{2}}); err != nil {
		return nil, err
	}
	return dfReshape(p, L/sfPatches, sfFeatureDim)
}

// sfEncTrace holds the encoder's intermediates (tests only).
type sfEncTrace struct {
	mel   []float32
	steps *tensor.Tensor // (steps, layers, 1024) before interpolation
}

// forward encodes a chunk chans (2, n) at 44.1 kHz into layer-normalized
// features (ceil(n/441), depth+1, 1024).
func (e *sfEncoder) forward(chans [][]float32, tr *sfEncTrace) (*tensor.Tensor, error) {
	n := len(chans[0])
	frames := (n + sfHop - 1) / sfHop
	mono, err := audio.ResampleSinc(e.downmix(chans), sfRate, sfEncRate)
	if err != nil {
		return nil, err
	}
	if len(mono) < sfStepLength {
		mono = append(mono, make([]float32, sfStepLength-len(mono))...)
	}
	mel, T, err := e.logMel(mono)
	if err != nil {
		return nil, err
	}
	steps := T / sfPatchT
	L := steps * sfPatches
	patches := make([]float32, L*sfPatchT*sfPatchF)
	for s := range steps {
		for p := range sfPatches {
			row := patches[(s*sfPatches+p)*sfPatchT*sfPatchF:]
			for i := range sfPatchT {
				copy(row[i*sfPatchF:(i+1)*sfPatchF], mel[(s*sfPatchT+i)*sfMels+p*sfPatchF:])
			}
		}
	}
	x, err := tensor.New(patches, []int{L, sfPatchT * sfPatchF}, e.dev)
	if err != nil {
		return nil, err
	}
	if x, err = e.patch.forward(x); err != nil {
		return nil, err
	}
	if x, err = e.patchLN.forward(x); err != nil {
		return nil, err
	}
	cos, sin, err := e.rotary(steps)
	if err != nil {
		return nil, err
	}
	f, err := e.pool(x)
	if err != nil {
		return nil, err
	}
	feats := []*tensor.Tensor{f}
	for i, b := range e.blocks {
		if x, err = b.forward(x, cos, sin, e.cfg.Heads); err != nil {
			return nil, err
		}
		y := x
		if i == len(e.blocks)-1 {
			if y, err = e.norm.forward(x); err != nil {
				return nil, err
			}
		}
		if f, err = e.pool(y); err != nil {
			return nil, err
		}
		feats = append(feats, f)
	}
	st, err := ops.Stack(feats, 1) // (steps, layers, 1024)
	if err != nil {
		return nil, err
	}
	if tr != nil {
		tr.mel, tr.steps = mel, st
	}
	// Linear interpolation from encoder steps to separator frames.
	host, err := kHost(st)
	if err != nil {
		return nil, err
	}
	layers := len(feats)
	row := layers * sfFeatureDim
	out := make([]float32, frames*row)
	last := steps - 1
	for t := range frames {
		sec := float32(t) * float32(float64(sfHop)/sfRate)
		pos := (sec*sfEncRate - float32(sfStepLength-1)/2) / sfStepLength
		pos = min(max(pos, 0), float32(last))
		left := int(pos)
		right := min(left+1, last)
		w := pos - float32(left)
		a, b := host[left*row:(left+1)*row], host[right*row:(right+1)*row]
		o := out[t*row : (t+1)*row]
		for i := range o {
			if w < 0.5 {
				o[i] = a[i] + w*(b[i]-a[i])
			} else {
				o[i] = b[i] - (b[i]-a[i])*(1-w)
			}
		}
	}
	ft, err := tensor.New(out, []int{frames, layers, sfFeatureDim}, e.dev)
	if err != nil {
		return nil, err
	}
	return ops.LayerNorm(ft, e.ones, e.zeros, 1e-5)
}

// ---------------------------------------------------------------------------
// Separator

type sfAttn struct {
	norm           *tensor.Tensor
	qkv, gate, out *kLinear
	heads          int
	valueGain      *tensor.Tensor // (heads, 1, 1) or nil
	bias           *tensor.Tensor // (heads, L, L) or nil
}

type sfGatedConv struct {
	normIn, normOut *tensor.Tensor
	projIn, projOut *kLinear
	taps            []*tensor.Tensor
	convB           *tensor.Tensor
}

type sfBlock struct {
	attn     *sfAttn
	conv     *sfGatedConv
	ffNorm   *tensor.Tensor
	ff1, ff2 *kLinear
	norm     *tensor.Tensor
}

type sfAxial struct{ time, band *sfBlock }

type sfDown struct {
	taps  []*tensor.Tensor
	convB *tensor.Tensor
	proj  *kLinear
	norm  *tensor.Tensor
}

type sfSpecAttn struct {
	heads        int
	queries      *tensor.Tensor // (1, heads, Q, hd)
	bias         *tensor.Tensor // (heads, Q, K)
	norm, ffNorm *tensor.Tensor
	kv, out      *kLinear
	ffIn, ffOut  *kLinear
}

type sfAdapter struct {
	layerW, layerB  *tensor.Tensor
	projIn, projOut *kLinear
	taps            []*tensor.Tensor
	convB           *tensor.Tensor
}

type sfSeparator struct {
	cfg             StemFissionSeparatorConfig
	names           []string
	dev             device.Device
	outputs, inputs int

	encConvW, encConvB, encNormIn *tensor.Tensor
	encAttn                       *sfSpecAttn
	encOutW, encOutB, encNormOut  *tensor.Tensor
	decConvW, decConvB            *tensor.Tensor
	decAttn                       *sfSpecAttn
	decOutW, decOutB              *tensor.Tensor
	passEmb                       []*tensor.Tensor // (dim) per refinement pass
	adapters                      []*sfAdapter
	layers                        []*sfAxial
	down                          []*sfDown
	up                            []*kLinear
	rotary                        map[int][2]*tensor.Tensor
}

func loadSFSeparator(path string, cfg StemFissionSeparatorConfig, names []string, dev device.Device) (*sfSeparator, error) {
	if len(names) != cfg.Stems {
		return nil, fmt.Errorf("stem-fission: %d stem names for a %d-stem separator", len(names), cfg.Stems)
	}
	l, err := newSFLoader(path, dev)
	if err != nil {
		return nil, err
	}
	s := &sfSeparator{cfg: cfg, names: names, dev: dev, rotary: map[int][2]*tensor.Tensor{}}
	iterative := cfg.RefinementPasses > 0
	s.outputs, s.inputs = cfg.Stems, 1
	if iterative {
		s.outputs = cfg.Stems + 1
		s.inputs = s.outputs
	}
	spec := func(p string, queries int) *sfSpecAttn {
		d := cfg.SpectralDim
		a := &sfSpecAttn{heads: cfg.SpectralHeads, bias: l.get(p + ".bias"), norm: l.get(p + ".norm.weight"),
			kv: l.lin(p+".key_value", false), out: l.lin(p+".out", false), ffNorm: l.get(p + ".feed_forward_norm.weight"),
			ffIn: l.lin(p+".feed_forward_in", true), ffOut: l.lin(p+".feed_forward_out", true)}
		a.queries = l.reshape(l.get(p+".queries"), 1, a.heads, queries, d/a.heads)
		return a
	}
	s.encConvW, s.encConvB = l.get("encoder.conv_in.weight"), l.get("encoder.conv_in.bias")
	s.encNormIn = l.get("encoder.norm_in.weight")
	s.encAttn = spec("encoder.attention", cfg.Bands)
	s.encOutW, s.encOutB = l.get("encoder.conv_out.weight"), l.get("encoder.conv_out.bias")
	s.encNormOut = l.get("encoder.norm_out.weight")
	s.decConvW, s.decConvB = l.get("decoder.conv_in.weight"), l.get("decoder.conv_in.bias")
	s.decAttn = spec("decoder.attention", sfFreqs)
	s.decOutW, s.decOutB = l.get("decoder.conv_out.weight"), l.get("decoder.conv_out.bias")
	if iterative {
		pe := l.get("pass_embedding")
		for i := range cfg.RefinementPasses {
			if l.err != nil {
				break
			}
			var r *tensor.Tensor
			if r, l.err = sfNarrow(pe, 0, i, 1); l.err == nil {
				s.passEmb = append(s.passEmb, l.reshape(r, cfg.Dim))
			}
		}
	}
	for i := range len(cfg.Strides) + 1 {
		p := fmt.Sprintf("adapters.%d.", i)
		a := &sfAdapter{layerW: l.get(p + "layer_weight"), layerB: l.get(p + "layer_bias"),
			projIn: l.lin(p+"proj_in", true), projOut: l.lin(p+"proj_out", true)}
		a.taps, a.convB = l.taps(p + "conv")
		s.adapters = append(s.adapters, a)
	}
	block := func(p string, conv, bias bool) *sfBlock {
		b := &sfBlock{attn: &sfAttn{norm: l.get(p + ".attention.norm.weight"), qkv: l.lin(p+".attention.qkv", false),
			gate: l.lin(p+".attention.gate", true), out: l.lin(p+".attention.out", false), heads: cfg.Heads},
			ffNorm: l.get(p + ".feed_forward.0.weight"), ff1: l.lin(p+".feed_forward.1", true),
			ff2: l.lin(p+".feed_forward.3", true), norm: l.get(p + ".norm.weight")}
		if cfg.ValueGain {
			b.attn.valueGain = l.get(p + ".attention.value_gain")
		}
		if bias {
			b.attn.bias = l.get(p + ".attention.bias")
		}
		if conv {
			c := &sfGatedConv{normIn: l.get(p + ".conv.norm_in.weight"), projIn: l.lin(p+".conv.proj_in", true),
				normOut: l.get(p + ".conv.norm_out.weight"), projOut: l.lin(p+".conv.proj_out", true)}
			c.taps, c.convB = l.taps(p + ".conv.conv")
			b.conv = c
		}
		return b
	}
	for i := range cfg.Strides {
		p := fmt.Sprintf("layers.%d.", i)
		s.layers = append(s.layers, &sfAxial{time: block(p+"time", cfg.ConvKernel > 0, false), band: block(p+"band", false, cfg.BandBias)})
	}
	levels := int(math.Log2(float64(slices.Max(cfg.Strides))))
	for i := range levels {
		p := fmt.Sprintf("downsample.%d.", i)
		d := &sfDown{proj: l.lin(p+"proj", true), norm: l.get(p + "norm.weight")}
		d.taps, d.convB = l.taps(p + "conv")
		s.down = append(s.down, d)
		s.up = append(s.up, l.lin(fmt.Sprintf("upsample.%d.proj", i), true))
	}
	if err := l.finish(); err != nil {
		return nil, err
	}
	return s, nil
}

// timeRotary is the separator's 1-D rotary table for length positions.
func (s *sfSeparator) timeRotary(length int) (*tensor.Tensor, *tensor.Tensor, error) {
	if r, ok := s.rotary[length]; ok {
		return r[0], r[1], nil
	}
	freq := make([]float32, sfHeadDim/2)
	for i := range freq {
		freq[i] = float32(math.Pow(10000, float64(float32(-2*i)/sfHeadDim)))
	}
	angles := make([]float32, length*sfHeadDim/2)
	for t := range length {
		for i, f := range freq {
			angles[t*sfHeadDim/2+i] = float32(t) * f
		}
	}
	c, sn, err := sfRotaryTables(angles, length, sfHeadDim, s.dev)
	if err != nil {
		return nil, nil, err
	}
	s.rotary[length] = [2]*tensor.Tensor{c, sn}
	return c, sn, nil
}

// forward is Attention over x (S, L, D).
func (a *sfAttn) forward(x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	S, L := x.Dim(0), x.Dim(1)
	H := a.heads
	h, err := ops.RMSNorm(x, a.norm, 1e-24)
	if err != nil {
		return nil, err
	}
	qkv, err := a.qkv.forward(h)
	if err != nil {
		return nil, err
	}
	if qkv, err = dfReshape(qkv, S, L, 3, H, sfHeadDim); err != nil {
		return nil, err
	}
	if qkv, err = permuteC(qkv, 2, 0, 3, 1, 4); err != nil {
		return nil, err
	}
	parts, err := ops.Chunk(qkv, 3, 0)
	if err != nil {
		return nil, err
	}
	for i := range parts {
		if parts[i], err = dfReshape(parts[i], S, H, L, sfHeadDim); err != nil {
			return nil, err
		}
	}
	q, err := sfRotate(parts[0], cos, sin)
	if err != nil {
		return nil, err
	}
	k, err := sfRotate(parts[1], cos, sin)
	if err != nil {
		return nil, err
	}
	v := parts[2]
	var o *tensor.Tensor
	if a.bias == nil {
		o, err = dfAttention(q, k, v)
	} else {
		o, err = nn.SDPA(q, k, v, a.bias)
	}
	if err != nil {
		return nil, err
	}
	if a.valueGain != nil {
		g, err := ops.Mul(v, a.valueGain)
		if err != nil {
			return nil, err
		}
		if o, err = ops.Add(o, g); err != nil {
			return nil, err
		}
	}
	if o, err = permuteC(o, 0, 2, 1, 3); err != nil { // (S, L, H, 64)
		return nil, err
	}
	g, err := a.gate.forward(h)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Sigmoid(g); err != nil {
		return nil, err
	}
	if g, err = dfReshape(g, S, L, H, 1); err != nil {
		return nil, err
	}
	if o, err = ops.Mul(o, g); err != nil {
		return nil, err
	}
	if o, err = dfReshape(o, S, L, H*sfHeadDim); err != nil {
		return nil, err
	}
	return a.out.forward(o)
}

func (c *sfGatedConv) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := ops.RMSNorm(x, c.normIn, 1e-24)
	if err != nil {
		return nil, err
	}
	if h, err = c.projIn.forward(h); err != nil {
		return nil, err
	}
	ab, err := ops.Chunk(h, 2, 2)
	if err != nil {
		return nil, err
	}
	g, err := ops.Sigmoid(ab[1])
	if err != nil {
		return nil, err
	}
	if h, err = ops.Mul(ab[0], g); err != nil {
		return nil, err
	}
	if h, err = sfDWConv(h, c.taps, c.convB, len(c.taps)/2, 1); err != nil {
		return nil, err
	}
	if h, err = ops.RMSNorm(h, c.normOut, 1e-24); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return c.projOut.forward(h)
}

// forward is TransformerBlock over x (S, L, D), in chunks of sequences.
func (b *sfBlock) forward(x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	S, L, D := x.Dim(0), x.Dim(1), x.Dim(2)
	per := L * max(b.attn.heads*L, 3*b.attn.heads*sfHeadDim, 4*D)
	return sfRows(S, sfBudget/per, 0, func(lo, hi int) (*tensor.Tensor, error) {
		xs, err := sfNarrow(x, 0, lo, hi-lo)
		if err != nil {
			return nil, err
		}
		a, err := b.attn.forward(xs, cos, sin)
		if err != nil {
			return nil, err
		}
		if xs, err = ops.Add(xs, a); err != nil {
			return nil, err
		}
		if b.conv != nil {
			c, err := b.conv.forward(xs)
			if err != nil {
				return nil, err
			}
			if xs, err = ops.Add(xs, c); err != nil {
				return nil, err
			}
		}
		h, err := ops.RMSNorm(xs, b.ffNorm, 1e-24)
		if err != nil {
			return nil, err
		}
		if h, err = b.ff1.forward(h); err != nil {
			return nil, err
		}
		if h, err = ops.GeluErf(h); err != nil {
			return nil, err
		}
		if h, err = b.ff2.forward(h); err != nil {
			return nil, err
		}
		if xs, err = ops.Add(xs, h); err != nil {
			return nil, err
		}
		return ops.RMSNorm(xs, b.norm, 1e-24)
	})
}

// forward is AxialLayer on tokens x (F, Bn, D).
func (a *sfAxial) forward(x *tensor.Tensor, s *sfSeparator) (*tensor.Tensor, error) {
	F, Bn := x.Dim(0), x.Dim(1)
	tc, ts, err := s.timeRotary(F)
	if err != nil {
		return nil, err
	}
	bc, bs, err := s.timeRotary(Bn)
	if err != nil {
		return nil, err
	}
	h, err := permuteC(x, 1, 0, 2)
	if err != nil {
		return nil, err
	}
	if h, err = a.time.forward(h, tc, ts); err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 1, 0, 2); err != nil {
		return nil, err
	}
	return a.band.forward(h, bc, bs)
}

// forward halves the frame rate of tokens x (F, Bn, D).
func (d *sfDown) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := permuteC(x, 1, 0, 2)
	if err != nil {
		return nil, err
	}
	if h, err = sfDWConv(h, d.taps, d.convB, 2, 2); err != nil {
		return nil, err
	}
	if h, err = d.proj.forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.RMSNorm(h, d.norm, 1e-24); err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return permuteC(h, 1, 0, 2)
}

// sfUpsample doubles the frame rate of x (F, Bn, D) and adds proj(skip).
func sfUpsample(proj *kLinear, x, skip *tensor.Tensor) (*tensor.Tensor, error) {
	F, Bn, D := x.Dim(0), x.Dim(1), x.Dim(2)
	following := x
	if F > 1 {
		tail, err := sfNarrow(x, 0, 1, F-1)
		if err != nil {
			return nil, err
		}
		lastF, err := sfNarrow(x, 0, F-1, 1)
		if err != nil {
			return nil, err
		}
		if following, err = ops.Concat([]*tensor.Tensor{tail, lastF}, 0); err != nil {
			return nil, err
		}
	}
	mid, err := ops.Add(x, following)
	if err != nil {
		return nil, err
	}
	if mid, err = ops.Affine(mid, 0.5, 0); err != nil {
		return nil, err
	}
	h, err := ops.Stack([]*tensor.Tensor{x, mid}, 1)
	if err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, 2*F, Bn, D); err != nil {
		return nil, err
	}
	if h, err = sfNarrow(h, 0, 0, skip.Dim(0)); err != nil {
		return nil, err
	}
	p, err := proj.forward(skip)
	if err != nil {
		return nil, err
	}
	return ops.Add(h, p)
}

// forward is SpectralAttention on x (n, K, d) → (n, Q, d).
func (a *sfSpecAttn) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	n, K, d := x.Dim(0), x.Dim(1), x.Dim(2)
	H, Q := a.heads, a.queries.Dim(2)
	hd := d / H
	h, err := ops.RMSNorm(x, a.norm, 1e-6)
	if err != nil {
		return nil, err
	}
	if h, err = a.kv.forward(h); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, n, K, H, 2, hd); err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 3, 0, 2, 1, 4); err != nil {
		return nil, err
	}
	kv, err := ops.Chunk(h, 2, 0)
	if err != nil {
		return nil, err
	}
	k, err := dfReshape(kv[0], n, H, K, hd)
	if err != nil {
		return nil, err
	}
	v, err := dfReshape(kv[1], n, H, K, hd)
	if err != nil {
		return nil, err
	}
	q, err := a.queries.Expand(n, H, Q, hd)
	if err != nil {
		return nil, err
	}
	if q, err = q.Contiguous(); err != nil {
		return nil, err
	}
	o, err := nn.SDPA(q, k, v, a.bias)
	if err != nil {
		return nil, err
	}
	if o, err = permuteC(o, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if o, err = dfReshape(o, n, Q, d); err != nil {
		return nil, err
	}
	if o, err = a.out.forward(o); err != nil {
		return nil, err
	}
	f, err := ops.RMSNorm(o, a.ffNorm, 1e-6)
	if err != nil {
		return nil, err
	}
	if f, err = a.ffIn.forward(f); err != nil {
		return nil, err
	}
	vg, err := ops.Chunk(f, 2, 2)
	if err != nil {
		return nil, err
	}
	g, err := ops.SiLU(vg[1])
	if err != nil {
		return nil, err
	}
	if f, err = ops.Mul(vg[0], g); err != nil {
		return nil, err
	}
	if f, err = a.ffOut.forward(f); err != nil {
		return nil, err
	}
	return ops.Add(o, f)
}

// chunked runs the attention over rows of x (F, K, d) in chunks.
func (a *sfSpecAttn) chunked(x *tensor.Tensor) (*tensor.Tensor, error) {
	F, K, d := x.Dim(0), x.Dim(1), x.Dim(2)
	Q := a.queries.Dim(2)
	per := max(a.heads*Q*K, Q*4*d, K*2*d)
	return sfRows(F, sfBudget/per, 0, func(lo, hi int) (*tensor.Tensor, error) {
		xs, err := sfNarrow(x, 0, lo, hi-lo)
		if err != nil {
			return nil, err
		}
		return a.forward(xs)
	})
}

// forward is Adapter: features (F, layers, 1024) taken every stride-th
// frame → (ceil(F/stride), D).
func (a *sfAdapter) forward(feats *tensor.Tensor, stride int) (*tensor.Tensor, error) {
	F := feats.Dim(0)
	x, err := ops.Mul(feats, a.layerW)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Sum(x, ops.ReduceOptions{Axes: []int{1}}); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, a.layerB); err != nil {
		return nil, err
	}
	if stride > 1 {
		n := (F + stride - 1) / stride
		if pad := n*stride - F; pad > 0 {
			if x, err = ops.Pad(x, 0, 0, pad); err != nil {
				return nil, err
			}
		}
		if x, err = dfReshape(x, n, stride, x.Dim(1)); err != nil {
			return nil, err
		}
		if x, err = sfNarrow(x, 1, 0, 1); err != nil {
			return nil, err
		}
		if x, err = dfReshape(x, n, x.Dim(2)); err != nil {
			return nil, err
		}
	}
	if x, err = a.projIn.forward(x); err != nil {
		return nil, err
	}
	if x, err = ops.GeluErf(x); err != nil {
		return nil, err
	}
	if x, err = a.projOut.forward(x); err != nil {
		return nil, err
	}
	n, D := x.Dim(0), x.Dim(1)
	if x, err = dfReshape(x, 1, n, D); err != nil {
		return nil, err
	}
	if x, err = sfDWConv(x, a.taps, a.convB, 1, 1); err != nil {
		return nil, err
	}
	return dfReshape(x, n, D)
}

// sfAddResidual adds residual (Fr, D) to the first frames of x (F, Bn, D).
func sfAddResidual(x, r *tensor.Tensor) (*tensor.Tensor, error) {
	F, Fr, D := x.Dim(0), r.Dim(0), r.Dim(1)
	var err error
	if Fr < F {
		if r, err = ops.Pad(r, 0, 0, F-Fr); err != nil {
			return nil, err
		}
	} else if Fr > F {
		if r, err = sfNarrow(r, 0, 0, F); err != nil {
			return nil, err
		}
	}
	if r, err = dfReshape(r, F, 1, D); err != nil {
		return nil, err
	}
	return ops.Add(x, r)
}

// sfSepTrace holds a separator's intermediates (tests only).
type sfSepTrace struct {
	tokens []*tensor.Tensor // spectral encoder output (+ embedding, residual 0) per estimate
	masks  []*tensor.Tensor // decoder output per estimate
	passes [][][][]float32  // each pass's estimates before the sum correction
}

// transform predicts masks (1, Cm, F, 1025) from spectra x (1, Cin, F, 1025).
func (s *sfSeparator) transform(x *tensor.Tensor, residuals []*tensor.Tensor, emb *tensor.Tensor, tr *sfSepTrace) (*tensor.Tensor, error) {
	F := x.Dim(2)
	sd := s.cfg.SpectralDim
	// Spectral encoder: conv, then the band queries frame by frame.
	h, err := sfConv3(x, s.encConvW, s.encConvB)
	if err != nil {
		return nil, err
	}
	per := max(s.encAttn.heads*s.cfg.Bands*sfFreqs, sfFreqs*sd*9)
	h, err = sfRows(F, sfBudget/per, 0, func(lo, hi int) (*tensor.Tensor, error) {
		c, err := sfNarrow(h, 2, lo, hi-lo)
		if err != nil {
			return nil, err
		}
		if c, err = permuteC(c, 0, 2, 3, 1); err != nil {
			return nil, err
		}
		if c, err = dfReshape(c, hi-lo, sfFreqs, sd); err != nil {
			return nil, err
		}
		if c, err = ops.RMSNorm(c, s.encNormIn, 1e-6); err != nil {
			return nil, err
		}
		return s.encAttn.forward(c)
	}) // (F, Bn, sd)
	if err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 2, 0, 1); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, 1, sd, F, s.cfg.Bands); err != nil {
		return nil, err
	}
	if h, err = sfConv3(h, s.encOutW, s.encOutB); err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 0, 2, 3, 1); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, F, s.cfg.Bands, s.cfg.Dim); err != nil {
		return nil, err
	}
	if h, err = ops.RMSNorm(h, s.encNormOut, 1e-6); err != nil {
		return nil, err
	}
	if tr != nil {
		tr.tokens = append(tr.tokens, h)
	}
	if emb != nil {
		if h, err = ops.Add(h, emb); err != nil {
			return nil, err
		}
	}
	if h, err = sfAddResidual(h, residuals[0]); err != nil {
		return nil, err
	}
	// Axial layers with their time strides.
	var skips []*tensor.Tensor
	stride := 1
	for i, layer := range s.layers {
		next := s.cfg.Strides[i]
		if next > stride {
			skips = append(skips, h)
			if h, err = s.down[len(skips)-1].forward(h); err != nil {
				return nil, err
			}
		} else if next < stride {
			skip := skips[len(skips)-1]
			skips = skips[:len(skips)-1]
			if h, err = sfUpsample(s.up[len(skips)], h, skip); err != nil {
				return nil, err
			}
		}
		stride = next
		if h, err = layer.forward(h, s); err != nil {
			return nil, err
		}
		if h, err = sfAddResidual(h, residuals[i+1]); err != nil {
			return nil, err
		}
	}
	// Spectral decoder.
	if h, err = permuteC(h, 2, 0, 1); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, 1, s.cfg.Dim, F, s.cfg.Bands); err != nil {
		return nil, err
	}
	if h, err = sfConv3(h, s.decConvW, s.decConvB); err != nil {
		return nil, err
	}
	if h, err = permuteC(h, 0, 2, 3, 1); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, F, s.cfg.Bands, sd); err != nil {
		return nil, err
	}
	if h, err = s.decAttn.chunked(h); err != nil { // (F, 1025, sd)
		return nil, err
	}
	if h, err = permuteC(h, 2, 0, 1); err != nil {
		return nil, err
	}
	if h, err = dfReshape(h, 1, sd, F, sfFreqs); err != nil {
		return nil, err
	}
	m, err := sfConv3(h, s.decOutW, s.decOutB)
	if err != nil {
		return nil, err
	}
	if tr != nil {
		tr.masks = append(tr.masks, m)
	}
	return m, nil
}

// estimate masks sources [inputs][2][N] into [outputs][2][N].
func (s *sfSeparator) estimate(sources [][][]float32, residuals []*tensor.Tensor, emb *tensor.Tensor, tr *sfSepTrace) ([][][]float32, error) {
	I, C := len(sources), len(sources[0])
	N := len(sources[0][0])
	window := sfHann(sfNFFT)
	type spec struct{ re, im []float32 } // frame-major (F, 1025)
	specs := make([]spec, I*C)
	F := 0
	data := []float32{}
	for i := range I {
		for c := range C {
			re, im, frames, bins, err := audio.STFT(sources[i][c], sfNFFT, sfHop, window, false)
			if err != nil {
				return nil, err
			}
			F = frames
			sp := spec{re: make([]float32, frames*bins), im: make([]float32, frames*bins)}
			for k := range bins {
				for t := range frames {
					sp.re[t*bins+k] = re[k*frames+t]
					sp.im[t*bins+k] = im[k*frames+t]
				}
			}
			specs[i*C+c] = sp
			data = append(data, sp.re...)
			data = append(data, sp.im...)
		}
	}
	x, err := tensor.New(data, []int{1, 2 * I * C, F, sfFreqs}, s.dev)
	if err != nil {
		return nil, err
	}
	m, err := s.transform(x, residuals, emb, tr)
	if err != nil {
		return nil, err
	}
	masks, err := kHost(m)
	if err != nil {
		return nil, err
	}
	O := s.outputs
	plane := F * sfFreqs
	out := make([][][]float32, O)
	for o := range O {
		out[o] = make([][]float32, C)
		for c := range C {
			re := make([]float32, plane)
			im := make([]float32, plane)
			for i := range I {
				mr := masks[(o*I*C+i*C+c)*plane:][:plane]
				mi := masks[((O+o)*I*C+i*C+c)*plane:][:plane]
				sp := specs[i*C+c]
				for j := range plane {
					re[j] += mr[j]*sp.re[j] - mi[j]*sp.im[j]
					im[j] += mr[j]*sp.im[j] + mi[j]*sp.re[j]
				}
			}
			wav, err := audio.ISTFTCenter(re, im, F, sfFreqs, sfNFFT, sfHop, N)
			if err != nil {
				return nil, err
			}
			out[o][c] = wav
		}
	}
	return out, nil
}

// residuals are the adapters' outputs for features (F, layers, 1024).
func (s *sfSeparator) residuals(feats *tensor.Tensor) ([]*tensor.Tensor, error) {
	strides := append([]int{1}, s.cfg.Strides...)
	out := make([]*tensor.Tensor, len(s.adapters))
	for i, a := range s.adapters {
		r, err := a.forward(feats, strides[i])
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

// separate is Separator.forward: mix (2, N) → stems (Stems, 2, N).
func (s *sfSeparator) separate(mix [][]float32, feats *tensor.Tensor, passes int, tr *sfSepTrace) ([][][]float32, error) {
	if feats.Dim(1) != s.cfg.FeatureLayers {
		return nil, fmt.Errorf("stem-fission: %d encoder layers, the separator takes %d", feats.Dim(1), s.cfg.FeatureLayers)
	}
	res, err := s.residuals(feats)
	if err != nil {
		return nil, err
	}
	if len(s.passEmb) == 0 {
		return s.estimate([][][]float32{mix}, res, nil, tr)
	}
	O := s.outputs
	est := make([][][]float32, O)
	for o := range O {
		est[o] = make([][]float32, len(mix))
		for c, x := range mix {
			est[o][c] = make([]float32, len(x))
			for i, v := range x {
				est[o][c][i] = v / float32(O)
			}
		}
	}
	for step := range passes {
		emb := s.passEmb[min(step, len(s.passEmb)-1)]
		if est, err = s.estimate(est, res, emb, tr); err != nil {
			return nil, err
		}
		if tr != nil {
			cp := make([][][]float32, len(est))
			for o := range est {
				for _, x := range est[o] {
					cp[o] = append(cp[o], slices.Clone(x))
				}
			}
			tr.passes = append(tr.passes, cp)
		}
		for c, x := range mix {
			for i, v := range x {
				var sum float32
				for o := range O {
					sum += est[o][c][i]
				}
				corr := (v - sum) / float32(O)
				for o := range O {
					est[o][c][i] += corr
				}
			}
		}
	}
	return est[:s.cfg.Stems], nil
}

// ---------------------------------------------------------------------------
// Pipeline

// StemFission is a loaded release model (the release's StemSeparator).
type StemFission struct {
	Release StemFissionRelease
	Stems   []string // returned by Separate, in order
	Passes  int      // refinement passes per chunk (iterative separators)
	Overlap int      // chunks covering each sample

	enc  *sfEncoder
	seps []*sfSeparator
}

// LoadStemFission loads model ("v1-Large", "v1-Small" or
// "dereverb-v1-Large") from the folder holding its checkpoints. stems
// selects the stems (nil: all the model's); quality is "medium", "high",
// "highest" or "" for the model's default.
func LoadStemFission(dir, model string, stems []string, quality string, dev device.Device) (*StemFission, error) {
	rel, ok := StemFissionModels[model]
	if !ok {
		return nil, fmt.Errorf("stem-fission: unknown model %q (v1-Large, v1-Small, dereverb-v1-Large)", model)
	}
	return LoadStemFissionRelease(dir, rel, stems, quality, dev)
}

// LoadStemFissionRelease is LoadStemFission for a release description.
func LoadStemFissionRelease(dir string, rel StemFissionRelease, stems []string, quality string, dev device.Device) (*StemFission, error) {
	if quality == "" {
		quality = rel.DefaultQuality
	}
	q, ok := StemFissionQuality[quality]
	if !ok {
		return nil, fmt.Errorf("stem-fission: unknown quality %q (medium, high, highest)", quality)
	}
	if len(stems) == 0 {
		stems = rel.Stems
	}
	for _, n := range stems {
		if !slices.Contains(rel.Stems, n) {
			return nil, fmt.Errorf("stem-fission: the model separates %v, not %q", rel.Stems, n)
		}
	}
	m := &StemFission{Release: rel, Stems: stems, Passes: q[0], Overlap: q[1]}
	file := func(name string) (string, error) {
		p := filepath.Join(dir, name)
		if _, err := os.Stat(p); err != nil {
			return "", fmt.Errorf("stem-fission: %w", err)
		}
		return p, nil
	}
	p, err := file(rel.EncoderWeights)
	if err != nil {
		return nil, err
	}
	if m.enc, err = loadSFEncoder(p, rel.Encoder, dev); err != nil {
		return nil, err
	}
	for _, sf := range rel.neededSeparators(stems) {
		if p, err = file(sf.File); err != nil {
			return nil, err
		}
		s, err := loadSFSeparator(p, rel.Separator, sf.Stems, dev)
		if err != nil {
			return nil, err
		}
		m.seps = append(m.seps, s)
	}
	return m, nil
}

// names are the separated stems in the order the separators give them.
func (m *StemFission) names() []string {
	var out []string
	for _, s := range m.seps {
		out = append(out, s.names...)
	}
	return out
}

// sfChunkTrace holds one chunk's intermediates (tests only).
type sfChunkTrace struct {
	enc  sfEncTrace
	feat *tensor.Tensor
	seps []sfSepTrace
}

// separateChunk is _separate_chunk: chunk (2, n ≤ 8 s) → (stems, 2, n).
func (m *StemFission) separateChunk(chunk [][]float32, tr *sfChunkTrace) ([][][]float32, error) {
	n := len(chunk[0])
	var et *sfEncTrace
	if tr != nil {
		et = &tr.enc
	}
	feats, err := m.enc.forward(chunk, et)
	if err != nil {
		return nil, err
	}
	reflect := m.Release.ExtendEdges && n > sfChunk/2
	padded := make([][]float32, len(chunk))
	for c, x := range chunk {
		p := make([]float32, sfChunk)
		copy(p, x)
		if reflect {
			for i := n; i < sfChunk; i++ {
				p[i] = x[2*(n-1)-i]
			}
		}
		padded[c] = p
	}
	if tr != nil {
		tr.feat = feats
		tr.seps = make([]sfSepTrace, len(m.seps))
	}
	var out [][][]float32
	for i, s := range m.seps {
		var st *sfSepTrace
		if tr != nil {
			st = &tr.seps[i]
		}
		est, err := s.separate(padded, feats, m.Passes, st)
		if err != nil {
			return nil, err
		}
		for _, e := range est {
			for c := range e {
				e[c] = e[c][:n]
			}
			out = append(out, e)
		}
	}
	return out, nil
}

// sfWindow is _window: a chunk's weights, fading in and out (a tenth of a
// chunk) except at the ends of the song.
func sfWindow(length, overlap int, first, last bool) []float32 {
	fade := 0
	if overlap > 1 {
		fade = sfChunk / 10
	}
	w := make([]float32, length)
	for i := range w {
		w[i] = 1
	}
	if !first {
		copy(w, sfLinspace(0, 1, fade))
	}
	if !last && fade > 0 {
		copy(w[length-fade:], sfLinspace(1, 0, fade))
	}
	return w
}

// StemFissionChunkStarts are the chunk offsets _separate_song uses for a
// song of n samples (after the reflection padding it returns).
func StemFissionChunkStarts(n, overlap int, extend bool) (starts []int, padding int) {
	hop := sfChunk / overlap
	margin := sfChunk - hop
	if extend && n > 2*margin {
		padding = margin
	}
	if extend {
		for s := 0; s < padding+n; s += hop {
			starts = append(starts, s)
		}
		return starts, padding
	}
	last := max(0, n-sfChunk)
	for s := 0; s < last; s += hop {
		starts = append(starts, s)
	}
	return append(starts, last), 0
}

// SeparateSong is _separate_song: mix (2, N) at 44.1 kHz → the separated
// stems (in separator order) of the same shape. progress, if set, is
// called after each chunk.
func (m *StemFission) SeparateSong(mix [][]float32, progress func(done, total int)) ([][][]float32, error) {
	N := len(mix[0])
	starts, pad := StemFissionChunkStarts(N, m.Overlap, m.Release.ExtendEdges)
	M := N + 2*pad
	padded := make([][]float32, len(mix))
	for c, x := range mix {
		p := make([]float32, M)
		for i := range p {
			j := i - pad
			if j < 0 {
				j = -j
			} else if j >= N {
				j = 2*(N-1) - j
			}
			p[i] = x[j]
		}
		padded[c] = p
	}
	K := len(m.names())
	total := make([][][]float32, K)
	for k := range total {
		total[k] = make([][]float32, len(mix))
		for c := range total[k] {
			total[k][c] = make([]float32, M)
		}
	}
	weight := make([]float32, M)
	chunk := make([][]float32, len(mix))
	for ci, s := range starts {
		e := min(s+sfChunk, M)
		w := sfWindow(e-s, m.Overlap, s == 0, e == M)
		for c := range mix {
			chunk[c] = padded[c][s:e]
		}
		est, err := m.separateChunk(chunk, nil)
		if err != nil {
			return nil, err
		}
		for k := range K {
			for c := range mix {
				t := total[k][c][s:e]
				for i, v := range est[k][c] {
					t[i] += w[i] * v
				}
			}
		}
		for i, v := range w {
			weight[s+i] += v
		}
		if progress != nil {
			progress(ci+1, len(starts))
		}
	}
	for k := range K {
		for c := range mix {
			t := total[k][c]
			for i := range t {
				t[i] /= weight[i]
			}
			total[k][c] = t[pad : pad+N]
		}
	}
	return total, nil
}

// sfResample is the pipeline's resampler (Kaiser-windowed sinc, 64 zero
// crossings, rolloff 0.95).
func sfResample(x []float32, from, to int) ([]float32, error) {
	return audio.ResampleSincKaiser(x, from, to, 64, 0.95, 14.77)
}

// Separate is StemSeparator.separate: chans (1 or 2, N) at rate → m.Stems
// in order, each (2, N) at rate. Mono is treated as two equal channels.
func (m *StemFission) Separate(chans [][]float32, rate int, progress func(done, total int)) ([][][]float32, error) {
	if len(chans) == 1 {
		chans = [][]float32{chans[0], chans[0]}
	}
	if len(chans) != sfChannels || len(chans[0]) == 0 || len(chans[1]) != len(chans[0]) {
		return nil, fmt.Errorf("stem-fission: expected a mono or stereo waveform")
	}
	N := len(chans[0])
	in := chans
	var err error
	if rate != sfRate {
		in = make([][]float32, len(chans))
		for c, x := range chans {
			if in[c], err = sfResample(x, rate, sfRate); err != nil {
				return nil, err
			}
		}
	}
	est, err := m.SeparateSong(in, progress)
	if err != nil {
		return nil, err
	}
	names := m.names()
	byName := map[string][][]float32{}
	for k, n := range names {
		for c, x := range est[k] {
			if rate != sfRate {
				if x, err = sfResample(x, sfRate, rate); err != nil {
					return nil, err
				}
			}
			y := make([]float32, N)
			copy(y, x)
			est[k][c] = y
		}
		byName[n] = est[k]
	}
	if r := m.Release.Residual; slices.Contains(m.Stems, r) {
		res := make([][]float32, len(chans))
		for c, x := range chans {
			res[c] = make([]float32, N)
			for i, v := range x {
				var s float32
				for _, n := range names {
					s += byName[n][c][i]
				}
				res[c][i] = v - s
			}
		}
		byName[r] = res
	}
	out := make([][][]float32, len(m.Stems))
	for i, n := range m.Stems {
		out[i] = byName[n]
	}
	return out, nil
}
