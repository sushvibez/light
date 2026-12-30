package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Direct3D-V3 (wushuang98/Direct3D-V3, -V3-1.1; DreamTechAI/Direct3D-V3):
// latent-free diffusion of SDF voxels. Each stage (512³, 1024³, 1536³) is
// one SparseDiT that predicts the clean SDF of patch³ voxel patches near a
// coarse mesh's surface from noisy ones (direct3d/models/sparse_dit.py):
//
//	x_embedder      one token per patch: Linear(patch³ → hidden)
//	t_embedder      sin | cos timestep features (t · time_factor), MLP
//	blocks          U-ViT: blocks past depth / 2 concatenate the matching
//	                early block's output (skip_linear, skip_norm); each is
//	                adaLN-modulated self attention, plain cross attention
//	                to the DINOv3 tokens, adaLN-modulated GELU MLP
//	self attention  per-head RMS-normalised q / k after 3-D rotary embedding
//	                of the patch coordinates; half the heads attend inside
//	                window_size³ windows of patches, the other half inside
//	                windows shifted by shift_window
//	decoder         PixelAttentionDecoder: per voxel channels
//	                (decoder_hidden_size), blocks modulated per voxel from the
//	                patch token, a compact per-patch token attending over the
//	                same windows, a per-voxel MLP, a final Linear → SDF
//
// The SDF is clamped to [−1, 1].

// Direct3DArgs are SparseDiT's constructor arguments (a stage config's
// "denoiser").
type Direct3DArgs struct {
	InChannels        int     `json:"in_channels"`
	HiddenSize        int     `json:"hidden_size"`
	ContextDim        int     `json:"context_dim"`
	Depth             int     `json:"depth"`
	NumHeads          int     `json:"num_heads"`
	PatchSize         int     `json:"patch_size"`
	DecoderHiddenSize int     `json:"decoder_hidden_size"`
	NumDecoderBlocks  int     `json:"num_decoder_blocks"`
	WindowSize        int     `json:"window_size"`
	ShiftWindow       int     `json:"shift_window"`
	TimeFactor        float64 `json:"time_factor"`
	QKNorm            bool    `json:"qk_norm"`
	QKVBias           bool    `json:"qkv_bias"`
	CamChannels       int     `json:"cam_channels"`
}

// Direct3DConfig is one stage's config.json.
type Direct3DConfig struct {
	Resolution  int          `json:"resolution"`
	MCThreshold float64      `json:"mc_threshold"`
	ImageSize   int          `json:"image_size"`
	Denoiser    Direct3DArgs `json:"denoiser"`
	Sampling    struct {
		ClampRange    [2]float64 `json:"clamp_range"`
		Steps         int        `json:"steps"`
		GuidanceScale float64    `json:"guidance_scale"`
		CFGInterval   [2]float64 `json:"cfg_interval"`
	} `json:"sampling"`
}

// LoadDirect3DConfig reads <dir>/config.json.
func LoadDirect3DConfig(dir string) (*Direct3DConfig, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	c := &Direct3DConfig{}
	c.Sampling.ClampRange = [2]float64{-1, 1}
	if err := json.Unmarshal(raw, c); err != nil {
		return nil, fmt.Errorf("direct3d config %s: %w", dir, err)
	}
	return c, nil
}

type d3dAttn struct {
	Q, K, V, Out *nn.Linear
	QNorm, KNorm *tensor.Tensor // (head dim,), nil without qk_norm
}

type d3dMLP struct{ FC1, FC2 *nn.Linear } // Linear, exact GELU, Linear

func (f d3dMLP) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.lin(f.FC2, o.un(ops.GeluErf, o.lin(f.FC1, x)))
}

type d3dBlock struct {
	Norm1, Norm2, Norm3 idolNorm
	Self, Cross         d3dAttn
	SkipNorm            idolNorm
	SkipLin             *nn.Linear // nil for the first depth / 2 + 1 blocks
	MLP                 d3dMLP
	AdaLN               *nn.Linear // after SiLU, 6 · hidden
}

type d3dPixelBlock struct {
	Norm1, Norm2 idolNorm
	Compact      *nn.Linear // patch³ · C → hidden
	Uncompact    *nn.Linear // hidden → patch³ · C
	Self         d3dAttn
	MLP          d3dMLP
	AdaLN        *nn.Linear // after SiLU, patch³ · 6 · C
}

// Direct3DDiT is one stage's SparseDiT.
type Direct3DDiT struct {
	Args   Direct3DArgs
	XEmbed *nn.Linear
	T1, T2 *nn.Linear // t_embedder.mlp: Linear, GELU, Linear
	Blocks []*d3dBlock
	DecIn  *nn.Linear // decoder.input_proj
	Dec    []*d3dPixelBlock
	DecOut *nn.Linear // decoder.final_layer.linear (after a plain LayerNorm)
	dev    device.Device
	ones   map[int][2]*tensor.Tensor
	// Chunk bounds the rows of a per-token MLP / decoder step at once
	// (default 32768 tokens, 4096 decoder patches).
	Chunk, DecChunk int
}

// LoadDirect3DDiT loads <dir>/model.safetensors with <dir>/config.json's
// denoiser arguments.
func LoadDirect3DDiT(dir string, dev device.Device) (*Direct3DDiT, *Direct3DConfig, error) {
	cfg, err := LoadDirect3DConfig(dir)
	if err != nil {
		return nil, nil, err
	}
	m, err := LoadDirect3DDiTFile(filepath.Join(dir, "model.safetensors"), cfg.Denoiser, dev)
	return m, cfg, err
}

// LoadDirect3DDiTFile loads a SparseDiT state dict (load_denoiser's names).
func LoadDirect3DDiTFile(path string, a Direct3DArgs, dev device.Device) (*Direct3DDiT, error) {
	if a.CamChannels != 0 {
		return nil, fmt.Errorf("direct3d: the camera head (cam_channels %d) is not supported", a.CamChannels)
	}
	if a.InChannels != 1 {
		return nil, fmt.Errorf("direct3d: in_channels %d (want 1: the geometry stages)", a.InChannels)
	}
	if a.NumHeads%2 != 0 || a.HiddenSize%a.NumHeads != 0 {
		return nil, fmt.Errorf("direct3d: %d heads for hidden size %d", a.NumHeads, a.HiddenSize)
	}
	l, err := newIdolLoader(path)
	if err != nil {
		return nil, err
	}
	l.dev = dev
	attn := func(p string) d3dAttn {
		at := d3dAttn{Q: l.linear(p + ".to_q"), K: l.linear(p + ".to_k"), V: l.linear(p + ".to_v"), Out: l.linear(p + ".out_proj")}
		if a.QKNorm {
			at.QNorm, at.KNorm = l.param(p+".q_norm.weight"), l.param(p+".k_norm.weight")
		}
		return at
	}
	norm := func(p string) idolNorm {
		return idolNorm{W: l.param(p + ".weight"), B: l.param(p + ".bias"), Eps: 1e-6}
	}
	m := &Direct3DDiT{Args: a, dev: dev, ones: map[int][2]*tensor.Tensor{},
		XEmbed: l.linear("x_embedder"), T1: l.linear("t_embedder.mlp.0"), T2: l.linear("t_embedder.mlp.2"),
		DecIn: l.linear("decoder.input_proj"), DecOut: l.linear("decoder.final_layer.linear")}
	for i := range a.Depth {
		p := fmt.Sprintf("blocks.%d", i)
		b := &d3dBlock{Norm1: norm(p + ".norm1"), Norm2: norm(p + ".norm2"), Norm3: norm(p + ".norm3"),
			Self: attn(p + ".attn1"), Cross: attn(p + ".attn2"),
			MLP: d3dMLP{l.linear(p + ".mlp.fc1"), l.linear(p + ".mlp.fc2")}, AdaLN: l.linear(p + ".adaLN_modulation.1")}
		if i > a.Depth/2 {
			b.SkipNorm, b.SkipLin = norm(p+".skip_norm"), l.linear(p+".skip_linear")
		}
		m.Blocks = append(m.Blocks, b)
	}
	for i := range a.NumDecoderBlocks {
		p := fmt.Sprintf("decoder.res_blocks.%d", i)
		m.Dec = append(m.Dec, &d3dPixelBlock{Norm1: norm(p + ".norm1"), Norm2: norm(p + ".norm2"),
			Compact: l.linear(p + ".compact_proj"), Uncompact: l.linear(p + ".compact_unproj"),
			Self: attn(p + ".attn1"), MLP: d3dMLP{l.linear(p + ".mlp.fc1"), l.linear(p + ".mlp.fc2")},
			AdaLN: l.linear(p + ".adaLN_modulation.1")})
	}
	if l.err != nil {
		return nil, fmt.Errorf("direct3d: %w", l.err)
	}
	return m, nil
}

// plainNorm is a LayerNorm without affine parameters at width C.
func (m *Direct3DDiT) plainNorm(o *iop, x *tensor.Tensor, eps float64) *tensor.Tensor {
	C := x.Dim(-1)
	w, ok := m.ones[C]
	if !ok {
		one := o.do(func() (*tensor.Tensor, error) { return tensor.Ones(dtype.F32, []int{C}, m.dev) })
		zero := o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{C}, m.dev) })
		w = [2]*tensor.Tensor{one, zero}
		m.ones[C] = w
	}
	return o.ln(x, w[0], w[1], eps)
}

func d3dLN(o *iop, n idolNorm, x *tensor.Tensor) *tensor.Tensor { return o.ln(x, n.W, n.B, n.Eps) }

// Direct3DWindows is calc_window_partition for one shift: tokens grouped by
// window (window key b·W0 + wx·W1 + wy·W2 + wz of the shifted coordinates).
type Direct3DWindows struct {
	Fwd, Bwd *tensor.Tensor // I64 on the device: window order, and back
	Lens     []int          // tokens per non-empty window, in key order
}

// Direct3DPartition computes the windows of patch coordinates for one shift.
func Direct3DPartition(coords [][3]int32, window, shift int, dev device.Device) (*Direct3DWindows, error) {
	N := len(coords)
	var mx [3]int
	for _, c := range coords {
		for a := range 3 {
			mx[a] = max(mx[a], int(c[a])+shift)
		}
	}
	var nw [3]int
	for a := range 3 {
		nw[a] = (mx[a] + 1 + window - 1) / window
	}
	key := make([]int64, N)
	for i, c := range coords {
		w := [3]int64{}
		for a := range 3 {
			w[a] = int64((int(c[a]) + shift) / window)
		}
		key[i] = (w[0]*int64(nw[1])+w[1])*int64(nw[2]) + w[2]
	}
	fwd := make([]int64, N)
	for i := range fwd {
		fwd[i] = int64(i)
	}
	slices.SortStableFunc(fwd, func(a, b int64) int {
		switch {
		case key[a] < key[b]:
			return -1
		case key[a] > key[b]:
			return 1
		}
		return 0
	})
	bwd := make([]int64, N)
	for i, f := range fwd {
		bwd[f] = int64(i)
	}
	var lens []int
	for i := 0; i < N; {
		j := i
		for j < N && key[fwd[j]] == key[fwd[i]] {
			j++
		}
		lens = append(lens, j-i)
		i = j
	}
	ft, err := tensor.New(fwd, []int{N}, dev)
	if err != nil {
		return nil, err
	}
	bt, err := tensor.New(bwd, []int{N}, dev)
	if err != nil {
		return nil, err
	}
	return &Direct3DWindows{Fwd: ft, Bwd: bt, Lens: lens}, nil
}

// Direct3DGrid holds what every block of one forward shares for a patch set.
type Direct3DGrid struct {
	Coords     [][3]int32
	Rope       trellis2Rope
	Win0, Win1 *Direct3DWindows
}

// NewGrid builds the rotary table and both window partitions of coords.
func (m *Direct3DDiT) NewGrid(coords [][3]int32) (*Direct3DGrid, error) {
	D := m.Args.HiddenSize / m.Args.NumHeads
	rope, err := trellis2RopeTables(coords, D, [2]float64{1, 10000}, m.dev)
	if err != nil {
		return nil, err
	}
	w0, err := Direct3DPartition(coords, m.Args.WindowSize, 0, m.dev)
	if err != nil {
		return nil, err
	}
	w1, err := Direct3DPartition(coords, m.Args.WindowSize, m.Args.ShiftWindow, m.dev)
	if err != nil {
		return nil, err
	}
	return &Direct3DGrid{Coords: coords, Rope: rope, Win0: w0, Win1: w1}, nil
}

// windowAttend runs attention inside each window for q, k, v (N, h, D).
func windowAttend(o *iop, q, k, v *tensor.Tensor, w *Direct3DWindows) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	N, h, D := q.Dim(0), q.Dim(1), q.Dim(2)
	qs, ks, vs := o.gather(q, w.Fwd), o.gather(k, w.Fwd), o.gather(v, w.Fwd)
	parts := make([]*tensor.Tensor, 0, len(w.Lens))
	start := 0
	for _, n := range w.Lens {
		sl := func(t *tensor.Tensor) *tensor.Tensor {
			return o.perm(o.reshape(o.narrow(t, 0, start, n), 1, n, h, D), 0, 2, 1, 3)
		}
		a := o.do(func() (*tensor.Tensor, error) { return nn.SDPA(sl(qs), sl(ks), sl(vs), nil) })
		parts = append(parts, o.reshape(o.perm(a, 0, 2, 1, 3), n, h, D))
		start += n
	}
	var out *tensor.Tensor
	if len(parts) == 1 {
		out = parts[0]
	} else {
		out = o.cat(0, parts...)
	}
	_ = N
	return o.gather(out, w.Bwd)
}

// selfAttn is sparse_atten.Attention: q, k, v, rotary embedding, q / k RMS
// norm, half the heads in the plain windows and half in the shifted ones.
func (m *Direct3DDiT) selfAttn(o *iop, a d3dAttn, x *tensor.Tensor, g *Direct3DGrid) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	N := x.Dim(0)
	H := m.Args.NumHeads
	D := x.Dim(1) / H
	q := o.reshape(o.lin(a.Q, x), 1, N, H, D)
	k := o.reshape(o.lin(a.K, x), 1, N, H, D)
	v := o.reshape(o.lin(a.V, x), N, H, D)
	q, k = g.Rope.rotate(o, q), g.Rope.rotate(o, k)
	if a.QNorm != nil {
		q = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(q, a.QNorm, 1e-6) })
		k = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(k, a.KNorm, 1e-6) })
	}
	q, k = o.reshape(q, N, H, D), o.reshape(k, N, H, D)
	hh := H / 2
	half := func(t *tensor.Tensor, i int) *tensor.Tensor { return o.narrowC(t, 1, i*hh, hh) }
	x0 := windowAttend(o, half(q, 0), half(k, 0), half(v, 0), g.Win0)
	x1 := windowAttend(o, half(q, 1), half(k, 1), half(v, 1), g.Win1)
	return o.lin(a.Out, o.reshape(o.cat(1, x0, x1), N, H*D))
}

// crossAttn is sparse_atten.CrossAttention for one sample: x (N, C)
// attends to ctx (S, Cc).
func (m *Direct3DDiT) crossAttn(o *iop, a d3dAttn, x, kc, vc *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	N := x.Dim(0)
	H := m.Args.NumHeads
	D := x.Dim(1) / H
	q := o.reshape(o.lin(a.Q, x), N, H, D)
	if a.QNorm != nil {
		q = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(q, a.QNorm, 1e-6) })
	}
	at := o.do(func() (*tensor.Tensor, error) {
		return nn.SDPA(o.perm(o.reshape(q, 1, N, H, D), 0, 2, 1, 3), kc, vc, nil)
	})
	return o.lin(a.Out, o.reshape(o.perm(at, 0, 2, 1, 3), N, H*D))
}

// crossKV returns a block's cross-attention keys and values (1, H, S, D)
// for the context ctx (S, Cc).
func (m *Direct3DDiT) crossKV(o *iop, a d3dAttn, ctx *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	S := ctx.Dim(0)
	H := m.Args.NumHeads
	D := m.Args.HiddenSize / H
	k := o.reshape(o.lin(a.K, ctx), S, H, D)
	if a.KNorm != nil {
		k = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(k, a.KNorm, 1e-6) })
	}
	v := o.reshape(o.lin(a.V, ctx), S, H, D)
	hm := func(t *tensor.Tensor) *tensor.Tensor { return o.perm(o.reshape(t, 1, S, H, D), 0, 2, 1, 3) }
	return hm(k), hm(v)
}

// rows applies f to row chunks of x (N, ...) and concatenates.
func (m *Direct3DDiT) rows(o *iop, x *tensor.Tensor, chunk int, f func(lo, n int, x *tensor.Tensor) *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	N := x.Dim(0)
	if N <= chunk {
		return f(0, N, x)
	}
	var parts []*tensor.Tensor
	for s := 0; s < N; s += chunk {
		n := min(chunk, N-s)
		parts = append(parts, f(s, n, o.narrowC(x, 0, s, n)))
	}
	return o.cat(0, parts...)
}

// timeEmbed is TimestepEmbedder: [sin | cos](t · time_factor · f_i), f_i =
// exp(−ln(10⁴) · i / (hidden / 2)), then the MLP. Returns (1, hidden).
func (m *Direct3DDiT) timeEmbed(o *iop, t float32) *tensor.Tensor {
	C := m.Args.HiddenSize
	half := C / 2
	tt := t * float32(m.Args.TimeFactor)
	v := make([]float32, 2*half)
	for i := range half {
		e := float32(-math.Log(10000)) * float32(i) / float32(half)
		a := float64(tt * float32(math.Exp(float64(e))))
		v[i] = float32(math.Sin(a))
		v[half+i] = float32(math.Cos(a))
	}
	freq := o.do(func() (*tensor.Tensor, error) { return tensor.New(v, []int{1, 2 * half}, m.dev) })
	return o.lin(m.T2, o.un(ops.GeluErf, o.lin(m.T1, freq)))
}

// Direct3DContext is the cross attention's keys and values of every block
// for one image condition.
type Direct3DContext struct {
	k, v [][2]*tensor.Tensor
}

// Context projects the image tokens cond (1, S, context_dim) or (S,
// context_dim) for every block.
func (m *Direct3DDiT) Context(cond *tensor.Tensor) (*Direct3DContext, error) {
	o := &iop{}
	if cond.Rank() == 3 {
		cond = o.reshape(cond, cond.Dim(1), cond.Dim(2))
	}
	c := &Direct3DContext{}
	for _, b := range m.Blocks {
		k, v := m.crossKV(o, b.Cross, cond)
		c.k = append(c.k, [2]*tensor.Tensor{k, v})
	}
	return c, o.err
}

// Forward returns the clamped SDF (N, patch³) for noisy patches x (N,
// patch³) at flow time t (0 noise, 1 clean) under the image context.
func (m *Direct3DDiT) Forward(g *Direct3DGrid, x *tensor.Tensor, t float32, ctx *Direct3DContext) (*tensor.Tensor, error) {
	o := &iop{}
	a := m.Args
	N := x.Dim(0)
	C := a.HiddenSize
	chunk := m.Chunk
	if chunk <= 0 {
		chunk = 32768
	}
	temb := m.timeEmbed(o, t)
	silu := o.un(ops.SiLU, temb)
	s := o.lin(m.XEmbed, x)
	var skips []*tensor.Tensor
	for li, b := range m.Blocks {
		if b.SkipLin != nil {
			sk := skips[len(skips)-1]
			skips = skips[:len(skips)-1]
			s = d3dLN(o, b.SkipNorm, o.lin(b.SkipLin, o.cat(1, sk, s)))
		}
		mod := o.lin(b.AdaLN, silu) // (1, 6C)
		ch := make([]*tensor.Tensor, 6)
		for i := range ch {
			ch[i] = o.narrowC(mod, 1, i*C, C)
		}
		h := idolModulate(o, d3dLN(o, b.Norm1, s), ch[0], ch[1])
		s = o.add(s, o.mul(m.selfAttn(o, b.Self, h, g), ch[2]))
		s = o.add(s, m.crossAttn(o, b.Cross, d3dLN(o, b.Norm2, s), ctx.k[li][0], ctx.k[li][1]))
		s = m.rows(o, s, chunk, func(_, _ int, xs *tensor.Tensor) *tensor.Tensor {
			hm := idolModulate(o, d3dLN(o, b.Norm3, xs), ch[3], ch[4])
			return o.add(xs, o.mul(b.MLP.forward(o, hm), ch[5]))
		})
		if li < a.Depth/2 {
			skips = append(skips, s)
		}
	}
	P3 := a.PatchSize * a.PatchSize * a.PatchSize
	Cd := a.DecoderHiddenSize
	dchunk := m.DecChunk
	if dchunk <= 0 {
		dchunk = 4096
	}
	y := o.lin(m.DecIn, o.reshape(x, N, P3, 1)) // (N, P3, Cd)
	for _, b := range m.Dec {
		mods := func(lo, n int) []*tensor.Tensor {
			mm := o.reshape(o.lin(b.AdaLN, o.un(ops.SiLU, o.narrowC(s, 0, lo, n))), n, P3, 6, Cd)
			out := make([]*tensor.Tensor, 6)
			for i := range out {
				out[i] = o.reshape(o.narrow(mm, 2, i, 1), n, P3, Cd)
			}
			return out
		}
		compact := m.rows(o, y, dchunk, func(lo, n int, ys *tensor.Tensor) *tensor.Tensor {
			md := mods(lo, n)
			h := idolModulate(o, d3dLN(o, b.Norm1, ys), md[0], md[1])
			return o.lin(b.Compact, o.reshape(h, n, P3*Cd))
		})
		att := m.selfAttn(o, b.Self, compact, g)
		y = m.rows(o, y, dchunk, func(lo, n int, ys *tensor.Tensor) *tensor.Tensor {
			md := mods(lo, n)
			un := o.reshape(o.lin(b.Uncompact, o.narrowC(att, 0, lo, n)), n, P3, Cd)
			r := o.add(ys, o.mul(md[2], un))
			h := idolModulate(o, d3dLN(o, b.Norm2, r), md[3], md[4])
			return o.add(r, o.mul(md[5], b.MLP.forward(o, h)))
		})
	}
	out := o.lin(m.DecOut, m.plainNorm(o, y, 1e-6)) // (N, P3, 1)
	out = o.reshape(out, N, P3)
	out = o.do(func() (*tensor.Tensor, error) { return ops.Clamp(out, -1, 1) })
	return out, o.err
}

// Direct3DSampling is a stage's sampling settings (sample_x0).
type Direct3DSampling struct {
	Steps         int
	GuidanceScale float64
	CFGInterval   [2]float64
	ClampRange    [2]float64
	TimeShift     float64 // 0 or 1: none
}

// Sampling returns the config's sampling settings.
func (c *Direct3DConfig) SamplingOptions() Direct3DSampling {
	s := c.Sampling
	return Direct3DSampling{Steps: s.Steps, GuidanceScale: s.GuidanceScale, CFGInterval: s.CFGInterval, ClampRange: s.ClampRange}
}

// Direct3DTimes is _flow_timesteps: steps + 1 times from 0 (noise) to 1
// (clean), shifted by time_shift.
func Direct3DTimes(steps int, shift float64) []float32 {
	t := make([]float32, steps+1)
	step := float32(1) / float32(steps) // torch.linspace(0, 1, steps + 1) in F32
	for i := range t {
		if i < len(t)/2 {
			t[i] = step * float32(i)
		} else {
			t[i] = 1 - step*float32(steps-i)
		}
	}
	if shift == 0 || shift == 1 {
		return t
	}
	f := float32(1 / shift)
	for i := range t {
		t[i] = f * t[i] / (1 + (f-1)*t[i])
	}
	t[steps] = 1
	return t
}

// Direct3DSample is sample_x0 for SDF patches: from the initial noise
// noise(0), each step predicts the clean SDF (with classifier-free guidance
// pred = null + w·(pred − null) inside the guidance interval, the
// unconditional context uncond), clamps it and re-noises it to the next
// time with noise(i + 1): x = x̂·t' + (1 − t')·ε (the last step's draw has
// weight 0, as the release still draws it). noise(i) returns N · patch³
// values. step, when set, is called after each step. Returns (N, patch³).
func Direct3DSample(m *Direct3DDiT, g *Direct3DGrid, cond, uncond *Direct3DContext, noise func(i int) ([]float32, error),
	s Direct3DSampling, step func(i, n int)) (*tensor.Tensor, error) {
	N := len(g.Coords)
	P := m.Args.PatchSize
	shape := []int{N, P * P * P}
	eps, err := noise(0)
	if err != nil {
		return nil, err
	}
	x, err := tensor.New(eps, shape, m.dev)
	if err != nil {
		return nil, err
	}
	times := Direct3DTimes(s.Steps, s.TimeShift)
	lo, hi := s.CFGInterval[0], s.CFGInterval[1]
	for i := range s.Steps {
		t := times[i]
		pred, err := m.Forward(g, x, t, cond)
		if err != nil {
			return nil, err
		}
		guided := float64(t) < hi && (lo == 0 || float64(t) > lo)
		// Outside the interval the release uses scale 1, null + (pred − null),
		// which is pred up to rounding: the unconditional pass is skipped.
		if s.GuidanceScale > 1 && guided && uncond != nil {
			null, err := m.Forward(g, x, t, uncond)
			if err != nil {
				return nil, err
			}
			o := &iop{}
			pred = o.add(null, o.affine(o.sub(pred, null), s.GuidanceScale, 0))
			if o.err != nil {
				return nil, o.err
			}
		}
		if x, err = ops.Clamp(pred, s.ClampRange[0], s.ClampRange[1]); err != nil {
			return nil, err
		}
		tn := times[i+1]
		if eps, err = noise(i + 1); err != nil {
			return nil, err
		}
		if tn != 1 {
			e, err := tensor.New(eps, shape, m.dev)
			if err != nil {
				return nil, err
			}
			o := &iop{}
			x = o.add(o.affine(x, float64(tn), 0), o.affine(e, float64(1-tn), 0))
			if o.err != nil {
				return nil, o.err
			}
		}
		if step != nil {
			step(i, s.Steps)
		}
	}
	return x, nil
}
