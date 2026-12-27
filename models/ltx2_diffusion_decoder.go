package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// LTX2DiffusionDecoderConfig is diffusers' LTX2VideoDiffusionDecoderModel
// config (LTX-2.5's diffusion_decoder/).
type LTX2DiffusionDecoderConfig struct {
	OutChannels       int      `json:"out_channels"`
	LatentChannels    int      `json:"latent_channels"`
	PatchSize         int      `json:"patch_size"`
	ScalingFactor     float64  `json:"scaling_factor"`
	HeadDim           int      `json:"decoder_head_dim"`
	StageChannels     []int    `json:"decoder_stage_channels"`
	StageDepths       []int    `json:"decoder_stage_depths"`
	StageKernels      [][3]int `json:"decoder_stage_kernels"`
	UpsampleStrides   [][3]int `json:"decoder_upsample_strides"`
	ChannelReductions []int    `json:"decoder_upsample_channel_reductions"`
	Stage5Kernel      [3]int   `json:"decoder_stage5_kernel"`
	TEmbDim           int      `json:"decoder_t_emb_dim"`
	TimestepScale     float64  `json:"decoder_timestep_scale_multiplier"`
	OutputType        string   `json:"decoder_model_output_type"`
	Steps             int      `json:"decoder_num_inference_steps"`
	SpatialRatio      int      `json:"spatial_compression_ratio"`
	TemporalRatio     int      `json:"temporal_compression_ratio"`
}

// ltx2NABlock is LTX2VideoVaeNABlock (pre-norm neighbourhood attention +
// SwiGLU) and, with Ctx set, LTX2VideoVaeDiffusionNABlock (the latent
// context added first, AdaLN scale / shift from the shared modulation plus
// its own table, ungated residuals).
type ltx2NABlock struct {
	Norm1, Norm2   *tensor.Tensor
	Q, K, V, Out   *nn.Linear
	NormQ, NormK   *tensor.Tensor
	Up, Gate, Down *nn.Linear
	Ctx            *nn.Linear
	Table          []float32 // (7, C)
	kernel         [3]int
}

// ltx2Shuffle is LTX2VideoVaePixelShuffleUpsampler: a linear to
// stride·C/reduction channels and a channels-last pixel shuffle. Proj's
// output rows are reordered at load to (st, sh, sw, c), so the shuffle is
// one rank-6 permute.
type ltx2Shuffle struct {
	Proj   *nn.Linear
	stride [3]int
	out    int
}

// LTX2DiffusionDecoder is LTX-2.5's diffusion video decoder
// (LTX2VideoDiffusionDecoderModel): it decodes denormalised video latents
// (the same latent space as the convolutional VAE) by building a context
// volume with four neighbourhood-attention stages and pixel-shuffle
// upsamplers, then denoising patchified pixels conditioned on it (AdaLN
// from the timestep, x0 prediction; LTX-2.5 runs one step, more steps take
// reverse Euler updates). Batch 1, untiled; activations F32.
type LTX2DiffusionDecoder struct {
	Cfg          LTX2DiffusionDecoderConfig
	ConvIn       *nn.Linear
	Stages       [][]*ltx2NABlock
	Ups          []*ltx2Shuffle
	ConvInXT     *nn.Linear // columns reordered to (c, h, w) patches
	ConvOut      *nn.Linear // rows reordered to (c, h, w) patches
	Diff         []*ltx2NABlock
	NormOut      *tensor.Tensor
	LatentsMean  []float32
	LatentsStd   []float32
	tLin1, tLin2 [2][]float32 // timestep MLP weight, bias
	adaW, adaB   []float32
	ropeKey      string
	// Tiling, when set, makes Decode tile latents larger than one tile
	// (DecodeTiled).
	Tiling           *LTX2DecodeTiling
	ropeCos, ropeSin *tensor.Tensor
	dev              device.Device
}

// LoadLTX2DiffusionDecoder loads a diffusion_decoder folder (config.json +
// safetensors, diffusers' names).
func LoadLTX2DiffusionDecoder(dir string, dev device.Device) (*LTX2DiffusionDecoder, error) {
	cfg := LTX2DiffusionDecoderConfig{OutChannels: 3, LatentChannels: 128, PatchSize: 4, ScalingFactor: 1, HeadDim: 64,
		StageChannels: []int{2048, 1024, 512, 512, 256}, StageDepths: []int{4, 6, 4, 2, 8},
		StageKernels:    [][3]int{{3, 7, 7}, {3, 7, 7}, {3, 5, 5}, {3, 5, 5}},
		UpsampleStrides: [][3]int{{1, 2, 2}, {2, 1, 1}, {2, 2, 2}, {2, 2, 2}}, ChannelReductions: []int{2, 2, 1, 2},
		Stage5Kernel: [3]int{11, 11, 11}, TEmbDim: 384, TimestepScale: 1000, OutputType: "x0", Steps: 1,
		SpatialRatio: 32, TemporalRatio: 8}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("ltx2 diffusion decoder config: %w", err)
	}
	nst := len(cfg.UpsampleStrides)
	switch {
	case len(cfg.StageChannels) != nst+1 || len(cfg.StageDepths) != nst+1 || len(cfg.StageKernels) != nst ||
		len(cfg.ChannelReductions) != nst:
		return nil, fmt.Errorf("ltx2 diffusion decoder: %d upsamples with %d widths, %d depths, %d kernels, %d reductions",
			nst, len(cfg.StageChannels), len(cfg.StageDepths), len(cfg.StageKernels), len(cfg.ChannelReductions))
	case cfg.OutputType != "x0" && cfg.OutputType != "v":
		return nil, fmt.Errorf("ltx2 diffusion decoder: output type %q", cfg.OutputType)
	case cfg.HeadDim%8 != 0:
		return nil, fmt.Errorf("ltx2 diffusion decoder: head dim %d is not a multiple of 8", cfg.HeadDim)
	}
	for i, r := range cfg.ChannelReductions {
		if cfg.StageChannels[i+1] != cfg.StageChannels[i]/r || cfg.StageChannels[i]%cfg.HeadDim != 0 {
			return nil, fmt.Errorf("ltx2 diffusion decoder: stage widths %v, reductions %v, head dim %d", cfg.StageChannels,
				cfg.ChannelReductions, cfg.HeadDim)
		}
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	get := func(name string) ([]float32, []int, error) {
		t, ok := hf[name]
		if !ok {
			return nil, nil, fmt.Errorf("ltx2 diffusion decoder: missing %s", name)
		}
		c, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return nil, nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, nil, err
		}
		return append([]float32(nil), tensor.MustSlice[float32](c)...), c.Shape().Dims(), nil
	}
	d := &LTX2DiffusionDecoder{Cfg: cfg, dev: dev}
	var lerr error
	vec := func(name string) *tensor.Tensor {
		if lerr != nil {
			return nil
		}
		v, sh, err := get(name)
		if err != nil {
			lerr = err
			return nil
		}
		t, err := tensor.New(v, sh, dev)
		if err != nil {
			lerr = err
		}
		return t
	}
	// lin builds a Linear from name.weight / name.bias; perm, when set,
	// maps a new output row (rows) or input column (!rows) to the stored one.
	lin := func(name string, bias bool, perm []int, rows bool) *nn.Linear {
		if lerr != nil {
			return nil
		}
		w, sh, err := get(name + ".weight")
		if err != nil {
			lerr = err
			return nil
		}
		out, in := sh[0], sh[1]
		var b []float32
		if bias {
			if b, _, err = get(name + ".bias"); err != nil {
				lerr = err
				return nil
			}
		}
		if perm != nil {
			w2 := make([]float32, len(w))
			if rows {
				for o, src := range perm {
					copy(w2[o*in:(o+1)*in], w[src*in:(src+1)*in])
				}
				if b != nil {
					b2 := make([]float32, len(b))
					for o, src := range perm {
						b2[o] = b[src]
					}
					b = b2
				}
			} else {
				for o := range out {
					for i, src := range perm {
						w2[o*in+i] = w[o*in+src]
					}
				}
			}
			w = w2
		}
		l, err := nn.NewLinearEmpty(in, out, false, dtype.F32, dev)
		if err != nil {
			lerr = err
			return nil
		}
		wt, err := tensor.New(w, []int{out, in}, dev)
		if err != nil {
			lerr = err
			return nil
		}
		if lerr = l.SetWeight(wt); lerr != nil {
			return nil
		}
		if b != nil {
			if l.B, err = tensor.New(b, []int{out}, dev); err != nil {
				lerr = err
			}
		}
		return l
	}
	block := func(p string, kernel [3]int, diff bool) *ltx2NABlock {
		b := &ltx2NABlock{kernel: kernel,
			Norm1: vec(p + "norm1.weight"), Norm2: vec(p + "norm2.weight"),
			Q: lin(p+"attn.to_q", true, nil, false), K: lin(p+"attn.to_k", true, nil, false),
			V: lin(p+"attn.to_v", true, nil, false), Out: lin(p+"attn.to_out.0", true, nil, false),
			NormQ: vec(p + "attn.norm_q.weight"), NormK: vec(p + "attn.norm_k.weight"),
			Up: lin(p+"mlp.w_up", false, nil, false), Gate: lin(p+"mlp.w_gate", false, nil, false),
			Down: lin(p+"mlp.w_down", false, nil, false)}
		if diff {
			b.Ctx = lin(p+"context_proj", true, nil, false)
			if lerr == nil {
				b.Table, _, lerr = get(p + "scale_shift_table")
			}
		}
		return b
	}
	pre := "decoder."
	d.ConvIn = lin(pre+"conv_in", true, nil, false)
	for s := range nst {
		var blocks []*ltx2NABlock
		for i := range cfg.StageDepths[s] {
			blocks = append(blocks, block(fmt.Sprintf("%sdet_stages.%d.%d.", pre, s, i), cfg.StageKernels[s], false))
		}
		d.Stages = append(d.Stages, blocks)
		st := cfg.UpsampleStrides[s]
		n := st[0] * st[1] * st[2]
		cout := cfg.StageChannels[s] / cfg.ChannelReductions[s]
		perm := make([]int, n*cout) // new (a, b, e, c) <- stored (c, a, b, e)
		for j := range n {
			for c := range cout {
				perm[j*cout+c] = c*n + j
			}
		}
		d.Ups = append(d.Ups, &ltx2Shuffle{Proj: lin(fmt.Sprintf("%supsamples.%d.proj", pre, s), true, perm, true), stride: st, out: cout})
	}
	p, C := cfg.PatchSize, cfg.OutChannels
	patch := make([]int, C*p*p) // new (c, h, w) <- stored (c, w, h)
	for c := range C {
		for h := range p {
			for w := range p {
				patch[(c*p+h)*p+w] = (c*p+w)*p + h
			}
		}
	}
	d.ConvInXT = lin(pre+"conv_in_x_t", true, patch, false)
	d.ConvOut = lin(pre+"conv_out", true, patch, true)
	for i := range cfg.StageDepths[nst] {
		d.Diff = append(d.Diff, block(fmt.Sprintf("%sdiff_blocks.%d.", pre, i), cfg.Stage5Kernel, true))
	}
	d.NormOut = vec(pre + "norm_out.weight")
	if lerr != nil {
		return nil, lerr
	}
	for i, n := range []string{"linear_1", "linear_2"} {
		tl := &d.tLin1
		if i == 1 {
			tl = &d.tLin2
		}
		if tl[0], _, err = get(pre + "t_embedder.timestep_embedder." + n + ".weight"); err != nil {
			return nil, err
		}
		if tl[1], _, err = get(pre + "t_embedder.timestep_embedder." + n + ".bias"); err != nil {
			return nil, err
		}
	}
	if d.adaW, _, err = get(pre + "shared_adaln.proj.weight"); err != nil {
		return nil, err
	}
	if d.adaB, _, err = get(pre + "shared_adaln.proj.bias"); err != nil {
		return nil, err
	}
	if d.LatentsMean, _, err = get("latents_mean"); err != nil {
		d.LatentsMean = nil
	}
	if d.LatentsStd, _, err = get("latents_std"); err != nil {
		d.LatentsStd = nil
	}
	return d, nil
}

// gaussianNoise is n standard normal values from seed (not torch's stream).
func gaussianNoise(n int, seed uint64) []float32 {
	rng := rand.New(rand.NewPCG(seed, seed^0x6a09e667f3bcc909))
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(rng.NormFloat64())
	}
	return out
}

// hostLinear is y = W x + b for one vector x (W (out, in)).
func hostLinear(w, b, x []float32) []float32 {
	in := len(x)
	y := make([]float32, len(b))
	for o := range y {
		var s float32
		for i, v := range x {
			s += w[o*in+i] * v
		}
		y[o] = s + b[o]
	}
	return y
}

func hostSiLU(x []float32) []float32 {
	y := make([]float32, len(x))
	for i, v := range x {
		y[i] = v / float32(1+math.Exp(-float64(v)))
	}
	return y
}

// modulation is the shared AdaLN for timestep t in [0, 1]: PixArt's
// timestep embedding of t·scale (256 sinusoids, cos first, then linear,
// SiLU, linear), SiLU, the projection to 7 chunks of the stage-5 width.
func (d *LTX2DiffusionDecoder) modulation(t float32) []float32 {
	ts := float32(d.Cfg.TimestepScale) * t
	const half = 128
	emb := make([]float32, 2*half)
	for i := range half {
		e := float32(math.Exp(float64(float32(-math.Log(10000)*float64(i)) / half)))
		a := float64(ts * e)
		emb[i], emb[half+i] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	h := hostLinear(d.tLin1[0], d.tLin1[1], emb)
	h = hostLinear(d.tLin2[0], d.tLin2[1], hostSiLU(h))
	return hostLinear(d.adaW, d.adaB, hostSiLU(h))
}

// rope returns the 3-D RoPE tables (N, heads=1, P, 1) for a grid: the
// head dimension split in (T, H, W) chunks (a quarter to T, both halves
// even), interleaved pairs, positions 0.., inverse frequencies
// base^(−2i/chunk) in float64 cast to F32, angles in F32.
func (d *LTX2DiffusionDecoder) rope(grid [3]int) (*tensor.Tensor, *tensor.Tensor, error) {
	key := fmt.Sprint(grid)
	if d.ropeKey == key {
		return d.ropeCos, d.ropeSin, nil
	}
	hd := d.Cfg.HeadDim
	dt := hd / 4 / 2 * 2
	dhw := (hd - dt) / 2
	if dhw%2 != 0 {
		dt -= 2
		dhw = (hd - dt) / 2
	}
	P := hd / 2
	axis := make([]int, P)
	inv := make([]float32, P)
	for p := range P {
		dim, j, a := dt, p, 0
		switch {
		case p >= (dt+dhw)/2:
			dim, j, a = dhw, p-(dt+dhw)/2, 2
		case p >= dt/2:
			dim, j, a = dhw, p-dt/2, 1
		}
		axis[p] = a
		inv[p] = float32(1 / math.Pow(10000, float64(2*j)/float64(dim)))
	}
	N := grid[0] * grid[1] * grid[2]
	cs, sn := make([]float32, N*P), make([]float32, N*P)
	for n := range N {
		pos := [3]int{n / (grid[1] * grid[2]), n / grid[2] % grid[1], n % grid[2]}
		for p := range P {
			ang := float32(pos[axis[p]]) * inv[p]
			cs[n*P+p], sn[n*P+p] = float32(math.Cos(float64(ang))), float32(math.Sin(float64(ang)))
		}
	}
	c, err := tensor.New(cs, []int{N, 1, P, 1}, d.dev)
	if err != nil {
		return nil, nil, err
	}
	s, err := tensor.New(sn, []int{N, 1, P, 1}, d.dev)
	if err != nil {
		return nil, nil, err
	}
	d.ropeKey, d.ropeCos, d.ropeSin = key, c, s
	return c, s, nil
}

// attn is LTX2VideoVaeNeighborhoodAttention on x (N, C) over grid:
// per-head RMS-normed q and k, q scaled by 1/√head_dim, both rotated, then
// NATTEN neighbourhood attention with the block's kernel.
func (d *LTX2DiffusionDecoder) attn(b *ltx2NABlock, x *tensor.Tensor, grid [3]int) (*tensor.Tensor, error) {
	N, C := x.Dim(0), x.Dim(1)
	hd := d.Cfg.HeadDim
	NH := C / hd
	cos, sin, err := d.rope(grid)
	if err != nil {
		return nil, err
	}
	proj := func(l *nn.Linear, norm *tensor.Tensor, scale float64) (*tensor.Tensor, error) {
		y, err := l.Forward(x)
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(N, NH, hd); err != nil {
			return nil, err
		}
		if norm == nil {
			return y, nil
		}
		if y, err = ops.RMSNorm(y, norm, 1e-6); err != nil {
			return nil, err
		}
		if scale != 1 {
			if y, err = ops.Affine(y, scale, 0); err != nil {
				return nil, err
			}
		}
		// Interleaved rotation of the (even, odd) pairs.
		if y, err = y.Reshape(N, NH, hd/2, 2); err != nil {
			return nil, err
		}
		e, err := narrowContig(y, 3, 0, 1)
		if err != nil {
			return nil, err
		}
		o, err := narrowContig(y, 3, 1, 1)
		if err != nil {
			return nil, err
		}
		ec, err := ops.Mul(e, cos)
		if err != nil {
			return nil, err
		}
		os_, err := ops.Mul(o, sin)
		if err != nil {
			return nil, err
		}
		re, err := ops.Sub(ec, os_)
		if err != nil {
			return nil, err
		}
		es, err := ops.Mul(e, sin)
		if err != nil {
			return nil, err
		}
		oc, err := ops.Mul(o, cos)
		if err != nil {
			return nil, err
		}
		ro, err := ops.Add(es, oc)
		if err != nil {
			return nil, err
		}
		return ops.Concat([]*tensor.Tensor{re, ro}, 3)
	}
	q, err := proj(b.Q, b.NormQ, 1/math.Sqrt(float64(hd)))
	if err != nil {
		return nil, err
	}
	k, err := proj(b.K, b.NormK, 1)
	if err != nil {
		return nil, err
	}
	v, err := proj(b.V, nil, 1)
	if err != nil {
		return nil, err
	}
	shape := []int{1, grid[0], grid[1], grid[2], NH, hd}
	if q, err = q.Reshape(shape...); err != nil {
		return nil, err
	}
	if k, err = k.Reshape(shape...); err != nil {
		return nil, err
	}
	if v, err = v.Reshape(shape...); err != nil {
		return nil, err
	}
	o, err := ops.NeighborhoodAttention3D(q, k, v, ops.NAOptions{Kernel: b.kernel, Scale: 1})
	if err != nil {
		return nil, err
	}
	if o, err = o.Reshape(N, C); err != nil {
		return nil, err
	}
	return b.Out.Forward(o)
}

// swiglu is w_down(silu(w_gate(x)) · w_up(x)).
func (b *ltx2NABlock) swiglu(x *tensor.Tensor) (*tensor.Tensor, error) {
	g, err := b.Gate.Forward(x)
	if err != nil {
		return nil, err
	}
	if g, err = ops.SiLU(g); err != nil {
		return nil, err
	}
	u, err := b.Up.Forward(x)
	if err != nil {
		return nil, err
	}
	if g, err = ops.Mul(g, u); err != nil {
		return nil, err
	}
	return b.Down.Forward(g)
}

// forward runs a block on x (N, C). mod (diffusion blocks) holds the
// device vectors 1 + scale_msa, shift_msa, 1 + scale_mlp, shift_mlp; ctx is
// the latent context (N, C).
func (d *LTX2DiffusionDecoder) forward(b *ltx2NABlock, x *tensor.Tensor, grid [3]int, ctx *tensor.Tensor, mod []*tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	if b.Ctx != nil {
		c, err := b.Ctx.Forward(ctx)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, c); err != nil {
			return nil, err
		}
	}
	modulate := func(h *tensor.Tensor, scale, shift *tensor.Tensor) (*tensor.Tensor, error) {
		if scale == nil {
			return h, nil
		}
		h, err := ops.Mul(h, scale)
		if err != nil {
			return nil, err
		}
		return ops.Add(h, shift)
	}
	var s1, h1, s2, h2 *tensor.Tensor
	if mod != nil {
		s1, h1, s2, h2 = mod[0], mod[1], mod[2], mod[3]
	}
	h, err := ops.RMSNorm(x, b.Norm1, 1e-6)
	if err != nil {
		return nil, err
	}
	if h, err = modulate(h, s1, h1); err != nil {
		return nil, err
	}
	if h, err = d.attn(b, h, grid); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, h); err != nil {
		return nil, err
	}
	if h, err = ops.RMSNorm(x, b.Norm2, 1e-6); err != nil {
		return nil, err
	}
	if h, err = modulate(h, s2, h2); err != nil {
		return nil, err
	}
	if h, err = b.swiglu(h); err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

// shuffle runs an upsampler on x (N, C) over grid; drop removes the
// duplicate leading frame of a temporal stride of 2.
func (u *ltx2Shuffle) forward(x *tensor.Tensor, grid [3]int, drop bool) (*tensor.Tensor, [3]int, error) {
	y, err := u.Proj.Forward(x)
	if err != nil {
		return nil, grid, err
	}
	st := u.stride
	T, H, W := grid[0], grid[1], grid[2]
	if y, err = y.Reshape(T, H, W, st[0], st[1], st[2]*u.out); err != nil {
		return nil, grid, err
	}
	if y, err = y.Permute(0, 3, 1, 4, 2, 5); err != nil {
		return nil, grid, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, grid, err
	}
	g := [3]int{T * st[0], H * st[1], W * st[2]}
	if y, err = y.Reshape(g[0]*g[1]*g[2], u.out); err != nil {
		return nil, grid, err
	}
	if st[0] == 2 && drop {
		if y, err = narrowContig(y, 0, g[1]*g[2], (g[0]-1)*g[1]*g[2]); err != nil {
			return nil, grid, err
		}
		g[0]--
	}
	return y, g, nil
}

// features runs stages 1-3 on denormalised latents z (1, C, F, H, W): the
// last latent frame repeated pad = (kernel_t / 2)·2 times (so NATTEN's
// inward border shift falls on frames that are cropped), conv_in, the
// first three stages and their upsamplers (diffusers'
// forward_stages_1_to_3). It returns (N, C4) channels-last over grid, the
// ghost frames kept, and pad.
func (d *LTX2DiffusionDecoder) features(z *tensor.Tensor) (*tensor.Tensor, [3]int, int, error) {
	cfg := d.Cfg
	var grid [3]int
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != cfg.LatentChannels {
		return nil, grid, 0, fmt.Errorf("ltx2 diffusion decoder: latents %v, want (1, %d, F, H, W)", z.Shape(), cfg.LatentChannels)
	}
	F, H, W := z.Dim(2), z.Dim(3), z.Dim(4)
	x, err := z.To(d.dev)
	if err != nil {
		return nil, grid, 0, err
	}
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			return nil, grid, 0, err
		}
	}
	if x, err = x.Reshape(cfg.LatentChannels, F*H*W); err != nil {
		return nil, grid, 0, err
	}
	if x, err = transposeContig(x, 0, 1); err != nil { // (F·H·W, C)
		return nil, grid, 0, err
	}
	pad := cfg.StageKernels[0][0] / 2 * 2
	if pad > 0 {
		last, err := narrowContig(x, 0, (F-1)*H*W, H*W)
		if err != nil {
			return nil, grid, 0, err
		}
		parts := []*tensor.Tensor{x}
		for range pad {
			parts = append(parts, last)
		}
		if x, err = ops.Concat(parts, 0); err != nil {
			return nil, grid, 0, err
		}
	}
	grid = [3]int{F + pad, H, W}
	if x, err = d.ConvIn.Forward(x); err != nil {
		return nil, grid, 0, err
	}
	last := len(d.Stages) - 1
	for s, blocks := range d.Stages[:last] {
		for _, b := range blocks {
			if x, err = d.forward(b, x, grid, nil, nil); err != nil {
				return nil, grid, 0, fmt.Errorf("stage %d: %w", s+1, err)
			}
		}
		if x, grid, err = d.Ups[s].forward(x, grid, true); err != nil {
			return nil, grid, 0, err
		}
	}
	return x, grid, pad, nil
}

// lastStage is diffusers' forward_stage_4 on features x (N, C4) over grid:
// the last deterministic stage and its upsampler (drop: remove the
// temporal upsample's duplicate leading frame, only the tile holding t=0),
// then crop trailing frames off (the ghost frames, only the tile holding
// the end). It returns the context (N, C5) and its grid.
func (d *LTX2DiffusionDecoder) lastStage(x *tensor.Tensor, grid [3]int, drop bool, crop int) (*tensor.Tensor, [3]int, error) {
	s := len(d.Stages) - 1
	var err error
	for _, b := range d.Stages[s] {
		if x, err = d.forward(b, x, grid, nil, nil); err != nil {
			return nil, grid, fmt.Errorf("stage %d: %w", s+1, err)
		}
	}
	if x, grid, err = d.Ups[s].forward(x, grid, drop); err != nil {
		return nil, grid, err
	}
	if crop > 0 {
		if grid[0] <= crop {
			return nil, grid, fmt.Errorf("ltx2 diffusion decoder: %d context frames, crop %d", grid[0], crop)
		}
		grid[0] -= crop
		if x, err = narrowContig(x, 0, 0, grid[0]*grid[1]*grid[2]); err != nil {
			return nil, grid, err
		}
	}
	return x, grid, nil
}

// Context runs stages 1-4 on denormalised latents z (1, C, F, H, W): the
// last latent frame repeated (kernel_t / 2)·2 times (so NATTEN's inward
// border shift falls on frames that are cropped), the four stages, the
// crop. It returns the context (N, C5) and its grid (the stage-5 tokens).
func (d *LTX2DiffusionDecoder) Context(z *tensor.Tensor) (*tensor.Tensor, [3]int, error) {
	x, grid, pad, err := d.features(z)
	if err != nil {
		return nil, grid, err
	}
	return d.lastStage(x, grid, true, pad*d.Cfg.TemporalRatio)
}

// PixelShape is the decoded video's (C, F, H, W) for a context grid.
func (d *LTX2DiffusionDecoder) PixelShape(grid [3]int) [4]int {
	p := d.Cfg.PatchSize
	return [4]int{d.Cfg.OutChannels, grid[0], grid[1] * p, grid[2] * p}
}

// step is one stage-5 prediction for x_t (1, C, F, H, W) at timestep t.
func (d *LTX2DiffusionDecoder) step(ctx *tensor.Tensor, grid [3]int, xt *tensor.Tensor, t float32) (*tensor.Tensor, error) {
	cfg := d.Cfg
	C5 := cfg.StageChannels[len(cfg.StageChannels)-1]
	mod := d.modulation(t)
	p, C := cfg.PatchSize, cfg.OutChannels
	T, Hp, Wp := grid[0], grid[1], grid[2]
	x, err := xt.Reshape(C, T, Hp, p, Wp, p)
	if err != nil {
		return nil, err
	}
	if x, err = x.Permute(1, 2, 4, 0, 3, 5); err != nil { // (T, Hp, Wp, C, p, p)
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(T*Hp*Wp, C*p*p); err != nil {
		return nil, err
	}
	if x, err = d.ConvInXT.Forward(x); err != nil {
		return nil, err
	}
	for i, b := range d.Diff {
		vs := make([]*tensor.Tensor, 4)
		for j, c := range []int{0, 1, 3, 4} { // scale_msa, shift_msa, scale_mlp, shift_mlp
			v := make([]float32, C5)
			for k := range v {
				v[k] = mod[c*C5+k] + b.Table[c*C5+k]
				if j%2 == 0 {
					v[k] = 1 + v[k]
				}
			}
			if vs[j], err = tensor.New(v, []int{C5}, d.dev); err != nil {
				return nil, err
			}
		}
		if x, err = d.forward(b, x, grid, ctx, vs); err != nil {
			return nil, fmt.Errorf("diffusion block %d: %w", i, err)
		}
	}
	if x, err = ops.RMSNorm(x, d.NormOut, 1e-6); err != nil {
		return nil, err
	}
	if x, err = d.ConvOut.Forward(x); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(T, Hp, Wp, C, p, p); err != nil {
		return nil, err
	}
	if x, err = x.Permute(3, 0, 1, 4, 2, 5); err != nil { // (C, T, Hp, p, Wp, p)
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(1, C, T, Hp*p, Wp*p)
}

// Denoise runs the stage-5 loop from noise (1, C, F, H, W) (PixelShape)
// over steps timesteps linspace(1, 1/steps) (0: the config's): one x0
// step is the prediction itself; otherwise reverse Euler, an x0
// prediction turned into a velocity (x − x0)/t.
func (d *LTX2DiffusionDecoder) Denoise(ctx *tensor.Tensor, grid [3]int, noise *tensor.Tensor, steps int) (*tensor.Tensor, error) {
	if steps <= 0 {
		steps = max(d.Cfg.Steps, 1)
	}
	ps := d.PixelShape(grid)
	if noise.Rank() != 5 || noise.Dim(1) != ps[0] || noise.Dim(2) != ps[1] || noise.Dim(3) != ps[2] || noise.Dim(4) != ps[3] {
		return nil, fmt.Errorf("ltx2 diffusion decoder: noise %v, want (1, %d, %d, %d, %d)", noise.Shape(), ps[0], ps[1], ps[2], ps[3])
	}
	x, err := noise.To(d.dev)
	if err != nil {
		return nil, err
	}
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			return nil, err
		}
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	ts := make([]float32, steps+1)
	for i := range steps {
		ts[i] = 1
		if steps > 1 {
			ts[i] = float32(1 + float64(i)*(1/float64(steps)-1)/float64(steps-1))
		}
	}
	for i := range steps {
		out, err := d.step(ctx, grid, x, ts[i])
		if err != nil {
			return nil, err
		}
		if steps == 1 && d.Cfg.OutputType == "x0" {
			return out, nil
		}
		if d.Cfg.OutputType == "x0" { // velocity (x − x0) / t
			if out, err = ops.Sub(x, out); err != nil {
				return nil, err
			}
			if out, err = ops.Affine(out, float64(1/ts[i]), 0); err != nil {
				return nil, err
			}
		}
		dt := ts[i] - ts[i+1]
		if out, err = ops.Affine(out, -float64(dt), 0); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, out); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// Decode is the decoder on denormalised latents z (1, C, F, H, W) with the
// given noise (PixelShape of the context; nil draws it from seed): the
// video (1, C, (F−1)·8 + 1, H·32, W·32) in about [−1, 1]. With Tiling set
// and z larger than a tile it is DecodeTiled (the video on the CPU).
func (d *LTX2DiffusionDecoder) Decode(z, noise *tensor.Tensor, steps int, seed uint64) (*tensor.Tensor, error) {
	if d.Tiling != nil && z.Rank() == 5 && d.Tiles(*d.Tiling, z.Dim(2), z.Dim(3), z.Dim(4)) {
		return d.DecodeTiled(z, *d.Tiling, steps, seed, noise, nil)
	}
	ctx, grid, err := d.Context(z)
	if err != nil {
		return nil, err
	}
	if noise == nil {
		ps := d.PixelShape(grid)
		n := ps[0] * ps[1] * ps[2] * ps[3]
		if noise, err = tensor.New(gaussianNoise(n, seed), []int{1, ps[0], ps[1], ps[2], ps[3]}, d.dev); err != nil {
			return nil, err
		}
	}
	return d.Denoise(ctx, grid, noise, steps)
}

// LTX2DecodeTiling is the diffusion decoder's tiled decode (diffusers'
// LTX2VideoDiffusionDecoderModel.enable_tiling): stages 1-3 run on the
// whole latent, the last deterministic stage and the diffusion stage per
// overlapping tile, blended linearly over the overlaps. Sizes are in
// decoded pixels and frames (multiples of the last upsample's stride times
// the patch: 8 px and 2 frames for LTX-2.5); zero takes diffusers'
// defaults (768 x 768 x 80 tiles, starts 704 px and 56 frames apart).
type LTX2DecodeTiling struct {
	Height, Width, Frames                   int
	StrideHeight, StrideWidth, StrideFrames int
}

func (t LTX2DecodeTiling) withDefaults() LTX2DecodeTiling {
	def := func(v *int, d int) {
		if *v <= 0 {
			*v = d
		}
	}
	def(&t.Height, 768)
	def(&t.Width, 768)
	def(&t.Frames, 80)
	def(&t.StrideHeight, 704)
	def(&t.StrideWidth, 704)
	def(&t.StrideFrames, 56)
	return t
}

// Tiles reports whether a decode of latents (F, H, W) is tiled under t:
// any axis longer than one tile in latent units (diffusers' decode).
func (d *LTX2DiffusionDecoder) Tiles(t LTX2DecodeTiling, F, H, W int) bool {
	t = t.withDefaults()
	return F > t.Frames/d.Cfg.TemporalRatio || H > t.Height/d.Cfg.SpatialRatio || W > t.Width/d.Cfg.SpatialRatio
}

// ltx2TileIntervals is diffusers' _tile_intervals: overlapping [start,
// end) tiles over [0, n) with starts stride apart, a trailing remnant
// shorter than minSize merged into the tile before it.
func ltx2TileIntervals(n, tile, stride, minSize int) [][2]int {
	if n <= tile {
		return [][2]int{{0, n}}
	}
	var starts []int
	for s := 0; s < n; s += stride {
		starts = append(starts, s)
	}
	for len(starts) > 1 && n-starts[len(starts)-1] < minSize {
		starts = starts[:len(starts)-1]
	}
	out := make([][2]int, len(starts))
	for i, s := range starts {
		out[i] = [2]int{s, min(s+tile, n)}
	}
	out[len(out)-1][1] = n
	return out
}

// ltx2Vol is a host video volume (C, F, H, W).
type ltx2Vol struct {
	c, f, h, w int
	v          []float32
}

func (a *ltx2Vol) at(c, f, y, x int) int { return ((c*a.f+f)*a.h+y)*a.w + x }

// blend is diffusers' blend_t / blend_v / blend_h in place on b: its
// first e planes along axis (1 frames, 2 rows, 3 columns) become
// a's last e · (1 − i/e) + b's · i/e.
func (b *ltx2Vol) blend(a *ltx2Vol, axis, e int) {
	da, db := [4]int{a.c, a.f, a.h, a.w}, [4]int{b.c, b.f, b.h, b.w}
	e = min(da[axis], db[axis], e)
	// Strides of (outer, axis, inner) views of both volumes: the axes
	// after axis are contiguous and equal in size, the ones before it are
	// walked as one outer index.
	inner := 1
	for k := axis + 1; k < 4; k++ {
		inner *= db[k]
	}
	outer := 1
	for k := range axis {
		outer *= db[k]
	}
	for o := range outer {
		ba := o * db[axis] * inner
		aa := o*da[axis]*inner + (da[axis]-e)*inner
		for i := range e {
			wa, wb := float32(1-float64(i)/float64(e)), float32(float64(i)/float64(e))
			bp, ap := b.v[ba+i*inner:ba+(i+1)*inner], a.v[aa+i*inner:aa+(i+1)*inner]
			for j := range bp {
				bp[j] = ap[j]*wa + bp[j]*wb
			}
		}
	}
}

// crop keeps the first n planes along axis.
func (a *ltx2Vol) crop(axis, n int) *ltx2Vol {
	d := [4]int{a.c, a.f, a.h, a.w}
	if n >= d[axis] {
		return a
	}
	d[axis] = n
	o := &ltx2Vol{c: d[0], f: d[1], h: d[2], w: d[3], v: make([]float32, d[0]*d[1]*d[2]*d[3])}
	for c := range o.c {
		for f := range o.f {
			for y := range o.h {
				copy(o.v[o.at(c, f, y, 0):o.at(c, f, y, 0)+o.w], a.v[a.at(c, f, y, 0):a.at(c, f, y, 0)+o.w])
			}
		}
	}
	return o
}

// ltx2Cat concatenates volumes along axis.
func ltx2Cat(vs []*ltx2Vol, axis int) *ltx2Vol {
	d := [4]int{vs[0].c, vs[0].f, vs[0].h, vs[0].w}
	d[axis] = 0
	for _, v := range vs {
		d[axis] += [4]int{v.c, v.f, v.h, v.w}[axis]
	}
	o := &ltx2Vol{c: d[0], f: d[1], h: d[2], w: d[3], v: make([]float32, d[0]*d[1]*d[2]*d[3])}
	off := 0
	for _, v := range vs {
		for c := range v.c {
			for f := range v.f {
				for y := range v.h {
					p := [4]int{c, f, y, 0}
					p[axis] += off
					copy(o.v[o.at(p[0], p[1], p[2], p[3]):], v.v[v.at(c, f, y, 0):v.at(c, f, y, 0)+v.w])
				}
			}
		}
		off += [4]int{v.c, v.f, v.h, v.w}[axis]
	}
	return o
}

// LTX2TileNoise supplies a tile's starting noise for DecodeTiled's one
// x0 step: tile i in (frames, rows, columns) order, shape (1, C, F, H, W).
type LTX2TileNoise func(i int, shape []int) (*tensor.Tensor, error)

// DecodeTiled is diffusers' tiled_decode on denormalised latents z (1, C,
// F, H, W) (see LTX2DecodeTiling): the video (1, C, F', H', W') on the
// CPU. One x0 step denoises each tile from its own noise (tileNoise; nil:
// drawn from seed + the tile's index, or canvas's window when set); more
// steps start every tile from its window of one canvas (canvas, the
// untiled PixelShape; nil: drawn from seed), as overlapping tiles
// integrate the same noise.
func (d *LTX2DiffusionDecoder) DecodeTiled(z *tensor.Tensor, t LTX2DecodeTiling, steps int, seed uint64,
	canvas *tensor.Tensor, tileNoise LTX2TileNoise) (*tensor.Tensor, error) {
	cfg := d.Cfg
	t = t.withDefaults()
	if steps <= 0 {
		steps = max(cfg.Steps, 1)
	}
	s := len(d.Stages) - 1
	st := d.Ups[s].stride
	p := cfg.PatchSize
	sc := [3]int{st[0], st[1] * p, st[2] * p} // output pixels per cell of the tiling grid
	tile := [3]int{t.Frames / sc[0], t.Height / sc[1], t.Width / sc[2]}
	stride := [3]int{t.StrideFrames / sc[0], t.StrideHeight / sc[1], t.StrideWidth / sc[2]}
	var minSize [3]int
	for a := range 3 {
		if tile[a] < 1 || stride[a] < 1 || stride[a] > tile[a] {
			return nil, fmt.Errorf("ltx2 diffusion decoder: tiles %+v against %v-pixel cells", t, sc)
		}
		minSize[a] = max(cfg.StageKernels[s][a], (cfg.Stage5Kernel[a]+st[a]-1)/st[a])
	}
	feat, fg, pad, err := d.features(z)
	if err != nil {
		return nil, err
	}
	ghost := pad
	for _, u := range d.Ups[:s] {
		ghost *= u.stride[0]
	}
	nf := fg[0] - ghost
	ti := ltx2TileIntervals(nf, tile[0], stride[0], minSize[0])
	hi := ltx2TileIntervals(fg[1], tile[1], stride[1], minSize[1])
	wi := ltx2TileIntervals(fg[2], tile[2], stride[2], minSize[2])
	blend := [3]int{(tile[0] - stride[0]) * sc[0], (tile[1] - stride[1]) * sc[1], (tile[2] - stride[2]) * sc[2]}
	single := steps == 1 && cfg.OutputType == "x0"
	lead := 0 // the causal mapping's one-frame first cell
	if sc[0] == 2 {
		lead = 1
	}
	C := cfg.OutChannels
	var cv []float32
	cvShape := [3]int{nf*sc[0] - lead, fg[1] * sc[1], fg[2] * sc[2]}
	if !single || canvas != nil {
		n := C * cvShape[0] * cvShape[1] * cvShape[2]
		if canvas != nil {
			if canvas.Shape().NumElements() != n {
				return nil, fmt.Errorf("ltx2 diffusion decoder: canvas %v, want (1, %d, %d, %d, %d)", canvas.Shape(), C,
					cvShape[0], cvShape[1], cvShape[2])
			}
			if cv, err = ltx2HostF32(canvas); err != nil {
				return nil, err
			}
		} else {
			cv = gaussianNoise(n, seed)
		}
	}
	// The features as (T, H, W, C) to cut tiles from.
	C4 := feat.Dim(1)
	if feat, err = feat.Reshape(fg[0], fg[1], fg[2], C4); err != nil {
		return nil, err
	}
	var groups []*ltx2Vol
	idx := 0
	for _, tt := range ti {
		origin, trailing := tt[0] == 0, tt[1] == nf
		t1 := tt[1]
		crop := 0
		if trailing {
			t1, crop = fg[0], pad*cfg.TemporalRatio
		}
		rows := make([][]*ltx2Vol, len(hi))
		for i, hh := range hi {
			for _, ww := range wi {
				x, err := feat.Narrow(0, tt[0], t1-tt[0])
				if err == nil {
					x, err = x.Narrow(1, hh[0], hh[1]-hh[0])
				}
				if err == nil {
					x, err = x.Narrow(2, ww[0], ww[1]-ww[0])
				}
				if err == nil {
					x, err = x.Contiguous()
				}
				g := [3]int{t1 - tt[0], hh[1] - hh[0], ww[1] - ww[0]}
				if err == nil {
					x, err = x.Reshape(g[0]*g[1]*g[2], C4)
				}
				if err != nil {
					return nil, err
				}
				ctx, cg, err := d.lastStage(x, g, origin, crop)
				if err != nil {
					return nil, fmt.Errorf("tile %d: %w", idx, err)
				}
				ps := d.PixelShape(cg)
				shape := []int{1, ps[0], ps[1], ps[2], ps[3]}
				var noise *tensor.Tensor
				switch {
				case single && tileNoise != nil:
					if noise, err = tileNoise(idx, shape); err != nil {
						return nil, err
					}
				case single && canvas == nil:
					noise, err = tensor.New(gaussianNoise(ps[0]*ps[1]*ps[2]*ps[3], seed+uint64(idx)), shape, d.dev)
				default:
					pt0 := tt[0]*sc[0] - lead
					if origin {
						pt0 = 0
					}
					win := make([]float32, 0, ps[0]*ps[1]*ps[2]*ps[3])
					y0, x0 := hh[0]*sc[1], ww[0]*sc[2]
					for c := range C {
						for f := range ps[1] {
							for y := range ps[2] {
								o := ((c*cvShape[0]+pt0+f)*cvShape[1]+y0+y)*cvShape[2] + x0
								win = append(win, cv[o:o+ps[3]]...)
							}
						}
					}
					noise, err = tensor.New(win, shape, d.dev)
				}
				if err != nil {
					return nil, err
				}
				out, err := d.Denoise(ctx, cg, noise, steps)
				if err != nil {
					return nil, fmt.Errorf("tile %d: %w", idx, err)
				}
				v, err := ltx2HostF32(out)
				if err != nil {
					return nil, err
				}
				rows[i] = append(rows[i], &ltx2Vol{c: ps[0], f: ps[1], h: ps[2], w: ps[3], v: v})
				idx++
			}
		}
		var rr []*ltx2Vol
		for i, row := range rows {
			var rc []*ltx2Vol
			for j, tl := range row {
				if i > 0 {
					tl.blend(rows[i-1][j], 2, blend[1])
				}
				if j > 0 {
					tl.blend(row[j-1], 3, blend[2])
				}
				kh, kw := tl.h, tl.w
				if i < len(rows)-1 {
					kh = stride[1] * sc[1]
				}
				if j < len(row)-1 {
					kw = stride[2] * sc[2]
				}
				rc = append(rc, tl.crop(2, kh).crop(3, kw))
			}
			rr = append(rr, ltx2Cat(rc, 3))
		}
		groups = append(groups, ltx2Cat(rr, 2))
	}
	var res []*ltx2Vol
	for k, g := range groups {
		if k > 0 {
			g.blend(groups[k-1], 1, blend[0])
		}
		if k < len(groups)-1 {
			keep := stride[0] * sc[0]
			if k == 0 {
				keep -= lead
			}
			g = g.crop(1, keep)
		}
		res = append(res, g)
	}
	out := ltx2Cat(res, 1)
	return tensor.New(out.v, []int{1, out.c, out.f, out.h, out.w}, device.CPU())
}

// ltx2HostF32 copies x to the host as F32 values.
func ltx2HostF32(x *tensor.Tensor) ([]float32, error) {
	x, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			return nil, err
		}
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](x)...), nil
}
