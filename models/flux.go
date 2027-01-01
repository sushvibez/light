package models

import (
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// FluxConfig is diffusers' FluxTransformer2DModel config.
type FluxConfig struct {
	PatchSize       int   `json:"patch_size"`
	InChannels      int   `json:"in_channels"`
	OutChannels     int   `json:"out_channels"`
	NumLayers       int   `json:"num_layers"`        // double-stream blocks
	NumSingleLayers int   `json:"num_single_layers"` // single-stream blocks
	HeadDim         int   `json:"attention_head_dim"`
	NumHeads        int   `json:"num_attention_heads"`
	JointDim        int   `json:"joint_attention_dim"`   // text (T5) hidden size
	PooledDim       int   `json:"pooled_projection_dim"` // pooled CLIP size
	GuidanceEmbeds  bool  `json:"guidance_embeds"`       // FLUX.1-dev style distilled guidance
	AxesDims        []int `json:"axes_dims_rope"`        // RoPE dims per position axis
	controlNet      bool  // FluxControlNetModel: no output layers, the controlnet_* projections
}

// FluxTransformer is the Flux MMDiT (diffusers' FluxTransformer2DModel):
// double-stream blocks with joint text / image attention and separate
// weights per stream, then single-stream blocks over the concatenated
// sequence (attention and MLP in parallel), modulated by AdaLN from the
// timestep (+ guidance) and pooled-text embedding, with 3-axis RoPE over
// the text and image position ids.
type FluxTransformer struct {
	Cfg                  FluxConfig
	XEmbed, ContextEmbed *nn.Linear
	TimeL1, TimeL2       *nn.Linear
	GuideL1, GuideL2     *nn.Linear // nil without guidance_embeds
	TextL1, TextL2       *nn.Linear
	Double               []*fluxDoubleBlock
	Single               []*fluxSingleBlock
	NormOut, ProjOut     *nn.Linear // nil for a ControlNet
	// A FluxControlNetModel (FluxTransformerLoadOptions.ControlNet): the
	// control latents' embedding added to the image tokens, and one
	// projection per block output (ControlNetForward).
	CtlXEmbed            *nn.Linear
	CtlDouble, CtlSingle []*nn.Linear
	ones, zeros          *tensor.Tensor // LayerNorm without affine
	stream               *fluxStream    // nil: Double / Single are resident
	// Trace, when set, sees each block's output ("double" i: image then
	// text stream; "single" i: the joint sequence), for comparisons; an
	// error it returns ends the forward pass with that error.
	Trace       func(kind string, i int, x, ctx *tensor.Tensor) error
	firstDouble *fluxDoubleBlock // the block fluxDebug reports
	ip          *fluxIP          // an attached IP-Adapter (SetIPAdapter)
	pair        *fluxPair        // an attached OmniTry LoRA pair (SetPairLoRA)
	tokenMod    *tokenMod        // Qwen-Image's zero_cond_t, during a forward
}

// fluxStream is the streamed form of the blocks (FluxTransformerLoadOptions.
// Stream): the checkpoint stays memory-mapped on the host and each block is
// built on the device right before it runs, the next one uploading in the
// background, so the device holds Slots blocks instead of all of them.
type fluxStream struct {
	hf     map[string]*tensor.Tensor
	dev    device.Device
	wdt    dtype.DType // block Linear weight storage (nn.WeightStorage at load)
	mixed  bool
	mode   fluxWeightMode
	double *nn.ExpertCache[*fluxDoubleBlock]
	single *nn.ExpertCache[*fluxSingleBlock]
	loras  []fluxLoRAUse // applied to each block as it is built
}

// FluxTransformerLoadOptions adjust LoadFluxTransformerOpts.
type FluxTransformerLoadOptions struct {
	// Stream keeps the double / single blocks out of device memory: the
	// checkpoint stays mapped on the host and every forward pass uploads
	// each block right before it runs (Slots at a time, the next one in the
	// background). A 12B FLUX.1 then needs ~1.5 GB of device memory for its
	// blocks instead of 24, at the cost of reading the checkpoint once per
	// step. The embedders and output layers stay resident.
	Stream bool
	// Slots is how many blocks stay on the device at once (default 2: the
	// running one and the next).
	Slots int
	// KeepFP8 stores F8E4M3 checkpoint weights as they are (half of BF16;
	// the 12B transformer is 12 GB) and widens them per matmul
	// (nn.Linear.F8WeightOnly). Otherwise FP8 weights are cast at load
	// to the storage dtype.
	KeepFP8 bool
	// ControlNet loads a FluxControlNetModel (InstantX style: the control
	// image VAE-encoded and packed; not XLabs' input_hint_block, not the
	// union models' mode embedding) for ControlNetForward.
	ControlNet bool
}

// Streamed reports whether the blocks are streamed per forward pass.
func (m *FluxTransformer) Streamed() bool { return m.stream != nil }

type fluxAttn struct {
	Q, K, V      *nn.Linear
	NormQ, NormK *nn.RMSNorm
}

type fluxDoubleBlock struct {
	Norm1, Norm1Ctx          *nn.Linear // AdaLN-Zero: 6·D modulation
	Img, Ctx                 fluxAttn
	Out, CtxOut              *nn.Linear
	FF1, FF2, CtxFF1, CtxFF2 *nn.Linear
}

type fluxSingleBlock struct {
	Norm             *nn.Linear // 3·D modulation
	Attn             fluxAttn
	ProjMLP, ProjOut *nn.Linear
}

func (c FluxConfig) inner() int { return c.NumHeads * c.HeadDim }

// NewFluxTransformer allocates an uninitialised F32 model.
func NewFluxTransformer(cfg FluxConfig, dev device.Device) (*FluxTransformer, error) {
	return newFluxTransformer(cfg, dev, fluxWeightsF32)
}

// fluxWeightMode is how a loader wants the linears built.
type fluxWeightMode int

const (
	fluxWeightsF32         fluxWeightMode = iota // F32 (16-bit under WithWeightStorage16)
	fluxWeightsFP8                               // F8E4M3 weight, F32 bias, widened per matmul
	fluxWeightsPlaceholder                       // no weight: the loader sets a quantized one
)

// fp8Linear builds a Linear with an F8E4M3 weight (filled by the loader)
// and an F32 bias, widened per matmul.
func fp8Linear(in, out int, bias, mixed bool, dev device.Device) (*nn.Linear, error) {
	l, err := nn.NewLinearPlaceholder(in, out, bias, dev)
	if err != nil {
		return nil, err
	}
	w, err := tensor.Zeros(dtype.F8E4M3, []int{out, in}, dev)
	if err != nil {
		return nil, err
	}
	if err := l.SetWeight(w); err != nil {
		return nil, err
	}
	l.F8WeightOnly, l.Mixed16 = true, mixed
	return l, nil
}

func newFluxTransformer(cfg FluxConfig, dev device.Device, mode fluxWeightMode) (*FluxTransformer, error) {
	if cfg.PatchSize == 0 {
		cfg.PatchSize = 1
	}
	if cfg.OutChannels == 0 {
		cfg.OutChannels = cfg.InChannels
	}
	if len(cfg.AxesDims) == 0 { // diffusers' default (16, 56, 56) for 128-wide heads
		cfg.AxesDims = []int{16, (cfg.HeadDim - 16) / 2, (cfg.HeadDim - 16) / 2}
	}
	sum := 0
	for _, d := range cfg.AxesDims {
		sum += d
	}
	if sum != cfg.HeadDim {
		return nil, fmt.Errorf("flux: axes_dims_rope %v sum to %d, head dim is %d", cfg.AxesDims, sum, cfg.HeadDim)
	}
	D := cfg.inner()
	var err error
	_, mixed := nn.WeightStorage(D)
	lin := func(in, out int) *nn.Linear {
		if err != nil {
			return nil
		}
		var l *nn.Linear
		switch mode {
		case fluxWeightsFP8:
			l, err = fp8Linear(in, out, true, mixed, dev)
		case fluxWeightsPlaceholder:
			if l, err = nn.NewLinearPlaceholder(in, out, true, dev); err == nil {
				l.Mixed16 = mixed // quantized weights: BF16 GEMM after the dequantize
			}
		default:
			l, err = nn.NewLinearEmpty(in, out, true, dtype.F32, dev) // the loader overwrites every weight
		}
		return l
	}
	rms := func() *nn.RMSNorm {
		if err != nil {
			return nil
		}
		var n *nn.RMSNorm
		n, err = nn.NewRMSNormWithDType(cfg.HeadDim, 1e-6, dtype.F32, dev)
		return n
	}
	m := &FluxTransformer{Cfg: cfg,
		XEmbed: lin(cfg.InChannels*cfg.PatchSize*cfg.PatchSize, D), ContextEmbed: lin(cfg.JointDim, D),
		TimeL1: lin(256, D), TimeL2: lin(D, D)}
	if cfg.PooledDim > 0 { // Qwen-Image has no pooled text
		m.TextL1, m.TextL2 = lin(cfg.PooledDim, D), lin(D, D)
	}
	if cfg.controlNet {
		m.CtlXEmbed = lin(cfg.InChannels*cfg.PatchSize*cfg.PatchSize, D)
		for range cfg.NumLayers {
			m.CtlDouble = append(m.CtlDouble, lin(D, D))
		}
		for range cfg.NumSingleLayers {
			m.CtlSingle = append(m.CtlSingle, lin(D, D))
		}
	} else {
		m.NormOut, m.ProjOut = lin(D, 2*D), lin(D, cfg.PatchSize*cfg.PatchSize*cfg.OutChannels)
	}
	if cfg.GuidanceEmbeds {
		m.GuideL1, m.GuideL2 = lin(256, D), lin(D, D)
	}
	for range cfg.NumLayers {
		m.Double = append(m.Double, newFluxDouble(D, lin, rms))
	}
	for range cfg.NumSingleLayers {
		m.Single = append(m.Single, newFluxSingle(D, lin, rms))
	}
	if err != nil {
		return nil, err
	}
	if m.ones, err = tensor.Ones(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	if m.zeros, err = tensor.Zeros(dtype.F32, []int{D}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

func newFluxDouble(D int, lin func(in, out int) *nn.Linear, rms func() *nn.RMSNorm) *fluxDoubleBlock {
	attn := func() fluxAttn {
		return fluxAttn{Q: lin(D, D), K: lin(D, D), V: lin(D, D), NormQ: rms(), NormK: rms()}
	}
	return &fluxDoubleBlock{
		Norm1: lin(D, 6*D), Norm1Ctx: lin(D, 6*D), Img: attn(), Ctx: attn(),
		Out: lin(D, D), CtxOut: lin(D, D),
		FF1: lin(D, 4*D), FF2: lin(4*D, D), CtxFF1: lin(D, 4*D), CtxFF2: lin(4*D, D)}
}

func newFluxSingle(D int, lin func(in, out int) *nn.Linear, rms func() *nn.RMSNorm) *fluxSingleBlock {
	return &fluxSingleBlock{Norm: lin(D, 3*D),
		Attn:    fluxAttn{Q: lin(D, D), K: lin(D, D), V: lin(D, D), NormQ: rms(), NormK: rms()},
		ProjMLP: lin(D, 4*D), ProjOut: lin(5*D, D)}
}

// blockBuilders are constructors for one streamed block at the weight
// storage recorded at load time; the first error sticks in *err.
func (s *fluxStream) blockBuilders(headDim int, err *error) (func(in, out int) *nn.Linear, func() *nn.RMSNorm) {
	lin := func(in, out int) *nn.Linear {
		if *err != nil {
			return nil
		}
		switch s.mode {
		case fluxWeightsFP8:
			l, e := fp8Linear(in, out, true, s.mixed, s.dev)
			if e != nil {
				*err = e
			}
			return l
		case fluxWeightsPlaceholder:
			l, e := nn.NewLinearPlaceholder(in, out, true, s.dev)
			if e != nil {
				*err = e
				return nil
			}
			l.Mixed16 = s.mixed
			return l
		}
		dt := s.wdt
		if in%2 != 0 {
			dt = dtype.F32
		}
		// As the loader's scope would build it: the weight at the storage
		// dtype, the bias F32 (NewLinearUninit at a 16-bit dtype would make
		// the bias 16-bit too).
		l, e := nn.NewLinearPlaceholder(in, out, true, s.dev)
		if e == nil {
			var w *tensor.Tensor
			if w, e = tensor.Zeros(dt, []int{out, in}, s.dev); e == nil {
				e = l.SetWeight(w)
			}
		}
		if e != nil {
			*err = e
			return nil
		}
		l.Mixed16 = s.mixed && dt != dtype.F32
		return l
	}
	rms := func() *nn.RMSNorm {
		if *err != nil {
			return nil
		}
		n, e := nn.NewRMSNormWithDType(headDim, 1e-6, dtype.F32, s.dev)
		if e != nil {
			*err = e
		}
		return n
	}
	return lin, rms
}

// timestepEmbedding is diffusers' get_timestep_embedding(t, 256,
// flip_sin_to_cos=True, downscale_freq_shift=0) in F32: [cos | sin].
func timestepEmbedding(ts []float32, dev device.Device) (*tensor.Tensor, error) {
	return timestepEmbeddingN(ts, 256, dev)
}

// timestepEmbeddingN is timestepEmbedding with dim (even) channels.
func timestepEmbeddingN(ts []float32, dim int, dev device.Device) (*tensor.Tensor, error) {
	half := dim / 2
	out := make([]float32, len(ts)*2*half)
	for b, t := range ts {
		for i := range half {
			e := float32(-math.Log(10000)) * float32(i) / float32(half)
			a := t * float32(math.Exp(float64(e)))
			out[b*2*half+i] = float32(math.Cos(float64(a)))
			out[b*2*half+half+i] = float32(math.Sin(float64(a)))
		}
	}
	return tensor.New(out, []int{len(ts), 2 * half}, dev)
}

// fluxRoPE is FluxPosEmbed: for each position axis, cos / sin of
// pos · θ^(−2j/d) (θ = 10000, F64 then F32), each repeated for the pair it
// rotates, concatenated over the axes. ids is (S, len(AxesDims)) row-major.
// Returns cos, sin as (1, S, 1, HeadDim).
func (m *FluxTransformer) fluxRoPE(ids []float32, S int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	return fluxRoPETables(m.Cfg.AxesDims, 10000, m.Cfg.HeadDim, ids, S, dev)
}

// fluxRoPETables builds FluxPosEmbed / Flux2PosEmbed tables for S
// positions with len(axes) coordinates each (ids row-major): per axis,
// cos / sin of pos · θ^(−2j/d) in F64, rounded to F32, repeated for the
// pair it rotates, concatenated over the axes; (1, S, 1, headDim).
func fluxRoPETables(axes []int, theta float64, headDim int, ids []float32, S int, dev device.Device) (*tensor.Tensor, *tensor.Tensor, error) {
	na, Dh := len(axes), headDim
	cs, sn := make([]float32, S*Dh), make([]float32, S*Dh)
	for s := range S {
		off := 0
		for a, d := range axes {
			pos := float64(ids[s*na+a])
			for j := range d / 2 {
				f := 1 / math.Pow(theta, float64(2*j)/float64(d))
				ang := pos * f
				c, si := float32(math.Cos(ang)), float32(math.Sin(ang))
				cs[s*Dh+off+2*j], cs[s*Dh+off+2*j+1] = c, c
				sn[s*Dh+off+2*j], sn[s*Dh+off+2*j+1] = si, si
			}
			off += d
		}
	}
	c, err := tensor.New(cs, []int{1, S, 1, Dh}, dev)
	if err != nil {
		return nil, nil, err
	}
	s, err := tensor.New(sn, []int{1, S, 1, Dh}, dev)
	return c, s, err
}

// applyFluxRoPE rotates x (B, S, H, Dh) in interleaved pairs:
// x·cos + rot(x)·sin with rot(x)[2i] = −x[2i+1], rot(x)[2i+1] = x[2i].
func applyFluxRoPE(x, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	B, S, H, Dh := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	p, err := xc.Reshape(B, S, H, Dh/2, 2)
	if err != nil {
		return nil, err
	}
	even, err := p.Narrow(4, 0, 1)
	if err != nil {
		return nil, err
	}
	odd, err := p.Narrow(4, 1, 1)
	if err != nil {
		return nil, err
	}
	// Contiguous first: the CUDA neg kernel takes contiguous inputs only.
	if odd, err = odd.Contiguous(); err != nil {
		return nil, err
	}
	nodd, err := ops.Neg(odd)
	if err != nil {
		return nil, err
	}
	rot, err := ops.Concat([]*tensor.Tensor{nodd, even}, 4)
	if err != nil {
		return nil, err
	}
	if rot, err = rot.Reshape(B, S, H, Dh); err != nil {
		return nil, err
	}
	a, err := ops.Mul(xc, cos)
	if err != nil {
		return nil, err
	}
	b, err := ops.Mul(rot, sin)
	if err != nil {
		return nil, err
	}
	return ops.Add(a, b)
}

// qkv projects x (B, S, D) to RMS-normed q, k and v (B, S, H, Dh).
func (a *fluxAttn) qkv(x *tensor.Tensor, H, Dh int) (q, k, v *tensor.Tensor, err error) {
	B, S := x.Dim(0), x.Dim(1)
	// On 16-bit-compute layers (Mixed16 on CUDA) round x once for all three.
	xr, err := a.Q.Mixed16Input(x)
	if err != nil {
		return nil, nil, nil, err
	}
	proj := func(l *nn.Linear, n *nn.RMSNorm) (*tensor.Tensor, error) {
		var y *tensor.Tensor
		var err error
		if xr != nil && l.Mixed16 && l.W.DType() == xr.DType() {
			y, err = l.ForwardMixed16(xr)
		} else {
			y, err = l.Forward(x)
		}
		if err != nil {
			return nil, err
		}
		if y, err = y.Reshape(B, S, H, Dh); err != nil {
			return nil, err
		}
		if n != nil {
			return n.Forward(y)
		}
		return y, nil
	}
	if q, err = proj(a.Q, a.NormQ); err != nil {
		return
	}
	if k, err = proj(a.K, a.NormK); err != nil {
		return
	}
	v, err = proj(a.V, nil)
	return
}

// attend runs RoPE + softmax(q·kᵀ/√Dh)·v over (B, S, H, Dh) inputs and
// returns (B, S, H·Dh).
func attend(q, k, v, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	return attendOpt(q, k, v, cos, sin, false)
}

// attendOpt is attend; with bf16 the attention itself runs on BF16 tensor
// cores where ops.FlashAttentionBF16 applies (q, k, v rounded to BF16 after
// RoPE, F32 out), for models that run at 16 bits upstream (Mixed16
// linears on CUDA). Elsewhere it is attend.
func attendOpt(q, k, v, cos, sin *tensor.Tensor, bf16 bool) (*tensor.Tensor, error) {
	var err error
	if q, err = applyFluxRoPE(q, cos, sin); err != nil {
		return nil, err
	}
	if k, err = applyFluxRoPE(k, cos, sin); err != nil {
		return nil, err
	}
	return attendRotated(q, k, v, bf16)
}

// attendRotated is attendOpt after RoPE.
func attendRotated(q, k, v *tensor.Tensor, bf16 bool) (*tensor.Tensor, error) {
	B, S, H, Dh := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	var err error
	perm := func(t *tensor.Tensor) (*tensor.Tensor, error) { return autograd.Permute(t, 0, 2, 1, 3) }
	if fluxDebug != nil {
		for name, t := range map[string]*tensor.Tensor{"q_rope": q, "k_rope": k, "v_in": v} {
			if p, err := t.Permute(0, 2, 1, 3); err == nil {
				if p, err = p.Contiguous(); err == nil {
					fluxDebug(name, p)
				}
			}
		}
	}
	if bf16 && !q.RequiresGrad() && device.IsCUDA(q.Device()) { // Mixed16 is CUDA's (Metal has the kernel too)
		if o, ok, err := attendBF16(q, k, v); err != nil || ok {
			return o, err
		}
	}
	if q, err = perm(q); err != nil {
		return nil, err
	}
	if k, err = perm(k); err != nil {
		return nil, err
	}
	if v, err = perm(v); err != nil {
		return nil, err
	}
	o, err := nn.SDPA(q, k, v, nil)
	if err != nil {
		return nil, err
	}
	if fluxDebug != nil {
		if c, err := o.Contiguous(); err == nil {
			fluxDebug("sdpa_out", c) // (B, H, S, Dh)
		}
	}
	if o, err = perm(o); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	return o.Reshape(B, S, H*Dh)
}

// attendBF16 runs attention for (B, S, H, Dh) q, k (rotated) and v on
// BF16 tensor cores: cast, (B, H, S, Dh), ops.FlashAttentionBF16, back to
// (B, S, H·Dh) F32. ok is false (and nothing is done) where the kernel does
// not apply.
func attendBF16(q, k, v *tensor.Tensor) (*tensor.Tensor, bool, error) {
	B, S, H, Dh := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	var x, hm [3]*tensor.Tensor
	for i, t := range []*tensor.Tensor{q, k, v} {
		c, err := ops.Cast(t, dtype.BF16)
		if err != nil {
			return nil, false, err
		}
		x[i] = c
		if hm[i], err = c.Permute(0, 2, 1, 3); err != nil { // views, for the OK check
			return nil, false, err
		}
	}
	if k.Dim(1) != S { // more keys than queries (OmniTry's person row)
		if !ops.FlashAttentionBF16CrossOK(x[0], x[1], x[2]) {
			return nil, false, nil
		}
	} else if !ops.FlashAttentionBF16OK(hm[0], hm[1], hm[2]) {
		return nil, false, nil
	}
	// The kernel reads and writes (B, S, H, Dh) directly: no permute copies.
	o, err := ops.FlashAttentionBF16SeqMajor(x[0], x[1], x[2], false)
	if err != nil {
		return nil, false, err
	}
	o, err = o.Reshape(B, S, H*Dh)
	return o, true, err
}

// modulation is linear(silu(temb)) split into n (B, 1, D) chunks.
func modulation(l *nn.Linear, stemb *tensor.Tensor, n int) ([]*tensor.Tensor, error) {
	e, err := l.Forward(stemb)
	if err != nil {
		return nil, err
	}
	B, D := e.Dim(0), e.Dim(1)/n
	out := make([]*tensor.Tensor, n)
	for i := range n {
		c, err := e.Narrow(1, i*D, D)
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		if out[i], err = c.Reshape(B, 1, D); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// modulate is LayerNorm(x) (no affine, eps 1e-6) · (1 + scale) + shift.
func (m *FluxTransformer) modulate(x, shift, scale *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := ops.LayerNorm(x, m.ones, m.zeros, 1e-6)
	if err != nil {
		return nil, err
	}
	s1, err := ops.Add(scale, m.ones)
	if err != nil {
		return nil, err
	}
	if n, err = ops.Mul(n, s1); err != nil {
		return nil, err
	}
	return ops.Add(n, shift)
}

func gateAdd(x, gate, y *tensor.Tensor) (*tensor.Tensor, error) {
	g, err := ops.Mul(gate, y)
	if err != nil {
		return nil, err
	}
	return ops.Add(x, g)
}

func mlp(l1, l2 *nn.Linear, x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := l1.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Gelu(h); err != nil { // tanh approximation
		return nil, err
	}
	return l2.Forward(h)
}

// FluxInputs are one transformer call's inputs.
type FluxInputs struct {
	Image    *tensor.Tensor // (B, S_img, in_channels·patch²) packed latents
	Text     *tensor.Tensor // (B, S_txt, joint_attention_dim) T5 states
	Pooled   *tensor.Tensor // (B, pooled_projection_dim) CLIP pooled
	Timestep []float32      // B values in [0, 1] (scaled by 1000 inside)
	Guidance []float32      // B values, nil without guidance_embeds
	ImgIDs   []float32      // (S_img, axes) position ids
	TxtIDs   []float32      // (S_txt, axes)
	// Control is a ControlNet's packed control latents (ControlNetForward).
	Control *tensor.Tensor
	// ControlDouble / ControlSingle are a ControlNet's residuals, added to
	// the image tokens after each double / single block (block i takes
	// residual i / ceil(blocks / residuals); with ControlRepeat, i mod
	// residuals, as for XLabs' nets).
	ControlDouble, ControlSingle []*tensor.Tensor
	ControlRepeat                bool
	// IPTokens are an attached IP-Adapter's image tokens (B, N,
	// joint_attention_dim) (SetIPAdapter; IPAdapter.EncodeTokens); nil leaves the
	// adapter out of this call.
	IPTokens *tensor.Tensor
}

// fluxCtl collects a ControlNet's projected block outputs.
type fluxCtl struct {
	scale          *tensor.Tensor
	double, single []*tensor.Tensor
}

func (c *fluxCtl) add(l *nn.Linear, x *tensor.Tensor, list *[]*tensor.Tensor) error {
	y, err := l.Forward(x)
	if err != nil {
		return err
	}
	if y, err = ops.Mul(y, c.scale); err != nil {
		return err
	}
	*list = append(*list, y)
	return nil
}

// controlAt is the residual block i of n takes (diffusers' interval_control).
func controlAt(res []*tensor.Tensor, i, n int, repeat bool) *tensor.Tensor {
	if len(res) == 0 {
		return nil
	}
	if repeat {
		return res[i%len(res)]
	}
	return res[i/int(math.Ceil(float64(n)/float64(len(res))))]
}

// imageTokens is the image part of the joint sequence h (after St text
// tokens).
func imageTokens(h *tensor.Tensor, St int) (*tensor.Tensor, error) {
	return h.Narrow(1, St, h.Dim(1)-St)
}

// addImage adds r to the image tokens of the joint sequence h.
func addImage(h, r *tensor.Tensor, St int) (*tensor.Tensor, error) {
	txt, err := h.Narrow(1, 0, St)
	if err != nil {
		return nil, err
	}
	img, err := imageTokens(h, St)
	if err != nil {
		return nil, err
	}
	if img, err = ops.Add(img, r); err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{txt, img}, 1)
}

// Forward predicts the flow-matching velocity (B, S_img, out_channels·patch²).
func (m *FluxTransformer) Forward(in FluxInputs) (*tensor.Tensor, error) {
	if m.CtlXEmbed != nil {
		return nil, fmt.Errorf("flux: a ControlNet runs ControlNetForward")
	}
	return m.forward(in, nil)
}

// ControlNetForward is FluxControlNetModel.forward: the residuals of the
// double and single blocks (their image tokens through the controlnet_*
// projections, times scale), for the transformer's
// FluxInputs.ControlDouble / ControlSingle.
func (m *FluxTransformer) ControlNetForward(in FluxInputs, scale float32) ([]*tensor.Tensor, []*tensor.Tensor, error) {
	if m.CtlXEmbed == nil {
		return nil, nil, fmt.Errorf("flux: not a ControlNet")
	}
	if in.Control == nil {
		return nil, nil, fmt.Errorf("flux controlnet: no control latents")
	}
	sc, err := tensor.New([]float32{scale}, []int{1}, in.Image.Device())
	if err != nil {
		return nil, nil, err
	}
	c := &fluxCtl{scale: sc}
	_, err = m.forward(in, c)
	return c.double, c.single, err
}

// forward runs the transformer, or (c set) the ControlNet into c.
func (m *FluxTransformer) forward(in FluxInputs, c *fluxCtl) (*tensor.Tensor, error) {
	St := in.Text.Dim(1)
	x, ctx, stemb, cos, sin, err := m.embedInputs(in)
	if err != nil {
		return nil, err
	}
	if c != nil {
		e, err := m.CtlXEmbed.Forward(in.Control)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, e); err != nil {
			return nil, err
		}
		if x.DType() != dtype.F32 {
			if c.scale, err = ops.Cast(c.scale, x.DType()); err != nil {
				return nil, err
			}
		}
	}
	// afterDouble / afterSingle apply a ControlNet's residual, or record
	// the ControlNet's projected block output.
	afterDouble := func(i int) error {
		if c != nil {
			return c.add(m.CtlDouble[i], x, &c.double)
		}
		if r := controlAt(in.ControlDouble, i, m.Cfg.NumLayers, in.ControlRepeat); r != nil {
			var err error
			x, err = ops.Add(x, r)
			return err
		}
		return nil
	}
	var h *tensor.Tensor
	afterSingle := func(i int) error {
		if c != nil {
			img, err := imageTokens(h, St)
			if err != nil {
				return err
			}
			return c.add(m.CtlSingle[i], img, &c.single)
		}
		if r := controlAt(in.ControlSingle, i, m.Cfg.NumSingleLayers, false); r != nil {
			var err error
			h, err = addImage(h, r, St)
			return err
		}
		return nil
	}
	var ipTok *tensor.Tensor
	if m.ip != nil && in.IPTokens != nil && c == nil {
		ipTok = in.IPTokens
	} else if in.IPTokens != nil && c == nil {
		return nil, fmt.Errorf("flux: IPTokens without an attached IP-Adapter")
	}
	if m.stream != nil {
		err = m.stream.double.Each(seq(m.Cfg.NumLayers), func(i int, b *fluxDoubleBlock) error {
			if i == 0 {
				m.firstDouble = b
			}
			x, ctx, err = m.doubleBlock(b, i, x, ctx, stemb, cos, sin, ipTok)
			if err == nil {
				err = afterDouble(i)
			}
			if err == nil && m.Trace != nil {
				err = m.Trace("double", i, x, ctx)
			}
			return err
		})
	} else {
		for i, b := range m.Double {
			if i == 0 {
				m.firstDouble = b
			}
			if x, ctx, err = m.doubleBlock(b, i, x, ctx, stemb, cos, sin, ipTok); err != nil {
				err = fmt.Errorf("flux: double block %d: %w", i, err)
				break
			}
			if err = afterDouble(i); err != nil {
				break
			}
			if m.Trace != nil {
				if err = m.Trace("double", i, x, ctx); err != nil {
					break
				}
			}
		}
	}
	if err != nil {
		return nil, err
	}
	if h, err = ops.Concat([]*tensor.Tensor{ctx, x}, 1); err != nil {
		return nil, err
	}
	if m.stream != nil {
		err = m.stream.single.Each(seq(m.Cfg.NumSingleLayers), func(i int, b *fluxSingleBlock) error {
			h, err = m.singleBlock(b, h, stemb, cos, sin)
			if err == nil {
				err = afterSingle(i)
			}
			if err == nil && m.Trace != nil {
				err = m.Trace("single", i, h, nil)
			}
			return err
		})
	} else {
		for i, b := range m.Single {
			if h, err = m.singleBlock(b, h, stemb, cos, sin); err != nil {
				err = fmt.Errorf("flux: single block %d: %w", i, err)
				break
			}
			if err = afterSingle(i); err != nil {
				break
			}
			if m.Trace != nil {
				if err = m.Trace("single", i, h, nil); err != nil {
					break
				}
			}
		}
	}
	if err != nil {
		return nil, err
	}
	if c != nil {
		return nil, nil
	}
	return m.finishOutput(h, St, stemb)
}

// finishOutput is the final norm and projection of the joint sequence h's
// image tokens (after St text tokens).
func (m *FluxTransformer) finishOutput(h *tensor.Tensor, St int, stemb *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := h.Narrow(1, St, h.Dim(1)-St)
	if err != nil {
		return nil, err
	}
	mod, err := modulation(m.NormOut, stemb, 2) // scale, shift (in that order)
	if err != nil {
		return nil, err
	}
	if x, err = m.modulate(x, mod[1], mod[0]); err != nil {
		return nil, err
	}
	return m.ProjOut.Forward(x)
}

// embedInputs is the transformer's input side: the image tokens x
// (x_embedder), the text tokens ctx, SiLU(temb) and the RoPE tables.
func (m *FluxTransformer) embedInputs(in FluxInputs) (x, ctx, stemb, cos, sin *tensor.Tensor, err error) {
	dev := in.Image.Device()
	St := in.Text.Dim(1)
	if x, err = m.XEmbed.Forward(in.Image); err != nil {
		return
	}
	ctx, err = m.ContextEmbed.Forward(in.Text)
	if err != nil {
		return nil, nil, nil, nil, nil, err
	}
	// temb = time(t·1000) [+ guidance(g·1000)] + text(pooled)
	embed := func(vals []float32, l1, l2 *nn.Linear) (*tensor.Tensor, error) {
		s := make([]float32, len(vals))
		for i, v := range vals {
			s[i] = v * 1000
		}
		p, err := timestepEmbedding(s, dev)
		if err != nil {
			return nil, err
		}
		return mlpSiLU(l1, l2, p)
	}
	temb, err := embed(in.Timestep, m.TimeL1, m.TimeL2)
	if err != nil {
		return nil, nil, nil, nil, nil, err
	}
	if m.GuideL1 != nil {
		if in.Guidance == nil {
			return nil, nil, nil, nil, nil, fmt.Errorf("flux: the model embeds guidance; FluxInputs.Guidance is nil")
		}
		g, err := embed(in.Guidance, m.GuideL1, m.GuideL2)
		if err != nil {
			return nil, nil, nil, nil, nil, err
		}
		if temb, err = ops.Add(temb, g); err != nil {
			return nil, nil, nil, nil, nil, err
		}
	}
	if m.TextL1 != nil {
		pt, err := mlpSiLU(m.TextL1, m.TextL2, in.Pooled)
		if err != nil {
			return nil, nil, nil, nil, nil, err
		}
		if temb, err = ops.Add(temb, pt); err != nil {
			return nil, nil, nil, nil, nil, err
		}
	}
	stemb, err = ops.SiLU(temb)
	if err != nil {
		return nil, nil, nil, nil, nil, err
	}
	if fluxDebug != nil {
		fluxDebug("x_embed", x)
		fluxDebug("ctx_embed", ctx)
		fluxDebug("temb", temb)
	}
	ids := append(append([]float32{}, in.TxtIDs...), in.ImgIDs...)
	cos, sin, err = m.fluxRoPE(ids, St+x.Dim(1), dev)
	if err != nil {
		return nil, nil, nil, nil, nil, err
	}

	return x, ctx, stemb, cos, sin, nil
}

func mlpSiLU(l1, l2 *nn.Linear, x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := l1.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return l2.Forward(h)
}

// fluxDebug, when set (tests), sees named intermediates of the first
// double block and the embeddings feeding it.
var fluxDebug func(name string, t *tensor.Tensor)

// doubleBlock runs double block b (index i); ipTok, when set, are the
// attached IP-Adapter's image tokens.
func (m *FluxTransformer) doubleBlock(b *fluxDoubleBlock, i int, x, ctx, stemb, cos, sin, ipTok *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	H, Dh := m.Cfg.NumHeads, m.Cfg.HeadDim
	St := ctx.Dim(1)
	dbg := func(name string, t *tensor.Tensor) {
		if fluxDebug != nil && b == m.firstDouble {
			fluxDebug(name, t)
		}
	}
	mi, err := m.imageModulation(b.Norm1, stemb) // shift, scale, gate (attn); shift, scale, gate (mlp)
	if err != nil {
		return nil, nil, err
	}
	mc, err := modulation(b.Norm1Ctx, stemb, 6)
	if err != nil {
		return nil, nil, err
	}
	nx, err := m.modulate(x, mi[0], mi[1])
	if err != nil {
		return nil, nil, err
	}
	nc, err := m.modulate(ctx, mc[0], mc[1])
	if err != nil {
		return nil, nil, err
	}
	dbg("norm1", nx)
	dbg("norm1_ctx", nc)
	if fluxDebug != nil {
		if q, err := b.Img.Q.Forward(nx); err == nil {
			dbg("q_img", q)
		}
		if q, err := b.Ctx.Q.Forward(nc); err == nil {
			dbg("q_txt", q)
		}
	}
	qi, ki, vi, err := b.Img.qkv(nx, H, Dh)
	if err != nil {
		return nil, nil, err
	}
	qc, kc, vc, err := b.Ctx.qkv(nc, H, Dh)
	if err != nil {
		return nil, nil, err
	}
	if fluxDebug != nil {
		dbg("w_norm_q", b.Img.NormQ.Weight)
	}
	if fluxDebug != nil { // (B, S, H, Dh) → diffusers' (B, H, S, Dh)
		for name, t := range map[string]*tensor.Tensor{"qn_img": qi, "kn_img": ki, "qn_txt": qc, "v_img": vi} {
			if p, err := t.Permute(0, 2, 1, 3); err == nil {
				if p, err = p.Contiguous(); err == nil {
					dbg(name, p)
				}
			}
		}
	}
	cat := func(c, i *tensor.Tensor) (*tensor.Tensor, error) { return ops.Concat([]*tensor.Tensor{c, i}, 1) }
	q, err := cat(qc, qi)
	if err != nil {
		return nil, nil, err
	}
	k, err := cat(kc, ki)
	if err != nil {
		return nil, nil, err
	}
	v, err := cat(vc, vi)
	if err != nil {
		return nil, nil, err
	}
	o, err := m.attendPair(q, k, v, cos, sin, b.Img.Q.Mixed16) // BF16 flash attention under Mixed16
	if err != nil {
		return nil, nil, err
	}
	oc, err := o.Narrow(1, 0, St)
	if err != nil {
		return nil, nil, err
	}
	oi, err := o.Narrow(1, St, o.Dim(1)-St)
	if err != nil {
		return nil, nil, err
	}
	if fluxDebug != nil {
		if c, err := oi.Contiguous(); err == nil {
			dbg("core_img", c)
		}
		if c, err := oc.Contiguous(); err == nil {
			dbg("core_txt", c)
		}
	}
	if oi, err = b.Out.Forward(oi); err != nil {
		return nil, nil, err
	}
	if oc, err = b.CtxOut.Forward(oc); err != nil {
		return nil, nil, err
	}
	dbg("attn_img", oi)
	dbg("attn_txt", oc)
	stream := func(h, o *tensor.Tensor, md []*tensor.Tensor, f1, f2 *nn.Linear, name string) (*tensor.Tensor, error) {
		h, err := gateAdd(h, md[2], o)
		if err != nil {
			return nil, err
		}
		n, err := m.modulate(h, md[3], md[4])
		if err != nil {
			return nil, err
		}
		f, err := mlp(f1, f2, n)
		if err != nil {
			return nil, err
		}
		dbg(name, f)
		return gateAdd(h, md[5], f)
	}
	if x, err = stream(x, oi, mi, b.FF1, b.FF2, "ff_img"); err != nil {
		return nil, nil, err
	}
	if ipTok != nil {
		ip, err := m.ipAttention(i, qi, ipTok)
		if err != nil {
			return nil, nil, fmt.Errorf("ip-adapter: %w", err)
		}
		if ip, err = ipCast(ip, x.DType()); err != nil {
			return nil, nil, err
		}
		if x, err = ops.Add(x, ip); err != nil {
			return nil, nil, err
		}
	}
	if ctx, err = stream(ctx, oc, mc, b.CtxFF1, b.CtxFF2, "ff_txt"); err != nil {
		return nil, nil, err
	}
	return x, ctx, nil
}

func (m *FluxTransformer) singleBlock(b *fluxSingleBlock, h, stemb, cos, sin *tensor.Tensor) (*tensor.Tensor, error) {
	md, err := modulation(b.Norm, stemb, 3) // shift, scale, gate
	if err != nil {
		return nil, err
	}
	n, err := m.modulate(h, md[0], md[1])
	if err != nil {
		return nil, err
	}
	mlpH, err := b.ProjMLP.Forward(n)
	if err != nil {
		return nil, err
	}
	if mlpH, err = ops.Gelu(mlpH); err != nil {
		return nil, err
	}
	q, k, v, err := b.Attn.qkv(n, m.Cfg.NumHeads, m.Cfg.HeadDim)
	if err != nil {
		return nil, err
	}
	a, err := m.attendPair(q, k, v, cos, sin, b.Attn.Q.Mixed16)
	if err != nil {
		return nil, err
	}
	cat, err := ops.Concat([]*tensor.Tensor{a, mlpH}, 2)
	if err != nil {
		return nil, err
	}
	o, err := b.ProjOut.Forward(cat)
	if err != nil {
		return nil, err
	}
	return gateAdd(h, md[2], o)
}

// LoadFluxTransformer loads a diffusers FluxTransformer2DModel from a
// directory holding config.json and its safetensors (a pipeline's
// `transformer/` folder) at F32 on dev.
func LoadFluxTransformer(dir string, dev device.Device) (*FluxTransformer, error) {
	return LoadFluxTransformerOpts(dir, dev, FluxTransformerLoadOptions{})
}

// seq is 0 .. n-1.
func seq(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = i
	}
	return s
}

// LoadFluxTransformerOpts is LoadFluxTransformer with options.
func LoadFluxTransformerOpts(dir string, dev device.Device, o FluxTransformerLoadOptions) (*FluxTransformer, error) {
	cfg, err := FluxConfigAt(dir)
	if err != nil {
		return nil, err
	}
	var hf map[string]*tensor.Tensor
	if st, serr := os.Stat(dir); serr == nil && !st.IsDir() {
		if strings.HasSuffix(strings.ToLower(dir), ".gguf") {
			hf, err = loadFluxGGUF(dir)
		} else {
			hf, err = loadFluxSingleFile(dir)
		}
	} else {
		hf, err = loadCheckpointTensors(dir)
	}
	if err != nil {
		return nil, err
	}
	return fluxFromTensors(cfg, hf, dev, o)
}

// fluxFromTensors builds the transformer from a diffusers-named state dict.
func fluxFromTensors(cfg FluxConfig, hf map[string]*tensor.Tensor, dev device.Device, o FluxTransformerLoadOptions) (*FluxTransformer, error) {
	if o.ControlNet {
		if o.Stream {
			return nil, fmt.Errorf("flux controlnet: streamed blocks not supported")
		}
		for k := range hf {
			if strings.HasPrefix(k, "input_hint_block.") || strings.HasPrefix(k, "controlnet_mode_embedder.") {
				return nil, fmt.Errorf("flux controlnet: %s (XLabs hint block / union modes) not supported", k)
			}
		}
		cfg.controlNet = true
	}
	full := cfg
	if o.Stream { // the blocks are built per forward pass instead
		cfg.NumLayers, cfg.NumSingleLayers = 0, 0
	}
	// (m.Cfg keeps the constructor's defaults: patch size, out channels,
	// rope axes for a config without axes_dims_rope, as FLUX.1's.)
	mode := fluxWeightsF32
	switch {
	case o.KeepFP8 && checkpointIsFP8(hf):
		mode = fluxWeightsFP8
	case checkpointIsQuantized(hf):
		mode = fluxWeightsPlaceholder
	}
	m, err := newFluxTransformer(cfg, dev, mode)
	if err != nil {
		return nil, err
	}
	m.Cfg.NumLayers, m.Cfg.NumSingleLayers = full.NumLayers, full.NumSingleLayers
	var lerr error
	lin := func(l *nn.Linear, name string) {
		if lerr == nil {
			lerr = loadFluxLinear(l, hf, name, dev, false)
		}
	}
	norm := func(n *nn.RMSNorm, name string) {
		if lerr == nil {
			lerr = copyExactCast(n.Weight, hf, name+".weight")
		}
	}
	lin(m.XEmbed, "x_embedder")
	lin(m.ContextEmbed, "context_embedder")
	lin(m.TimeL1, "time_text_embed.timestep_embedder.linear_1")
	lin(m.TimeL2, "time_text_embed.timestep_embedder.linear_2")
	if m.GuideL1 != nil {
		lin(m.GuideL1, "time_text_embed.guidance_embedder.linear_1")
		lin(m.GuideL2, "time_text_embed.guidance_embedder.linear_2")
	}
	if m.TextL1 != nil {
		lin(m.TextL1, "time_text_embed.text_embedder.linear_1")
		lin(m.TextL2, "time_text_embed.text_embedder.linear_2")
	}
	for i, b := range m.Double {
		loadFluxDouble(b, i, lin, norm)
	}
	for i, b := range m.Single {
		loadFluxSingle(b, i, lin, norm)
	}
	if o.ControlNet {
		lin(m.CtlXEmbed, "controlnet_x_embedder")
		for i, l := range m.CtlDouble {
			lin(l, fmt.Sprintf("controlnet_blocks.%d", i))
		}
		for i, l := range m.CtlSingle {
			lin(l, fmt.Sprintf("controlnet_single_blocks.%d", i))
		}
	} else {
		lin(m.NormOut, "norm_out.linear")
		lin(m.ProjOut, "proj_out")
	}
	if lerr != nil {
		return nil, fmt.Errorf("LoadFluxTransformer: %w", lerr)
	}
	if o.Stream {
		if err := m.streamBlocks(hf, dev, o.Slots, mode); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// checkpointIsFP8 reports whether the 2-D weights are F8E4M3 (most of
// them: a renamed single file widens a few small ones).
func checkpointIsFP8(hf map[string]*tensor.Tensor) bool {
	n, f8 := 0, 0
	for name, t := range hf {
		if t.Rank() == 2 && strings.HasSuffix(name, ".weight") {
			n++
			if t.DType() == dtype.F8E4M3 {
				f8++
			}
		}
	}
	return n > 0 && 2*f8 > n
}

// streamBlocks sets the transformer up to build its blocks from hf on
// demand (FluxTransformerLoadOptions.Stream).
func (m *FluxTransformer) streamBlocks(hf map[string]*tensor.Tensor, dev device.Device, slots int, mode fluxWeightMode) error {
	if slots <= 0 {
		slots = 2
	}
	D := m.Cfg.inner()
	s := &fluxStream{hf: hf, dev: dev, mode: mode}
	s.wdt, s.mixed = nn.WeightStorage(D)
	build := func(f func(lin func(*nn.Linear, string), norm func(*nn.RMSNorm, string))) error {
		var lerr error
		lin := func(l *nn.Linear, name string) { // keep: read again every pass
			if lerr == nil {
				lerr = loadFluxLinear(l, hf, name, dev, true)
			}
		}
		norm := func(n *nn.RMSNorm, name string) {
			if lerr == nil {
				lerr = copyExactCastKeep(n.Weight, hf, name+".weight")
			}
		}
		f(lin, norm)
		return lerr
	}
	var err error
	s.double, err = nn.NewExpertCache(slots, func(i int) (*fluxDoubleBlock, error) {
		var cerr error
		lin, rms := s.blockBuilders(m.Cfg.HeadDim, &cerr)
		b := newFluxDouble(D, lin, rms)
		if cerr != nil {
			return nil, cerr
		}
		if err := build(func(lin func(*nn.Linear, string), norm func(*nn.RMSNorm, string)) { loadFluxDouble(b, i, lin, norm) }); err != nil {
			return nil, fmt.Errorf("flux: double block %d: %w", i, err)
		}
		for _, u := range s.loras {
			if err := applyFluxLoRA(u.ad, u.strength, b.linears(i), s.dev); err != nil {
				return nil, err
			}
		}
		return b, nil
	})
	if err != nil {
		return err
	}
	s.single, err = nn.NewExpertCache(slots, func(i int) (*fluxSingleBlock, error) {
		var cerr error
		lin, rms := s.blockBuilders(m.Cfg.HeadDim, &cerr)
		b := newFluxSingle(D, lin, rms)
		if cerr != nil {
			return nil, cerr
		}
		if err := build(func(lin func(*nn.Linear, string), norm func(*nn.RMSNorm, string)) { loadFluxSingle(b, i, lin, norm) }); err != nil {
			return nil, fmt.Errorf("flux: single block %d: %w", i, err)
		}
		for _, u := range s.loras {
			if err := applyFluxLoRA(u.ad, u.strength, b.linears(i), s.dev); err != nil {
				return nil, err
			}
		}
		return b, nil
	})
	if err != nil {
		return err
	}
	m.stream = s
	return nil
}

func loadFluxDouble(b *fluxDoubleBlock, i int, lin func(*nn.Linear, string), norm func(*nn.RMSNorm, string)) {
	{
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		lin(b.Norm1, p+"norm1.linear")
		lin(b.Norm1Ctx, p+"norm1_context.linear")
		lin(b.Img.Q, p+"attn.to_q")
		lin(b.Img.K, p+"attn.to_k")
		lin(b.Img.V, p+"attn.to_v")
		norm(b.Img.NormQ, p+"attn.norm_q")
		norm(b.Img.NormK, p+"attn.norm_k")
		lin(b.Ctx.Q, p+"attn.add_q_proj")
		lin(b.Ctx.K, p+"attn.add_k_proj")
		lin(b.Ctx.V, p+"attn.add_v_proj")
		norm(b.Ctx.NormQ, p+"attn.norm_added_q")
		norm(b.Ctx.NormK, p+"attn.norm_added_k")
		lin(b.Out, p+"attn.to_out.0")
		lin(b.CtxOut, p+"attn.to_add_out")
		lin(b.FF1, p+"ff.net.0.proj")
		lin(b.FF2, p+"ff.net.2")
		lin(b.CtxFF1, p+"ff_context.net.0.proj")
		lin(b.CtxFF2, p+"ff_context.net.2")
	}
}

func loadFluxSingle(b *fluxSingleBlock, i int, lin func(*nn.Linear, string), norm func(*nn.RMSNorm, string)) {
	{
		p := fmt.Sprintf("single_transformer_blocks.%d.", i)
		lin(b.Norm, p+"norm.linear")
		lin(b.Attn.Q, p+"attn.to_q")
		lin(b.Attn.K, p+"attn.to_k")
		lin(b.Attn.V, p+"attn.to_v")
		norm(b.Attn.NormQ, p+"attn.norm_q")
		norm(b.Attn.NormK, p+"attn.norm_k")
		lin(b.ProjMLP, p+"proj_mlp")
		lin(b.ProjOut, p+"proj_out")
	}
}
