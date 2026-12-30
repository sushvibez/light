package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// VoiceIsolator is Inworld's voice isolator (inworld/voice-isolator-v1.5 and
// inworld/voice-isolator, Apache 2.0; package inworld-voice-isolation): a
// band-split dual-path network over the 48 kHz STFT (n_fft 2048, hop 480).
// Each frame's spectrum is cut into 46 bands, one 512-wide token per band
// and frame; seven blocks alternate time attention (rotary positions,
// exclusive self attention) then attention across bands, and bidirectional
// Mamba along time then across bands; per-band heads give a bounded complex
// mask and a bounded residual per bin, added to the input spectrum.
//
// This port runs the offline (two-sided) checkpoints at their speech
// policies: foreground (the main speaker) and both (everyone speaking) of
// v1.5, and v1's single policy. The vocals branch of v1.5 and the causal
// realtime checkpoint are not ported.
type VoiceIsolator struct {
	Cfg     VoiceIsolatorConfig
	Edges   [][2]int
	Enc     []vibBandEncoder
	BandEmb *tensor.Tensor // (bands, 1, width)
	Policy  *tensor.Tensor // (policies, width) or nil
	Blocks  []vibBlock
	Decoder vibDecoder

	policy int
	window []float64
}

// VoiceIsolatorConfig is the architecture stored in the checkpoint's
// safetensors metadata.
type VoiceIsolatorConfig struct {
	Width           int      `json:"width"`
	BlockTypes      []string `json:"block_types"`
	NumHeads        int      `json:"num_heads"`
	NFFT            int      `json:"n_fft"`
	Hop             int      `json:"hop_length"`
	SampleRate      int      `json:"sample_rate"`
	BandPlan        [][2]int `json:"band_plan"`
	CorrectionBound float64  `json:"correction_bound"`
	ChunkSeconds    float64  `json:"chunk_seconds"`
	OverlapSeconds  float64  `json:"overlap_seconds"`
	Exclusive       bool     `json:"exclusive_self_attention"`
	ExclusiveAxes   string   `json:"exclusive_axes"`
	MambaState      int      `json:"mamba_state"`
	MambaConv       int      `json:"mamba_conv"`
	MambaExpand     int      `json:"mamba_expand"`
	Causal          bool     `json:"causal"`
	DualMode        bool     `json:"dual_mode"`
	PolicyKnob      bool     `json:"voice_policy_knob"`
	VocalsBranch    bool     `json:"vocals_gated_branch"`
	ModeFilm        bool     `json:"mode_film"`
	OfflinePasses   int      `json:"offline_passes"`
	Lookahead       []int    `json:"lookahead_frames_choices"`
	Representation  string   `json:"representation"`
	DecoderType     string   `json:"decoder_type"`
}

// VoiceIsolatorPolicies are the speech policies of a checkpoint with the
// voice-policy knob, in knob order.
var VoiceIsolatorPolicies = []string{"foreground", "both"}

type vibBandEncoder struct {
	Norm *nn.LayerNorm
	Proj *nn.Linear
}

type vibAttnBlock struct {
	// time
	TNorm1, TNorm2 *nn.LayerNorm
	TQKV, TProj    *nn.Linear
	TFF1, TFF2     *nn.Linear
	TExclusive     bool
	// bands
	BNorm1, BNorm2 *nn.LayerNorm
	BQKV, BOut     *nn.Linear
	BFF1, BFF2     *nn.Linear
	BExclusive     bool
}

type vibMamba struct {
	In, X, DT, Out *nn.Linear
	ConvW, ConvB   *tensor.Tensor // (E, K), (E,)
	Coef           *tensor.Tensor // (E, N+2)
	op             ops.Mamba
}

type vibBiMamba struct {
	Fwd, Bwd *vibMamba
	Proj     *nn.Linear
	Norm     *nn.LayerNorm
}

type vibBlock struct {
	attn       *vibAttnBlock
	time, freq *vibBiMamba
}

type vibDecoder struct {
	Scale, Shift *tensor.Tensor // (width,) from the condition on controls (1, 0)
	Heads        []vibHead
}

type vibHead struct {
	Norm     *nn.LayerNorm
	FC1, FC2 *nn.Linear
}

// VoiceIsolatorBandEdges are the [start, end) bins of the bands.
func VoiceIsolatorBandEdges(cfg VoiceIsolatorConfig) [][2]int {
	nBins := cfg.NFFT/2 + 1
	hz := float64(cfg.SampleRate) / float64(cfg.NFFT)
	var edges [][2]int
	start := 0
	for _, p := range cfg.BandPlan {
		width := max(1, int(math.RoundToEven(float64(p[0])/hz)))
		upto := min(nBins, int(math.RoundToEven(float64(p[1])/hz)))
		for start < upto {
			end := min(start+width, upto)
			edges = append(edges, [2]int{start, end})
			start = end
		}
	}
	if start < nBins {
		edges = append(edges, [2]int{start, nBins})
	}
	return edges
}

// VoiceIsolatorRepo is the default checkpoint (offline, v1.5).
const VoiceIsolatorRepo = "inworld/voice-isolator-v1.5"

// LoadVoiceIsolator loads an offline checkpoint: a Hub repo (its
// denoiser.safetensors), a folder holding one, or the .safetensors file.
func LoadVoiceIsolator(repo string, dev device.Device) (*VoiceIsolator, error) {
	path := repo
	if st, err := os.Stat(repo); err != nil || st.IsDir() {
		p, err := repoFile(repo, "denoiser.safetensors")
		if err != nil {
			return nil, err
		}
		path = p
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	_, meta, err := safetensors.Header(f)
	f.Close()
	if err != nil {
		return nil, err
	}
	// the release's defaults for fields a checkpoint leaves out
	cfg := VoiceIsolatorConfig{Width: 320, NumHeads: 8, NFFT: 2048, Hop: 480, SampleRate: 48000, CorrectionBound: 0.5,
		ChunkSeconds: 12, OverlapSeconds: 2, Exclusive: true, ExclusiveAxes: "time", MambaState: 16, MambaConv: 4,
		MambaExpand: 2, OfflinePasses: 1}
	if err := json.Unmarshal([]byte(meta["config"]), &cfg); err != nil {
		return nil, fmt.Errorf("voice isolator: checkpoint config: %w", err)
	}
	switch {
	case cfg.Width == 0 || cfg.NumHeads == 0 || len(cfg.BandPlan) == 0 || len(cfg.BlockTypes) == 0:
		return nil, fmt.Errorf("voice isolator: %s has no architecture config", path)
	case cfg.Causal || cfg.DualMode || len(cfg.Lookahead) > 0 || cfg.ModeFilm:
		return nil, fmt.Errorf("voice isolator: causal (realtime) checkpoints are not supported yet: use an offline one (%s)", VoiceIsolatorRepo)
	case (cfg.Representation != "" && cfg.Representation != "bands") || (cfg.DecoderType != "" && cfg.DecoderType != "complex_mask_residual"):
		return nil, fmt.Errorf("voice isolator: representation %q / decoder %q not supported", cfg.Representation, cfg.DecoderType)
	case cfg.Width%(2*cfg.NumHeads) != 0:
		return nil, fmt.Errorf("voice isolator: width %d, %d heads", cfg.Width, cfg.NumHeads)
	}
	if cfg.OfflinePasses == 0 {
		cfg.OfflinePasses = 1
	}
	return loadVoiceIsolatorWeights(path, cfg, dev)
}

func loadVoiceIsolatorWeights(path string, cfg VoiceIsolatorConfig, dev device.Device) (*VoiceIsolator, error) {
	idx, err := openSafetensorsIndex([]string{path})
	if err != nil {
		return nil, err
	}
	defer idx.Close()
	W := cfg.Width
	m := &VoiceIsolator{Cfg: cfg, Edges: VoiceIsolatorBandEdges(cfg)}
	var errs []error
	push := func(e error) {
		if e != nil {
			errs = append(errs, e)
		}
	}
	lin := func(name string, in, out int, bias bool) *nn.Linear {
		l, err := nn.NewLinearUninit(in, out, bias, dtype.F32, dev)
		if err != nil {
			push(err)
			return nil
		}
		push(idx.copyInto(l.W, name+".weight"))
		if bias {
			push(idx.copyInto(l.B, name+".bias"))
		}
		return l
	}
	linNamed := func(wName, bName string, in, out int) *nn.Linear {
		l, err := nn.NewLinearUninit(in, out, true, dtype.F32, dev)
		if err != nil {
			push(err)
			return nil
		}
		push(idx.copyInto(l.W, wName))
		push(idx.copyInto(l.B, bName))
		return l
	}
	ln := func(name string, n int) *nn.LayerNorm {
		l, err := nn.NewLayerNorm(n, 1e-5, dev)
		if err != nil {
			push(err)
			return nil
		}
		push(idx.copyInto(l.Gamma, name+".weight"))
		push(idx.copyInto(l.Beta, name+".bias"))
		return l
	}
	load := func(name string) *tensor.Tensor {
		t, err := idx.load(name, dtype.F32, dev)
		push(err)
		return t
	}
	for i, e := range m.Edges {
		p := "encoders." + strconv.Itoa(i)
		n := 2 * (e[1] - e[0])
		m.Enc = append(m.Enc, vibBandEncoder{Norm: ln(p+".0", n), Proj: lin(p+".1", n, W, true)})
	}
	if be := load("band_embedding"); be != nil {
		if m.BandEmb, err = be.Reshape(len(m.Edges), 1, W); err != nil {
			return nil, err
		}
	}
	if cfg.PolicyKnob {
		m.Policy = load("policy_embedding.weight")
	}
	exclTime := cfg.Exclusive && (cfg.ExclusiveAxes == "both" || cfg.ExclusiveAxes == "time")
	exclBand := cfg.Exclusive && (cfg.ExclusiveAxes == "both" || cfg.ExclusiveAxes == "band")
	E := cfg.MambaExpand * W
	R := (W + 15) / 16
	mamba := func(p string) *vibMamba {
		mb := &vibMamba{
			In: lin(p+".in_proj", W, 2*E, false), X: lin(p+".x_proj", E, R+2*cfg.MambaState, false),
			DT: lin(p+".dt_proj", R, E, false), Out: lin(p+".out_proj", E, W, false),
			op: ops.Mamba{Inner: E, State: cfg.MambaState, Rank: R},
		}
		cw := load(p + ".conv1d.weight")
		mb.ConvB = load(p + ".conv1d.bias")
		aLog, dtB, d := load(p+".A_log"), load(p+".dt_proj.bias"), load(p+".D")
		if len(errs) > 0 {
			return mb
		}
		var err error
		if mb.ConvW, err = cw.Reshape(E, cw.Dim(2)); err != nil {
			push(err)
			return mb
		}
		ex, err := ops.Exp(aLog)
		if err != nil {
			push(err)
			return mb
		}
		neg, err := ops.Neg(ex)
		if err != nil {
			push(err)
			return mb
		}
		mb.Coef, err = ops.MambaCoef(neg, dtB, d, dev)
		push(err)
		return mb
	}
	bimamba := func(p string) *vibBiMamba {
		return &vibBiMamba{Fwd: mamba(p + ".forward_blocks"), Bwd: mamba(p + ".backward_blocks"), Proj: lin(p+".output_proj", 2*W, W, true), Norm: ln(p+".norm", W)}
	}
	for i, kind := range cfg.BlockTypes {
		p := "blocks." + strconv.Itoa(i)
		switch kind {
		case "transformer":
			t, b := p+".time_transformer", p+".band_transformer"
			m.Blocks = append(m.Blocks, vibBlock{attn: &vibAttnBlock{
				TNorm1: ln(t+".norm1", W), TNorm2: ln(t+".norm2", W),
				TQKV: lin(t+".attn.qkv", W, 3*W, true), TProj: lin(t+".attn.proj", W, W, true),
				TFF1: lin(t+".ffn.0", W, 4*W, true), TFF2: lin(t+".ffn.3", 4*W, W, true), TExclusive: exclTime,
				BNorm1: ln(b+".norm1", W), BNorm2: ln(b+".norm2", W),
				BQKV: linNamed(b+".self_attn.in_proj_weight", b+".self_attn.in_proj_bias", W, 3*W), BOut: lin(b+".self_attn.out_proj", W, W, true),
				BFF1: lin(b+".linear1", W, 4*W, true), BFF2: lin(b+".linear2", 4*W, W, true), BExclusive: exclBand,
			}})
		case "mamba":
			m.Blocks = append(m.Blocks, vibBlock{time: bimamba(p + ".time_mamba"), freq: bimamba(p + ".freq_mamba")})
		default:
			return nil, fmt.Errorf("voice isolator: block type %q", kind)
		}
	}
	// Decoder: the condition applied to its fixed controls (1, 0).
	cw, cb := load("denoise_decoder.condition.weight"), load("denoise_decoder.condition.bias")
	if len(errs) > 0 {
		return nil, errs[0]
	}
	cwh, err := cw.To(device.CPU())
	if err != nil {
		return nil, err
	}
	cbh, err := cb.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if cwh, err = cwh.Contiguous(); err != nil {
		return nil, err
	}
	wv, bv := tensor.MustSlice[float32](cwh), tensor.MustSlice[float32](cbh)
	sc, sh := make([]float32, W), make([]float32, W)
	for o := range W {
		sc[o] = 1 + (wv[o*2] + bv[o])
		sh[o] = wv[(W+o)*2] + bv[W+o]
	}
	if m.Decoder.Scale, err = tensor.New(sc, []int{W}, dev); err != nil {
		return nil, err
	}
	if m.Decoder.Shift, err = tensor.New(sh, []int{W}, dev); err != nil {
		return nil, err
	}
	for i, e := range m.Edges {
		p := "denoise_decoder.heads." + strconv.Itoa(i)
		m.Decoder.Heads = append(m.Decoder.Heads, vibHead{Norm: ln(p+".0", W), FC1: lin(p+".1", W, W, true), FC2: lin(p+".3", W, 4*(e[1]-e[0]), true)})
	}
	if len(errs) > 0 {
		return nil, errs[0]
	}
	m.window = make([]float64, cfg.NFFT)
	for i := range m.window {
		m.window[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(cfg.NFFT))
	}
	return m, nil
}

// Policies lists the checkpoint's speech policies (none without the knob).
func (m *VoiceIsolator) Policies() []string {
	if m.Policy == nil {
		return nil
	}
	return VoiceIsolatorPolicies[:m.Policy.Dim(0)]
}

// SetPolicy picks a speech policy: foreground or both.
func (m *VoiceIsolator) SetPolicy(p string) error {
	for i, n := range m.Policies() {
		if n == p {
			m.policy = i
			return nil
		}
	}
	if p == "vocals" && m.Cfg.VocalsBranch {
		return fmt.Errorf("voice isolator: the vocals policy is not ported yet (foreground, both)")
	}
	return fmt.Errorf("voice isolator: policy %q not among %v", p, m.Policies())
}

// SampleRate is the model rate (48 kHz).
func (m *VoiceIsolator) SampleRate() int { return m.Cfg.SampleRate }

// VoiceIsolatorSpectrum is a complex STFT, bin-major: Re[k*Frames+t].
type VoiceIsolatorSpectrum struct {
	Re, Im       []float32
	Bins, Frames int
}

// STFT is torch.stft(center=True, periodic Hann) as the release runs it:
// reflect padding when the clip is longer than n_fft/2, else zeros.
func (m *VoiceIsolator) STFT(x []float32) (*VoiceIsolatorSpectrum, error) {
	half := m.Cfg.NFFT / 2
	if len(x) <= half {
		// constant padding: pad with zeros so reflect sees zeros, then drop
		// nothing (frames depend only on the length)
		pad := make([]float32, len(x)+2*half)
		copy(pad[half:], x)
		re, im, frames, bins, err := stftNoCenter(pad, m.Cfg.NFFT, m.Cfg.Hop, m.window)
		if err != nil {
			return nil, err
		}
		return &VoiceIsolatorSpectrum{Re: re, Im: im, Bins: bins, Frames: frames}, nil
	}
	re, im, frames, bins, err := audio.STFT(x, m.Cfg.NFFT, m.Cfg.Hop, m.window, false)
	if err != nil {
		return nil, err
	}
	return &VoiceIsolatorSpectrum{Re: re, Im: im, Bins: bins, Frames: frames}, nil
}

// stftNoCenter frames an already padded signal (bin-major output).
func stftNoCenter(x []float32, nfft, hop int, win []float64) (re, im []float32, frames, bins int, err error) {
	frames = 1 + (len(x)-nfft)/hop
	bins = nfft/2 + 1
	re, im = make([]float32, frames*bins), make([]float32, frames*bins)
	for t := range frames {
		for k := range bins {
			var sr, si float64
			for n := range nfft {
				a := -2 * math.Pi * float64(k*n) / float64(nfft)
				v := float64(x[t*hop+n]) * win[n]
				sr += v * math.Cos(a)
				si += v * math.Sin(a)
			}
			re[k*frames+t], im[k*frames+t] = float32(sr), float32(si)
		}
	}
	return re, im, frames, bins, nil
}

// Encode turns the spectrum into band tokens (bands, frames, width).
func (m *VoiceIsolator) Encode(s *VoiceIsolatorSpectrum) (*tensor.Tensor, error) {
	dev := m.BandEmb.Device()
	F := s.Frames
	var parts []*tensor.Tensor
	for b, e := range m.Edges {
		nb := e[1] - e[0]
		data := make([]float32, F*2*nb)
		for t := range F {
			for j := range nb {
				k := e[0] + j
				data[t*2*nb+2*j] = s.Re[k*F+t]
				data[t*2*nb+2*j+1] = s.Im[k*F+t]
			}
		}
		x, err := tensor.New(data, []int{1, F, 2 * nb}, dev)
		if err != nil {
			return nil, err
		}
		if x, err = m.Enc[b].Norm.Forward(x); err != nil {
			return nil, err
		}
		if x, err = m.Enc[b].Proj.Forward(x); err != nil {
			return nil, err
		}
		parts = append(parts, x)
	}
	x, err := ops.Concat(parts, 0)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, m.BandEmb); err != nil {
		return nil, err
	}
	if m.Policy != nil {
		row, err := m.Policy.Narrow(0, m.policy, 1)
		if err != nil {
			return nil, err
		}
		if row, err = row.Contiguous(); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, row); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// attention is multi-head self attention over x (B, T, W) with a fused qkv
// projection, optional rotary positions and the exclusive correction.
func (m *VoiceIsolator) attention(x *tensor.Tensor, qkvL, outL *nn.Linear, rope, exclusive bool) (*tensor.Tensor, error) {
	B, T, W := x.Dim(0), x.Dim(1), x.Dim(2)
	H := m.Cfg.NumHeads
	HD := W / H
	qkv, err := qkvL.Forward(x)
	if err != nil {
		return nil, err
	}
	if qkv, err = qkv.Reshape(B, T, 3, H, HD); err != nil {
		return nil, err
	}
	if qkv, err = autograd.Permute(qkv, 2, 0, 3, 1, 4); err != nil {
		return nil, err
	}
	if qkv, err = autograd.Contiguous(qkv); err != nil {
		return nil, err
	}
	ch, err := ops.Chunk(qkv, 3, 0)
	if err != nil {
		return nil, err
	}
	q, k, v := ch[0], ch[1], ch[2]
	for _, p := range []**tensor.Tensor{&q, &k, &v} {
		if *p, err = (*p).Contiguous(); err != nil {
			return nil, err
		}
		if *p, err = (*p).Reshape(B, H, T, HD); err != nil {
			return nil, err
		}
	}
	if rope {
		pd := make([]int64, T)
		for i := range pd {
			pd[i] = int64(i)
		}
		pos, err := tensor.New(pd, []int{T}, x.Device())
		if err != nil {
			return nil, err
		}
		if q, err = ops.RoPE(q, pos, 10000); err != nil {
			return nil, err
		}
		if k, err = ops.RoPE(k, pos, 10000); err != nil {
			return nil, err
		}
	}
	o, err := nn.SDPA(q, k, v, nil)
	if err != nil {
		return nil, err
	}
	if exclusive {
		if o, err = vibExclusive(o, v); err != nil {
			return nil, err
		}
	}
	if o, err = autograd.Permute(o, 0, 2, 1, 3); err != nil {
		return nil, err
	}
	if o, err = autograd.Contiguous(o); err != nil {
		return nil, err
	}
	if o, err = o.Reshape(B, T, W); err != nil {
		return nil, err
	}
	return outL.Forward(o)
}

// vibExclusive removes each token's component along its own value:
// o − (o·v / max(v·v, 1e-6)) v per head.
func vibExclusive(o, v *tensor.Tensor) (*tensor.Tensor, error) {
	o, err := o.Contiguous()
	if err != nil {
		return nil, err
	}
	if v, err = v.Contiguous(); err != nil {
		return nil, err
	}
	if o.Device().Kind() != device.KindCPU {
		return nil, fmt.Errorf("voice isolator: exclusive attention runs on the CPU")
	}
	HD := o.Dim(-1)
	od, vd := tensor.MustSlice[float32](o), tensor.MustSlice[float32](v)
	out := make([]float32, len(od))
	for r := 0; r < len(od); r += HD {
		var ov, vv float32
		for j := range HD {
			ov += od[r+j] * vd[r+j]
			vv += vd[r+j] * vd[r+j]
		}
		c := ov / max(vv, 1e-6)
		for j := range HD {
			out[r+j] = od[r+j] - c*vd[r+j]
		}
	}
	return tensor.New(out, o.Shape().Dims(), o.Device())
}

// ffn is x + fc2(gelu(fc1(norm(x)))).
func vibFFN(x *tensor.Tensor, norm *nn.LayerNorm, fc1, fc2 *nn.Linear) (*tensor.Tensor, error) {
	h, err := norm.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = fc1.Forward(h); err != nil {
		return nil, err
	}
	if h, err = ops.GeluErf(h); err != nil {
		return nil, err
	}
	if h, err = fc2.Forward(h); err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

func vibSwap(x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := autograd.Permute(x, 1, 0, 2)
	if err != nil {
		return nil, err
	}
	return autograd.Contiguous(y)
}

func (m *VoiceIsolator) attnBlock(b *vibAttnBlock, x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := b.TNorm1.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = m.attention(h, b.TQKV, b.TProj, true, b.TExclusive); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, h); err != nil {
		return nil, err
	}
	if x, err = vibFFN(x, b.TNorm2, b.TFF1, b.TFF2); err != nil {
		return nil, err
	}
	if x, err = vibSwap(x); err != nil { // (frames, bands, W)
		return nil, err
	}
	if h, err = b.BNorm1.Forward(x); err != nil {
		return nil, err
	}
	if h, err = m.attention(h, b.BQKV, b.BOut, false, b.BExclusive); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, h); err != nil {
		return nil, err
	}
	if x, err = vibFFN(x, b.BNorm2, b.BFF1, b.BFF2); err != nil {
		return nil, err
	}
	return vibSwap(x)
}

func (mb *vibMamba) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	proj, err := mb.In.Forward(x)
	if err != nil {
		return nil, err
	}
	u, _, err := mb.op.Conv(proj, mb.ConvW, mb.ConvB, nil, false)
	if err != nil {
		return nil, err
	}
	xdbc, err := mb.X.Forward(u)
	if err != nil {
		return nil, err
	}
	dt, err := xdbc.Narrow(2, 0, mb.op.Rank)
	if err != nil {
		return nil, err
	}
	if dt, err = dt.Contiguous(); err != nil {
		return nil, err
	}
	if dt, err = mb.DT.Forward(dt); err != nil {
		return nil, err
	}
	y, _, err := mb.op.Scan(u, dt, xdbc, proj, mb.Coef, nil, false)
	if err != nil {
		return nil, err
	}
	return mb.Out.Forward(y)
}

// forward is x + norm(proj([fwd(x) + x | flip(bwd(flip(x))) + x])).
func (bm *vibBiMamba) residual(x *tensor.Tensor) (*tensor.Tensor, error) {
	f, err := bm.Fwd.forward(x)
	if err != nil {
		return nil, err
	}
	if f, err = ops.Add(f, x); err != nil {
		return nil, err
	}
	xr, err := ops.Flip(x, 1)
	if err != nil {
		return nil, err
	}
	b, err := bm.Bwd.forward(xr)
	if err != nil {
		return nil, err
	}
	if b, err = ops.Flip(b, 1); err != nil {
		return nil, err
	}
	if b, err = ops.Add(b, x); err != nil {
		return nil, err
	}
	h, err := ops.Concat([]*tensor.Tensor{f, b}, 2)
	if err != nil {
		return nil, err
	}
	if h, err = bm.Proj.Forward(h); err != nil {
		return nil, err
	}
	if h, err = bm.Norm.Forward(h); err != nil {
		return nil, err
	}
	return ops.Add(x, h)
}

// Block runs block i on band tokens (bands, frames, width).
func (m *VoiceIsolator) Block(i int, x *tensor.Tensor) (*tensor.Tensor, error) {
	b := m.Blocks[i]
	if b.attn != nil {
		return m.attnBlock(b.attn, x)
	}
	x, err := b.time.residual(x)
	if err != nil {
		return nil, err
	}
	if x, err = vibSwap(x); err != nil {
		return nil, err
	}
	if x, err = b.freq.residual(x); err != nil {
		return nil, err
	}
	return vibSwap(x)
}

// Decode runs the per-band heads: raw (bins, frames, 4) row-major.
func (m *VoiceIsolator) Decode(x *tensor.Tensor) ([]float32, error) {
	x, err := ops.Mul(x, m.Decoder.Scale)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, m.Decoder.Shift); err != nil {
		return nil, err
	}
	F := x.Dim(1)
	bins := m.Cfg.NFFT/2 + 1
	raw := make([]float32, bins*F*4)
	for b, e := range m.Edges {
		h, err := x.Narrow(0, b, 1)
		if err != nil {
			return nil, err
		}
		hd := m.Decoder.Heads[b]
		if h, err = hd.Norm.Forward(h); err != nil {
			return nil, err
		}
		if h, err = hd.FC1.Forward(h); err != nil {
			return nil, err
		}
		if h, err = ops.GeluErf(h); err != nil {
			return nil, err
		}
		if h, err = hd.FC2.Forward(h); err != nil {
			return nil, err
		}
		if h, err = h.Contiguous(); err != nil {
			return nil, err
		}
		v := tensor.MustSlice[float32](h) // (frames, nb·4)
		nb := e[1] - e[0]
		for t := range F {
			for j := range nb {
				copy(raw[((e[0]+j)*F+t)*4:((e[0]+j)*F+t)*4+4], v[t*nb*4+j*4:t*nb*4+j*4+4])
			}
		}
	}
	return raw, nil
}

// Chunk isolates one window of 48 kHz mono audio in one pass.
func (m *VoiceIsolator) Chunk(x []float32) ([]float32, error) {
	s, err := m.STFT(x)
	if err != nil {
		return nil, err
	}
	h, err := m.Encode(s)
	if err != nil {
		return nil, err
	}
	for i := range m.Blocks {
		if h, err = m.Block(i, h); err != nil {
			return nil, fmt.Errorf("voice isolator block %d: %w", i, err)
		}
	}
	raw, err := m.Decode(h)
	if err != nil {
		return nil, err
	}
	return m.Apply(x, s, raw)
}

// Apply adds the correction the decoder's raw output encodes to the input:
// x + istft(S·2tanh(m) + bounded residual).
func (m *VoiceIsolator) Apply(x []float32, s *VoiceIsolatorSpectrum, raw []float32) ([]float32, error) {
	F, bins := s.Frames, s.Bins
	bound := m.Cfg.CorrectionBound
	re, im := make([]float32, F*bins), make([]float32, F*bins)
	for k := range bins {
		for t := range F {
			r := raw[(k*F+t)*4 : (k*F+t)*4+4]
			sr, si := float64(s.Re[k*F+t]), float64(s.Im[k*F+t])
			mr, mi := 2*math.Tanh(float64(r[0])), 2*math.Tanh(float64(r[1]))
			cr, ci := math.Tanh(float64(r[2])), math.Tanh(float64(r[3]))
			n := max(1, math.Hypot(cr, ci))
			mag := bound * math.Hypot(sr, si)
			re[t*bins+k] = float32(sr*mr - si*mi + cr/n*mag)
			im[t*bins+k] = float32(sr*mi + si*mr + ci/n*mag)
		}
	}
	y, err := audio.ISTFTCenter(re, im, F, bins, m.Cfg.NFFT, m.Cfg.Hop, len(x))
	if err != nil {
		return nil, err
	}
	for i := range y {
		y[i] += x[i]
	}
	return y, nil
}

// Isolate returns the voice in 48 kHz mono audio of any length: windows of
// chunk_seconds overlapping by overlap_seconds with linear crossfades, the
// last window ending at the clip's end, as the release's enhance; the
// checkpoint's offline_passes run one after the other.
func (m *VoiceIsolator) Isolate(x []float32) ([]float32, error) {
	out := x
	for range m.Cfg.OfflinePasses {
		var err error
		if out, err = m.render(out); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (m *VoiceIsolator) render(x []float32) ([]float32, error) {
	sr := float64(m.Cfg.SampleRate)
	chunk := int(m.Cfg.ChunkSeconds * sr)
	overlap := min(int(m.Cfg.OverlapSeconds*sr), chunk/2)
	n := len(x)
	if n == 0 {
		return nil, fmt.Errorf("voice isolator: empty audio")
	}
	if n <= chunk {
		return m.Chunk(x)
	}
	var starts []int
	for s := 0; s < n-chunk; s += chunk - overlap {
		starts = append(starts, s)
	}
	starts = append(starts, n-chunk)
	out := make([]float64, n)
	weight := make([]float64, n)
	for i, start := range starts {
		y, err := m.Chunk(x[start : start+chunk])
		if err != nil {
			return nil, err
		}
		w := make([]float32, chunk)
		for j := range w {
			w[j] = 1
		}
		if i > 0 {
			fadeIn := starts[i-1] + chunk - overlap - start
			for j := 0; j < fadeIn; j++ {
				w[j] = 0
			}
			if overlap > 0 {
				ramp := vibLinspace(0, 1, overlap)
				copy(w[fadeIn:fadeIn+overlap], ramp)
			}
		}
		if overlap > 0 && start+chunk < n {
			copy(w[chunk-overlap:], vibLinspace(1, 0, overlap))
		}
		for j := range chunk {
			out[start+j] += float64(y[j] * w[j])
			weight[start+j] += float64(w[j])
		}
	}
	res := make([]float32, n)
	for i := range res {
		res[i] = float32(out[i] / max(weight[i], 1e-6))
	}
	return res, nil
}

// vibLinspace is torch.linspace in F32.
func vibLinspace(a, b float32, n int) []float32 {
	out := make([]float32, n)
	if n == 1 {
		out[0] = a
		return out
	}
	step := (b - a) / float32(n-1)
	half := n / 2
	for i := range n {
		if i < half {
			out[i] = a + step*float32(i)
		} else {
			out[i] = b - step*float32(n-1-i)
		}
	}
	return out
}
