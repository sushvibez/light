package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// CaramelConfig is Caramel-2's config.json.
type CaramelConfig struct {
	SampleRate int `json:"sample_rate"`
	PatchSize  int `json:"patch_size"`
	FeatDim    int `json:"feat_dim"`
	MaxLength  int `json:"max_length"`
	FSQDim     int `json:"fsq_dim"`
	FSQScale   int `json:"fsq_scale"`
	Backbone   struct {
		VocabSize        int       `json:"vocab_size"`
		HiddenSize       int       `json:"hidden_size"`
		IntermediateSize int       `json:"intermediate_size"`
		NumLayers        int       `json:"num_layers"`
		NumHeads         int       `json:"num_heads"`
		NumKVHeads       int       `json:"num_kv_heads"`
		HeadDim          int       `json:"head_dim"`
		RMSEps           float64   `json:"rms_eps"`
		RopeTheta        float64   `json:"rope_theta"`
		MaxPos           int       `json:"max_pos"`
		RopeOrigMaxPos   int       `json:"rope_orig_max_pos"`
		RopeShortFactor  []float64 `json:"rope_short_factor"`
		RopeLongFactor   []float64 `json:"rope_long_factor"`
		ResidualLayers   int       `json:"residual_layers"`
		ResidualNoRope   bool      `json:"residual_no_rope"`
	} `json:"backbone"`
	Encoder      CaramelStackConfig `json:"encoder"`
	Flow         CaramelStackConfig `json:"flow"`
	VocoderRates []int              `json:"vocoder_rates"`
}

// CaramelStackConfig sizes the patch encoder and the flow estimator.
type CaramelStackConfig struct {
	HiddenSize       int `json:"hidden_size"`
	IntermediateSize int `json:"intermediate_size"`
	NumLayers        int `json:"num_layers"`
	NumHeads         int `json:"num_heads"`
	HeadDim          int `json:"head_dim"`
}

// Caramel-2's fixed token ids (caramel.py).
const (
	CaramelBOS        = 1
	CaramelAudioStart = 101
)

// Caramel is the Caramel-2 acoustic model (a VoxCPM2-style text-to-latent
// model): the text backbone and its residual model, the patch encoder that
// turns each generated patch back into an input, the flow estimator that
// draws each patch from noise, and the stop head. Weights F32 on dev.
type Caramel struct {
	Cfg CaramelConfig
	dev device.Device

	Base, Residual, Encoder, Flow *caramelStack
	Embed                         *nn.Embedding
	SpecialToken                  *tensor.Tensor // (1, 1, encoder hidden)
	EncIn, FlowIn, FlowCond       *nn.Linear
	FlowOut                       *nn.Linear
	Time1, Time2, Delta1, Delta2  *nn.Linear
	FSQIn, FSQOut                 *nn.Linear
	EncToLM, LMToDiT, ResToDiT    *nn.Linear
	Fusion, StopProj, StopHead    *nn.Linear

	lmRope, localRope *caramelRope
	Voices            map[string]*CaramelVoice
}

// CaramelVoice is a voice's prompt as the release ships it: the base and
// residual models' keys and values over the reference audio (per layer
// (1, kv heads, L, head dim)) and the speaker vector the candidate scorer
// compares against.
type CaramelVoice struct {
	BK, BV, RK, RV []*tensor.Tensor
	Vec            []float32
	Len            int
}

type caramelStack struct {
	Layers    []*caramelLayer
	Norm      *nn.RMSNorm
	H, KV, HD int
	rope      *caramelRope
}

type caramelLayer struct {
	In, Post       *nn.RMSNorm
	Q, K, V, O     *nn.Linear
	Gate, Up, Down *nn.Linear
}

// caramelRope is RotaryTable: rotate-half RoPE whose frequencies are
// divided by the LongRoPE short (or long) factors and whose cos / sin are
// scaled by sqrt(1 + ln(max / orig) / ln(orig)). Tables are F32 on the CPU.
type caramelRope struct {
	hd       int
	cos, sin []float32 // (n, hd)
}

func newCaramelRope(c CaramelConfig, hd, n int) *caramelRope {
	b := c.Backbone
	scale := float64(b.MaxPos) / float64(b.RopeOrigMaxPos)
	factor := float32(math.Sqrt(1 + math.Log(scale)/math.Log(float64(b.RopeOrigMaxPos))))
	ext := b.RopeShortFactor
	if b.MaxPos > b.RopeOrigMaxPos {
		ext = b.RopeLongFactor
	}
	half := hd / 2
	r := &caramelRope{hd: hd, cos: make([]float32, n*hd), sin: make([]float32, n*hd)}
	for j := range half {
		inv := float32(1 / math.Pow(b.RopeTheta, float64(float32(2*j)/float32(hd))))
		e := float32(1) / float32(ext[j])
		for p := range n {
			a := float64(float32(p) * e * inv)
			cs, sn := float32(math.Cos(a))*factor, float32(math.Sin(a))*factor
			r.cos[p*hd+j], r.cos[p*hd+half+j] = cs, cs
			r.sin[p*hd+j], r.sin[p*hd+half+j] = sn, sn
		}
	}
	return r
}

// at returns cos and sin for positions off .. off+L-1 as (1, 1, L, hd).
func (r *caramelRope) at(off, L int, dev device.Device) (cos, sin *tensor.Tensor, err error) {
	if (off+L)*r.hd > len(r.cos) {
		return nil, nil, fmt.Errorf("caramel: position %d past the RoPE table (%d)", off+L, len(r.cos)/r.hd)
	}
	if cos, err = tensor.New(append([]float32(nil), r.cos[off*r.hd:(off+L)*r.hd]...), []int{1, 1, L, r.hd}, dev); err != nil {
		return nil, nil, err
	}
	sin, err = tensor.New(append([]float32(nil), r.sin[off*r.hd:(off+L)*r.hd]...), []int{1, 1, L, r.hd}, dev)
	return cos, sin, err
}

// LoadCaramel reads config.json, model.safetensors and voices.safetensors
// from a Caramel-2 folder.
func LoadCaramel(dir string, dev device.Device) (*Caramel, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var cfg CaramelConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("caramel config.json: %w", err)
	}
	if cfg.MaxLength == 0 {
		cfg.MaxLength = 8192
	}
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "model.safetensors")}, device.CPU())
	if err != nil {
		return nil, err
	}
	m, err := newCaramel(cfg, hf, dev)
	if err != nil {
		return nil, err
	}
	vs, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "voices.safetensors")}, device.CPU())
	if err != nil {
		return nil, err
	}
	if err := m.loadVoices(vs); err != nil {
		return nil, err
	}
	return m, nil
}

func newCaramel(cfg CaramelConfig, hf map[string]*tensor.Tensor, dev device.Device) (*Caramel, error) {
	b := cfg.Backbone
	if b.HeadDim == 0 || cfg.Flow.HeadDim != cfg.Encoder.HeadDim || len(b.RopeShortFactor) < b.HeadDim/2 {
		return nil, fmt.Errorf("caramel: unsupported config %+v", cfg)
	}
	m := &Caramel{Cfg: cfg, dev: dev, Voices: map[string]*CaramelVoice{}}
	m.lmRope = newCaramelRope(cfg, b.HeadDim, cfg.MaxLength)
	m.localRope = newCaramelRope(cfg, cfg.Flow.HeadDim, 64)
	var err error
	lin := func(name string, bias bool) *nn.Linear {
		if err != nil {
			return nil
		}
		w, ok := hf[name+".weight"]
		if !ok {
			err = fmt.Errorf("caramel: no %s.weight", name)
			return nil
		}
		var l *nn.Linear
		if l, err = nn.NewLinearUninit(w.Dim(1), w.Dim(0), bias, dtype.F32, dev); err != nil {
			return nil
		}
		if err = copyExactCast(l.W, hf, name+".weight"); err == nil && bias {
			err = copyExactCast(l.B, hf, name+".bias")
		}
		return l
	}
	rms := func(name string, n int) *nn.RMSNorm {
		if err != nil {
			return nil
		}
		var l *nn.RMSNorm
		if l, err = nn.NewRMSNormWithDType(n, b.RMSEps, dtype.F32, dev); err != nil {
			return nil
		}
		err = copyExactCast(l.Weight, hf, name+".weight")
		return l
	}
	stack := func(prefix string, hidden, layers, heads, hd int, rope *caramelRope) *caramelStack {
		s := &caramelStack{H: heads, KV: b.NumKVHeads, HD: hd, rope: rope}
		for i := range layers {
			p := fmt.Sprintf("%slayers.%d.", prefix, i)
			s.Layers = append(s.Layers, &caramelLayer{
				In: rms(p+"input_layernorm", hidden), Post: rms(p+"post_attention_layernorm", hidden),
				Q: lin(p+"self_attn.q_proj", false), K: lin(p+"self_attn.k_proj", false),
				V: lin(p+"self_attn.v_proj", false), O: lin(p+"self_attn.o_proj", false),
				Gate: lin(p+"mlp.gate_proj", false), Up: lin(p+"mlp.up_proj", false), Down: lin(p+"mlp.down_proj", false),
			})
		}
		s.Norm = rms(prefix+"norm", hidden)
		return s
	}
	var resRope *caramelRope
	if !b.ResidualNoRope {
		resRope = m.lmRope
	}
	m.Base = stack("base_lm.", b.HiddenSize, b.NumLayers, b.NumHeads, b.HeadDim, m.lmRope)
	m.Residual = stack("residual_lm.", b.HiddenSize, b.ResidualLayers, b.NumHeads, b.HeadDim, resRope)
	e, f := cfg.Encoder, cfg.Flow
	m.Encoder = stack("feat_encoder.encoder.", e.HiddenSize, e.NumLayers, e.NumHeads, e.HeadDim, m.localRope)
	fe := "feat_decoder.estimator."
	m.Flow = stack(fe+"decoder.", f.HiddenSize, f.NumLayers, f.NumHeads, f.HeadDim, m.localRope)
	m.EncIn = lin("feat_encoder.in_proj", true)
	m.FlowIn, m.FlowCond, m.FlowOut = lin(fe+"in_proj", true), lin(fe+"cond_proj", true), lin(fe+"out_proj", true)
	m.Time1, m.Time2 = lin(fe+"time_mlp.linear_1", true), lin(fe+"time_mlp.linear_2", true)
	m.Delta1, m.Delta2 = lin(fe+"delta_time_mlp.linear_1", true), lin(fe+"delta_time_mlp.linear_2", true)
	m.FSQIn, m.FSQOut = lin("fsq_layer.in_proj", true), lin("fsq_layer.out_proj", true)
	m.EncToLM, m.LMToDiT, m.ResToDiT = lin("enc_to_lm_proj", true), lin("lm_to_dit_proj", true), lin("res_to_dit_proj", true)
	m.Fusion, m.StopProj, m.StopHead = lin("fusion_concat_proj", true), lin("stop_proj", true), lin("stop_head", false)
	if err != nil {
		return nil, err
	}
	ew, ok := hf["base_lm.embed_tokens.weight"]
	if !ok {
		return nil, fmt.Errorf("caramel: no base_lm.embed_tokens.weight")
	}
	if m.Embed, err = nn.NewEmbeddingUninit(ew.Dim(0), ew.Dim(1), dtype.F32, dev); err != nil {
		return nil, err
	}
	if err = copyExactCast(m.Embed.Weight, hf, "base_lm.embed_tokens.weight"); err != nil {
		return nil, err
	}
	st, ok := hf["feat_encoder.special_token"]
	if !ok {
		return nil, fmt.Errorf("caramel: no feat_encoder.special_token")
	}
	if m.SpecialToken, err = caramelF32(st, []int{1, 1, e.HiddenSize}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// caramelF32 copies t to an F32 tensor of the given shape on dev.
func caramelF32(t *tensor.Tensor, shape []int, dev device.Device) (*tensor.Tensor, error) {
	var err error
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	if t, err = t.Contiguous(); err != nil {
		return nil, err
	}
	if t, err = t.Reshape(shape...); err != nil {
		return nil, err
	}
	return t.To(dev)
}

func (m *Caramel) loadVoices(vs map[string]*tensor.Tensor) error {
	b := m.Cfg.Backbone
	for name, t := range vs {
		voice, ok := cutSuffix(name, ".bk")
		if !ok {
			continue
		}
		v := &CaramelVoice{Len: t.Dim(3)}
		split := func(key string, layers int) ([]*tensor.Tensor, error) {
			t, ok := vs[voice+key]
			if !ok {
				return nil, fmt.Errorf("caramel voice %s: no %s", voice, key)
			}
			if t.Dim(0) != layers || t.Dim(2) != b.NumKVHeads || t.Dim(3) != v.Len {
				return nil, fmt.Errorf("caramel voice %s%s: shape %v", voice, key, t.Shape().Dims())
			}
			var out []*tensor.Tensor
			for i := range layers {
				l, err := t.Narrow(0, i, 1)
				if err != nil {
					return nil, err
				}
				if l, err = caramelF32(l, []int{1, b.NumKVHeads, v.Len, t.Dim(4)}, m.dev); err != nil {
					return nil, err
				}
				out = append(out, l)
			}
			return out, nil
		}
		var err error
		if v.BK, err = split(".bk", b.NumLayers); err != nil {
			return err
		}
		if v.BV, err = split(".bv", b.NumLayers); err != nil {
			return err
		}
		if v.RK, err = split(".rk", b.ResidualLayers); err != nil {
			return err
		}
		if v.RV, err = split(".rv", b.ResidualLayers); err != nil {
			return err
		}
		if vec, ok := vs[voice+".vec"]; ok {
			c, err := caramelF32(vec, []int{vec.NumElements()}, device.CPU())
			if err != nil {
				return err
			}
			v.Vec = tensor.MustSlice[float32](c)
		}
		m.Voices[voice] = v
	}
	if len(m.Voices) == 0 {
		return fmt.Errorf("caramel: voices.safetensors holds no voice")
	}
	return nil
}

func cutSuffix(s, suf string) (string, bool) {
	if len(s) >= len(suf) && s[len(s)-len(suf):] == suf {
		return s[:len(s)-len(suf)], true
	}
	return "", false
}

// forward runs the stack on x (B, L, D). past holds each layer's keys and
// values before x (nil for none); pos is x's first position. It returns
// the normed output and every layer's full keys and values.
func (s *caramelStack) forward(x *tensor.Tensor, pastK, pastV []*tensor.Tensor, pos int, causal bool) (*tensor.Tensor, []*tensor.Tensor, []*tensor.Tensor, error) {
	B, L := x.Dim(0), x.Dim(1)
	var cos, sin *tensor.Tensor
	var err error
	if s.rope != nil {
		if cos, sin, err = s.rope.at(pos, L, x.Device()); err != nil {
			return nil, nil, nil, err
		}
	}
	prior := 0
	if pastK != nil {
		prior = pastK[0].Dim(2)
	}
	var mask *tensor.Tensor
	if causal && L > 1 {
		mv := make([]float32, L*(prior+L))
		for i := range L {
			for j := prior + i + 1; j < prior+L; j++ {
				mv[i*(prior+L)+j] = float32(math.Inf(-1))
			}
		}
		if mask, err = tensor.New(mv, []int{L, prior + L}, x.Device()); err != nil {
			return nil, nil, nil, err
		}
	}
	heads := func(l *nn.Linear, in *tensor.Tensor, n int) (*tensor.Tensor, error) {
		t, err := l.Forward(in)
		if err != nil {
			return nil, err
		}
		if t, err = t.Reshape(B, L, n, s.HD); err != nil {
			return nil, err
		}
		if t, err = autograd.Permute(t, 0, 2, 1, 3); err != nil {
			return nil, err
		}
		return t.Contiguous()
	}
	var ks, vs []*tensor.Tensor
	for i, ly := range s.Layers {
		n, err := ly.In.Forward(x)
		if err != nil {
			return nil, nil, nil, err
		}
		q, err := heads(ly.Q, n, s.H)
		if err != nil {
			return nil, nil, nil, err
		}
		k, err := heads(ly.K, n, s.KV)
		if err != nil {
			return nil, nil, nil, err
		}
		v, err := heads(ly.V, n, s.KV)
		if err != nil {
			return nil, nil, nil, err
		}
		if s.rope != nil {
			if q, err = rotateHalfLast(q, cos, sin); err != nil {
				return nil, nil, nil, err
			}
			if k, err = rotateHalfLast(k, cos, sin); err != nil {
				return nil, nil, nil, err
			}
		}
		if pastK != nil {
			if k, err = ops.Concat([]*tensor.Tensor{pastK[i], k}, 2); err != nil {
				return nil, nil, nil, err
			}
			if v, err = ops.Concat([]*tensor.Tensor{pastV[i], v}, 2); err != nil {
				return nil, nil, nil, err
			}
		}
		ks, vs = append(ks, k), append(vs, v)
		T := k.Dim(2)
		kr, err := repeatKV(k, s.H/s.KV, B, s.KV, T, s.HD)
		if err != nil {
			return nil, nil, nil, err
		}
		vr, err := repeatKV(v, s.H/s.KV, B, s.KV, T, s.HD)
		if err != nil {
			return nil, nil, nil, err
		}
		a, err := nn.SDPA(q, kr, vr, mask)
		if err != nil {
			return nil, nil, nil, err
		}
		if a, err = autograd.Permute(a, 0, 2, 1, 3); err != nil {
			return nil, nil, nil, err
		}
		if a, err = a.Contiguous(); err != nil {
			return nil, nil, nil, err
		}
		if a, err = a.Reshape(B, L, s.H*s.HD); err != nil {
			return nil, nil, nil, err
		}
		if a, err = ly.O.Forward(a); err != nil {
			return nil, nil, nil, err
		}
		if x, err = ops.Add(x, a); err != nil {
			return nil, nil, nil, err
		}
		if n, err = ly.Post.Forward(x); err != nil {
			return nil, nil, nil, err
		}
		g, err := ly.Gate.Forward(n)
		if err != nil {
			return nil, nil, nil, err
		}
		u, err := ly.Up.Forward(n)
		if err != nil {
			return nil, nil, nil, err
		}
		if g, err = ops.SiLU(g); err != nil {
			return nil, nil, nil, err
		}
		if g, err = ops.Mul(g, u); err != nil {
			return nil, nil, nil, err
		}
		if g, err = ly.Down.Forward(g); err != nil {
			return nil, nil, nil, err
		}
		if x, err = ops.Add(x, g); err != nil {
			return nil, nil, nil, err
		}
	}
	out, err := s.Norm.Forward(x)
	return out, ks, vs, err
}

// lastRow is x[:, -1, :] as (B, D).
func caramelLastRow(x *tensor.Tensor) (*tensor.Tensor, error) {
	r, err := x.Narrow(1, x.Dim(1)-1, 1)
	if err != nil {
		return nil, err
	}
	if r, err = r.Contiguous(); err != nil {
		return nil, err
	}
	return r.Reshape(x.Dim(0), x.Dim(2))
}

// CaramelState is the generation state between patches.
type CaramelState struct {
	LM, Res *tensor.Tensor // (1, hidden): lm_h, res_h
	BK, BV  []*tensor.Tensor
	RK, RV  []*tensor.Tensor
	Pos     int            // the next patch's position
	Cond    *tensor.Tensor // (1, P, F): the previous patch
}

// Prefill is _prepare_prefix: the text ids (BOS ... and AUDIO_START
// appended here) through the base and residual models after the voice's
// cached prompt.
func (m *Caramel) Prefill(ids []int, voice string) (*CaramelState, error) {
	v, ok := m.Voices[voice]
	if !ok {
		return nil, fmt.Errorf("caramel: unknown voice %q", voice)
	}
	ids = append(append([]int(nil), ids...), CaramelAudioStart)
	idt := make([]int64, len(ids))
	for i, id := range ids {
		idt[i] = int64(id)
	}
	it, err := tensor.New(idt, []int{1, len(ids)}, m.dev)
	if err != nil {
		return nil, err
	}
	emb, err := m.Embed.Forward(it)
	if err != nil {
		return nil, err
	}
	out, bk, bv, err := m.Base.forward(emb, v.BK, v.BV, v.Len, true)
	if err != nil {
		return nil, err
	}
	zeros, err := tensor.Zeros(dtype.F32, out.Shape().Dims(), m.dev)
	if err != nil {
		return nil, err
	}
	rin, err := ops.Concat([]*tensor.Tensor{out, zeros}, 2)
	if err != nil {
		return nil, err
	}
	if rin, err = m.Fusion.Forward(rin); err != nil {
		return nil, err
	}
	rout, rk, rv, err := m.Residual.forward(rin, v.RK, v.RV, v.Len, true)
	if err != nil {
		return nil, err
	}
	st := &CaramelState{BK: bk, BV: bv, RK: rk, RV: rv, Pos: v.Len + len(ids)}
	if st.LM, err = caramelLastRow(out); err != nil {
		return nil, err
	}
	if st.Res, err = caramelLastRow(rout); err != nil {
		return nil, err
	}
	st.Cond, err = tensor.Zeros(dtype.F32, []int{1, m.Cfg.PatchSize, m.Cfg.FeatDim}, m.dev)
	return st, err
}

// CaramelSchedule is _guidance_schedule plus the flow's time embeddings.
type CaramelSchedule struct {
	T, DT, W []float32
	Zero     int
	TEmb     []*tensor.Tensor // (1, 1, flow hidden) per step
}

// Schedule builds the guidance schedule ("cosine125_180" and the other
// presets of caramel.py) for n flow steps.
func (m *Caramel) Schedule(n int, name string) (*CaramelSchedule, error) {
	presets := map[string]struct {
		kind   string
		lo, hi float64
	}{
		"cosine125_180": {"cosine", 1.25, 1.80}, "cosine130_185": {"cosine", 1.30, 1.85},
		"linear120_185": {"linear", 1.20, 1.85}, "flat125": {"flat", 1.25, 1.25},
	}
	p, ok := presets[name]
	if !ok {
		return nil, fmt.Errorf("caramel: unknown schedule %q", name)
	}
	if n < 2 {
		return nil, fmt.Errorf("caramel: steps must be at least 2")
	}
	s := &CaramelSchedule{T: make([]float32, n+1)}
	for i := range s.T {
		t := float32(1) - float32(i)*float32(1)/float32(n) // np.linspace(1, 0, n+1) in float32
		if i == n {
			t = 0
		}
		s.T[i] = t + (float32(math.Cos(math.Pi/2*float64(t))) - 1 + t)
	}
	s.Zero = max(1, int(float64(n+1)*0.04))
	s.W = make([]float32, n)
	for i := range n - s.Zero {
		u := float64(i) / float64(max(1, n-s.Zero-1))
		switch p.kind {
		case "cosine":
			u = (1 - math.Cos(math.Pi*u)) / 2
		case "flat":
			u = 0
		}
		s.W[s.Zero+i] = float32(p.lo + (p.hi-p.lo)*u)
	}
	s.DT = make([]float32, n)
	for i := range n {
		s.DT[i] = s.T[i] - s.T[i+1]
	}
	dt0, err := m.timeMLP(m.Delta1, m.Delta2, 0)
	if err != nil {
		return nil, err
	}
	for i := range n {
		e, err := m.timeMLP(m.Time1, m.Time2, s.T[i])
		if err != nil {
			return nil, err
		}
		if e, err = ops.Add(e, dt0); err != nil {
			return nil, err
		}
		if e, err = e.Reshape(1, 1, e.Dim(1)); err != nil {
			return nil, err
		}
		s.TEmb = append(s.TEmb, e)
	}
	return s, nil
}

// timeMLP is TimeMLP(_sin_emb(val)) as (1, hidden).
func (m *Caramel) timeMLP(l1, l2 *nn.Linear, val float32) (*tensor.Tensor, error) {
	h := m.Cfg.Flow.HiddenSize
	half := h / 2
	emb := make([]float32, h)
	step := -(math.Log(10000) / float64(half-1))
	for i := range half {
		f := float32(math.Exp(float64(float32(i) * float32(step))))
		a := float32(1000) * val * f
		emb[i], emb[half+i] = float32(math.Sin(float64(a))), float32(math.Cos(float64(a)))
	}
	x, err := tensor.New(emb, []int{1, h}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = l1.Forward(x); err != nil {
		return nil, err
	}
	if x, err = ops.SiLU(x); err != nil {
		return nil, err
	}
	return l2.Forward(x)
}

// Patch draws the next patch from noise (1, P, F) with the guided flow and
// returns it (1, P, F). trace, when set, receives x after each step.
func (m *Caramel) Patch(st *CaramelState, s *CaramelSchedule, noise *tensor.Tensor, trace func(*tensor.Tensor)) (*tensor.Tensor, error) {
	a, err := m.LMToDiT.Forward(st.LM)
	if err != nil {
		return nil, err
	}
	b, err := m.ResToDiT.Forward(st.Res)
	if err != nil {
		return nil, err
	}
	h := m.Cfg.Flow.HiddenSize
	mu, err := ops.Concat([]*tensor.Tensor{a, b}, 1)
	if err != nil {
		return nil, err
	}
	if mu, err = mu.Reshape(1, 2, h); err != nil {
		return nil, err
	}
	zmu, err := tensor.Zeros(dtype.F32, []int{1, 2, h}, m.dev)
	if err != nil {
		return nil, err
	}
	bothMu, err := ops.Concat([]*tensor.Tensor{mu, zmu}, 0)
	if err != nil {
		return nil, err
	}
	cp, err := m.FlowCond.Forward(st.Cond)
	if err != nil {
		return nil, err
	}
	bothCond, err := ops.Concat([]*tensor.Tensor{cp, cp}, 0)
	if err != nil {
		return nil, err
	}
	P := m.Cfg.PatchSize
	x := noise
	for j := s.Zero; j < len(s.DT); j++ {
		xp, err := m.FlowIn.Forward(x)
		if err != nil {
			return nil, err
		}
		t2, err := ops.Concat([]*tensor.Tensor{s.TEmb[j], s.TEmb[j]}, 0)
		if err != nil {
			return nil, err
		}
		xp2, err := ops.Concat([]*tensor.Tensor{xp, xp}, 0)
		if err != nil {
			return nil, err
		}
		seq, err := ops.Concat([]*tensor.Tensor{bothMu, t2, bothCond, xp2}, 1)
		if err != nil {
			return nil, err
		}
		out, _, _, err := m.Flow.forward(seq, nil, nil, 0, false)
		if err != nil {
			return nil, err
		}
		if out, err = out.Narrow(1, out.Dim(1)-P, P); err != nil {
			return nil, err
		}
		if out, err = out.Contiguous(); err != nil {
			return nil, err
		}
		vel, err := m.FlowOut.Forward(out) // (2, P, F)
		if err != nil {
			return nil, err
		}
		if x, err = m.guide(x, vel, s.W[j], s.DT[j]); err != nil {
			return nil, err
		}
		if trace != nil {
			trace(x)
		}
	}
	return x, nil
}

// guide is the flow step: the unconditioned velocity projected onto the
// conditioned one, guidance w on the rest, then x - dt · guided.
func (m *Caramel) guide(x, vel *tensor.Tensor, w, dt float32) (*tensor.Tensor, error) {
	c, err := vel.To(device.CPU())
	if err != nil {
		return nil, err
	}
	v := tensor.MustSlice[float32](c)
	n := len(v) / 2
	pos, neg := v[:n], v[n:]
	var num, den float64
	for i := range n {
		num += float64(pos[i] * neg[i])
		den += float64(neg[i] * neg[i])
	}
	st := float32(num / (den + 1e-8))
	xc, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	xs := tensor.MustSlice[float32](xc)
	out := make([]float32, n)
	for i := range n {
		base := neg[i] * st
		out[i] = xs[i] - dt*(base+w*(pos[i]-base))
	}
	return tensor.New(out, x.Shape().Dims(), x.Device())
}

// Step is the autoregressive step after a patch: the stop decision (from
// the state before the patch), then the patch through the encoder into the
// base and residual models. It updates st and reports whether to stop.
func (m *Caramel) Step(st *CaramelState, patch *tensor.Tensor) (bool, error) {
	sp, err := m.StopProj.Forward(st.LM)
	if err != nil {
		return false, err
	}
	if sp, err = ops.SiLU(sp); err != nil {
		return false, err
	}
	if sp, err = m.StopHead.Forward(sp); err != nil {
		return false, err
	}
	sc, err := sp.To(device.CPU())
	if err != nil {
		return false, err
	}
	sv := tensor.MustSlice[float32](sc)
	stop := sv[1] > sv[0]
	emb, err := m.encodePatch(patch)
	if err != nil {
		return false, err
	}
	nlm, bk, bv, err := m.Base.forward(emb, st.BK, st.BV, st.Pos, true)
	if err != nil {
		return false, err
	}
	q, err := m.FSQIn.Forward(nlm)
	if err != nil {
		return false, err
	}
	if q, err = ops.Tanh(q); err != nil {
		return false, err
	}
	scale := float32(m.Cfg.FSQScale)
	if q, err = ops.Affine(q, float64(scale), 0); err != nil {
		return false, err
	}
	if q, err = ops.Round(q); err != nil {
		return false, err
	}
	if q, err = ops.Affine(q, 1/float64(scale), 0); err != nil {
		return false, err
	}
	if q, err = m.FSQOut.Forward(q); err != nil {
		return false, err
	}
	rin, err := ops.Concat([]*tensor.Tensor{q, emb}, 2)
	if err != nil {
		return false, err
	}
	if rin, err = m.Fusion.Forward(rin); err != nil {
		return false, err
	}
	nres, rk, rv, err := m.Residual.forward(rin, st.RK, st.RV, st.Pos, true)
	if err != nil {
		return false, err
	}
	st.BK, st.BV, st.RK, st.RV = bk, bv, rk, rv
	if st.LM, err = caramelLastRow(q); err != nil {
		return false, err
	}
	if st.Res, err = caramelLastRow(nres); err != nil {
		return false, err
	}
	st.Pos++
	st.Cond = patch
	return stop, nil
}

// encodePatch is enc_to_lm_proj(feat_encoder(patch)): the patch's P frames
// after the special token through the encoder, its first output, (1, 1, H).
func (m *Caramel) encodePatch(patch *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := m.EncIn.Forward(patch) // (1, P, He)
	if err != nil {
		return nil, err
	}
	seq, err := ops.Concat([]*tensor.Tensor{m.SpecialToken, h}, 1)
	if err != nil {
		return nil, err
	}
	out, _, _, err := m.Encoder.forward(seq, nil, nil, 0, false)
	if err != nil {
		return nil, err
	}
	if out, err = out.Narrow(1, 0, 1); err != nil {
		return nil, err
	}
	if out, err = out.Contiguous(); err != nil {
		return nil, err
	}
	return m.EncToLM.Forward(out)
}

// MaxPatches is _prepare_prefix's cap for n text ids (BOS included,
// AUDIO_START not) after a voice prompt of voiceLen positions.
func (m *Caramel) MaxPatches(n, voiceLen int) int {
	textLen := n + 1
	prefix := voiceLen + textLen
	cap := min(4096, 6*(textLen-1)+10)
	cacheLen := 512
	for cacheLen < prefix+cap+4 {
		cacheLen *= 2
	}
	cacheLen = min(cacheLen, m.Cfg.MaxLength)
	return min(cap, max(1, cacheLen-prefix-1))
}

// Caramel-2's pause tokens: written in the text, each becomes one id.
var caramelPauses = map[string]int{"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}

var caramelPauseRE = regexp.MustCompile(`(<p:200>|<p:500>|<p:900>)`)

// CaramelEncode is CaramelTokenizer.encode: whitespace runs collapsed, BOS,
// then each stretch of text (tokenized without special tokens) and each
// pause token in order.
func CaramelEncode(tok tokenizer.Tokenizer, text string) ([]int, error) {
	text = strings.TrimSpace(regexp.MustCompile(`\s+`).ReplaceAllString(strings.TrimSpace(text), " "))
	if text == "" {
		return nil, fmt.Errorf("caramel: the text is empty")
	}
	ids := []int{CaramelBOS}
	last := 0
	add := func(chunk string) {
		if chunk = strings.TrimSpace(chunk); chunk != "" {
			for _, id := range tok.Encode(chunk) {
				ids = append(ids, int(id))
			}
		}
	}
	for _, loc := range caramelPauseRE.FindAllStringIndex(text, -1) {
		add(text[last:loc[0]])
		ids = append(ids, caramelPauses[text[loc[0]:loc[1]]])
		last = loc[1]
	}
	add(text[last:])
	return ids, nil
}
