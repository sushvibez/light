package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Haru-4B (higurashi-ai/Haru-4B): a full-duplex spoken dialogue model, as
// the release's PyTorch code (github.com/higurashi-ai/Haru, haru/) runs it.
// One position of a Qwen3.5 text backbone is one 133 ms frame; its input is
// the sum of the model's text token embedding, the model's audio latent and
// the user's audio latent (each latent through a small projector), and its
// hidden state predicts the next frame: the text token through the tied
// output embedding and a 64-dim audio latent through a MeanFlow MLP head in
// one step. Audio is the causal VibeVoice acoustic codec (HaruCodec).

// HaruHeadConfig is the checkpoint's "head" section.
type HaruHeadConfig struct {
	HiddenSize    int     `json:"hidden_size"`
	LatentDim     int     `json:"latent_dim"`
	NumLayers     int     `json:"num_layers"`
	FFNRatio      float64 `json:"ffn_ratio"`
	NormEps       float64 `json:"norm_eps"`
	IntervalEmbed float64 `json:"interval_embed"`
	NumSteps      int     `json:"num_steps"`
	GuidanceScale float64 `json:"guidance_scale"`
}

// HaruConfig is config.json of a Haru checkpoint.
type HaruConfig struct {
	ModelType    string          `json:"model_type"`
	SampleRate   int             `json:"sample_rate"`
	FrameSamples int             `json:"frame_samples"`
	LatentDim    int             `json:"latent_dim"`
	PadID        int64           `json:"pad_token_id"`
	EOPID        int64           `json:"eop_token_id"`
	LM           json.RawMessage `json:"lm"`
	Codec        HaruCodecConfig `json:"codec"`
	Head         HaruHeadConfig  `json:"head"`
	RouterBias   json.RawMessage `json:"router_bias"`
	EOSID        int64           `json:"-"` // lm.eos_token_id, -1 if none
}

// haruProj is AudioProjector: fc2(RMSNorm(fc1(x))).
type haruProj struct {
	fc1, fc2 *nn.Linear
	norm     *tensor.Tensor
}

// haruAda is a HeadLayer (3 chunks: shift, scale, gate, then a SwiGLU FFN)
// or the FinalLayer (2 chunks, then a projection).
type haruAda struct {
	norm           *tensor.Tensor // nil for the final layer (no weight)
	ada            *nn.Linear
	gate, up, down *nn.Linear
	proj           *nn.Linear
}

// haruScalarEmbed is ScalarEmbed: sinusoidal features of a scalar, an MLP.
type haruScalarEmbed struct{ fc1, fc2 *nn.Linear }

// Haru is a loaded checkpoint.
type Haru struct {
	Cfg   HaruConfig
	LM    *Qwen35
	Codec *HaruCodec
	Tok   *tokenizer.BPE

	modelProj, userProj         haruProj
	latentProj, condProj        *nn.Linear
	tEmb, dtEmb, hEmb, omegaEmb haruScalarEmbed
	layers                      []haruAda
	final                       haruAda
	headEps                     float64

	latentScale, latentBias float32
	padEOPRows              [2][]float32 // the output embedding's PAD and EOP rows, F32
	act                     dtype.DType
	dev                     device.Device
}

// ParseHaruConfig reads config.json.
func ParseHaruConfig(raw []byte) (HaruConfig, error) {
	var c HaruConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return c, fmt.Errorf("haru config: %w", err)
	}
	if c.ModelType != "" && c.ModelType != "haru" {
		return c, fmt.Errorf("haru: model_type %q is not a Haru checkpoint", c.ModelType)
	}
	if len(c.RouterBias) > 0 && string(c.RouterBias) != "null" {
		return c, fmt.Errorf("haru: mixture-of-experts checkpoints (router_bias, Haru-122B) are not supported")
	}
	if c.SampleRate == 0 {
		c.SampleRate = 24000
	}
	if c.FrameSamples == 0 {
		c.FrameSamples = 3200
	}
	if c.Codec.FrameSamples() != c.FrameSamples {
		return c, fmt.Errorf("haru: codec ratios %v do not make %d samples a frame", c.Codec.Ratios, c.FrameSamples)
	}
	if c.LatentDim == 0 {
		c.LatentDim = 64
	}
	if c.Codec.LatentStd == 0 {
		c.Codec.LatentStd = 0.5
	}
	h := &c.Head
	if h.NormEps == 0 {
		h.NormEps = 1e-5
	}
	if h.NumSteps == 0 {
		h.NumSteps = 1
	}
	if h.GuidanceScale == 0 {
		h.GuidanceScale = 1.5
	}
	if h.FFNRatio == 0 {
		h.FFNRatio = 3
	}
	if h.IntervalEmbed == 0 {
		h.IntervalEmbed = 7
	}
	var lm struct {
		ModelType string `json:"model_type"`
		EOS       *int64 `json:"eos_token_id"`
	}
	if err := json.Unmarshal(c.LM, &lm); err != nil {
		return c, fmt.Errorf("haru config lm: %w", err)
	}
	if lm.ModelType != "" && lm.ModelType != "qwen3_5_text" {
		return c, fmt.Errorf("haru: backbone %q not supported (qwen3_5_text is)", lm.ModelType)
	}
	c.EOSID = -1
	if lm.EOS != nil {
		c.EOSID = *lm.EOS
	}
	return c, nil
}

// haruFile is repo's file: in the folder, else downloaded from the Hub.
func haruFile(repo, name string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return filepath.Join(repo, name), nil
	}
	return hub.Download(repo, "main", name)
}

// LoadHaru loads a Haru checkpoint (a folder or a Hub repo) onto dev; act is
// the backbone and head dtype (F32 or BF16, the release's). The codec runs in
// F32.
func LoadHaru(repo string, dev device.Device, act dtype.DType) (*Haru, error) {
	if act != dtype.F32 && act != dtype.BF16 {
		return nil, fmt.Errorf("haru: dtype %v (F32 or BF16)", act)
	}
	cp, err := haruFile(repo, "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(cp)
	if err != nil {
		return nil, err
	}
	cfg, err := ParseHaruConfig(raw)
	if err != nil {
		return nil, err
	}
	lmCfg, err := parseQwen35Config(cfg.LM)
	if err != nil {
		return nil, err
	}
	lmCfg.WeightDType = act
	lmCfg.lazyWeights = true
	var paths []string
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		if paths, err = filepath.Glob(filepath.Join(repo, "model*.safetensors")); err != nil || len(paths) == 0 {
			return nil, fmt.Errorf("haru: no safetensors in %s", repo)
		}
	} else if paths, err = hub.DownloadModelSafetensors(repo, "main"); err != nil {
		return nil, err
	}
	hf, meta, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	m := &Haru{Cfg: cfg, act: act, dev: dev, headEps: cfg.Head.NormEps}
	if m.LM, err = loadQwen35Tensors(lmCfg, hf, meta, "lm.", dev, Qwen35LoadOptions{}); err != nil {
		return nil, err
	}
	if m.LM.LMHead == nil || m.LM.TokenEmb == nil {
		return nil, fmt.Errorf("haru: the backbone has no output embedding")
	}
	H := lmCfg.HiddenSize
	if cfg.Head.HiddenSize != 0 && cfg.Head.HiddenSize != H {
		return nil, fmt.Errorf("haru: head hidden size %d, backbone %d", cfg.Head.HiddenSize, H)
	}
	for i, id := range []int64{cfg.PadID, cfg.EOPID} {
		if id < 0 || int(id) >= lmCfg.VocabSize {
			return nil, fmt.Errorf("haru: stream token %d outside the vocabulary", id)
		}
		row, err := m.LM.LMHead.W.Narrow(0, int(id), 1)
		if err == nil {
			row, err = ops.Cast(row, dtype.F32)
		}
		if err == nil {
			row, err = row.To(device.CPU())
		}
		if err == nil {
			row, err = row.Contiguous()
		}
		if err != nil {
			return nil, err
		}
		m.padEOPRows[i] = append([]float32(nil), tensor.MustSlice[float32](row)...)
	}
	scalar := func(name string) (float32, error) {
		t, ok := hf[name]
		if !ok {
			return 0, fmt.Errorf("haru: missing tensor %q", name)
		}
		delete(hf, name)
		if t.NumElements() != 1 {
			return 0, fmt.Errorf("haru: %s has %d values", name, t.NumElements())
		}
		c, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return 0, err
		}
		if c, err = c.Contiguous(); err != nil {
			return 0, err
		}
		return tensor.MustSlice[float32](c)[0], nil
	}
	if m.latentScale, err = scalar("latent_scale"); err != nil {
		return nil, err
	}
	if m.latentBias, err = scalar("latent_bias"); err != nil {
		return nil, err
	}
	ld := &haruLoader{hf: hf, dev: dev, dt: act}
	proj := func(p string) haruProj {
		return haruProj{fc1: ld.linear(p+".fc1", true), norm: ld.take(p + ".norm.weight"), fc2: ld.linear(p+".fc2", true)}
	}
	m.modelProj, m.userProj = proj("model_audio_proj"), proj("user_audio_proj")
	m.latentProj = ld.linear("head.latent_proj", false)
	m.condProj = ld.linear("head.cond_proj", false)
	se := func(p string) haruScalarEmbed {
		return haruScalarEmbed{fc1: ld.linear(p+".fc1", false), fc2: ld.linear(p+".fc2", false)}
	}
	m.tEmb, m.dtEmb, m.hEmb, m.omegaEmb = se("head.t_embed"), se("head.dt_embed"), se("head.h_embed"), se("head.omega_embed")
	for i := 0; ; i++ {
		p := "head.layers." + strconv.Itoa(i)
		if _, ok := hf[p+".ada.weight"]; !ok {
			break
		}
		m.layers = append(m.layers, haruAda{norm: ld.take(p + ".norm.weight"), ada: ld.linear(p+".ada", false),
			gate: ld.linear(p+".ffn.gate_proj", false), up: ld.linear(p+".ffn.up_proj", false), down: ld.linear(p+".ffn.down_proj", false)})
	}
	if cfg.Head.NumLayers != 0 && len(m.layers) != cfg.Head.NumLayers {
		return nil, fmt.Errorf("haru: %d head layers in the checkpoint, config says %d", len(m.layers), cfg.Head.NumLayers)
	}
	m.final = haruAda{ada: ld.linear("head.final.ada", false), proj: ld.linear("head.final.proj", false)}
	if ld.err != nil {
		return nil, ld.err
	}
	if m.Codec, err = loadHaruCodec(cfg.Codec, hf, "codec.", dev); err != nil {
		return nil, err
	}
	for k := range hf {
		return nil, fmt.Errorf("haru: unused tensor %q", k)
	}
	if tp, err := haruFile(repo, "tokenizer.json"); err == nil {
		if f, err := os.Open(tp); err == nil {
			m.Tok, err = tokenizer.LoadBPE(f)
			f.Close()
			if err != nil {
				return nil, fmt.Errorf("haru tokenizer: %w", err)
			}
		}
	}
	return m, nil
}

// Device and DType are where and how the backbone runs.
func (m *Haru) Device() device.Device { return m.dev }
func (m *Haru) DType() dtype.DType    { return m.act }

// ScaleLatents maps raw codec latents to the normalized space of the head
// and the projectors, (raw + bias) · scale in F32 (scale_latents).
func (m *Haru) ScaleLatents(raw []float32) []float32 {
	out := make([]float32, len(raw))
	for i, v := range raw {
		out[i] = (v + m.latentBias) * m.latentScale
	}
	return out
}

// UnscaleLatents is unscale_latents: normalized / scale − bias.
func (m *Haru) UnscaleLatents(z []float32) []float32 {
	out := make([]float32, len(z))
	for i, v := range z {
		out[i] = v/m.latentScale - m.latentBias
	}
	return out
}

func (m *Haru) actTensor(o *iop, data []float32, dims ...int) *tensor.Tensor {
	t := o.do(func() (*tensor.Tensor, error) { return tensor.New(data, dims, m.dev) })
	return o.cast(t, m.act)
}

func (p haruProj) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	h := o.lin(p.fc1, x)
	h = o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(h, p.norm, 1e-6) })
	return o.lin(p.fc2, h)
}

// Embed sums the three streams of T positions (embed): the text tokens,
// and the raw latents (T·D row-major, nil: none) of the model's and the
// user's audio, each zeroed where its mask is false (nil mask: all true).
// It returns (1, T, H) in the backbone dtype.
func (m *Haru) Embed(tokens []int64, model, user []float32, modelMask, userMask []bool) (*tensor.Tensor, error) {
	T, D := len(tokens), m.Cfg.LatentDim
	o := &iop{}
	ids := o.do(func() (*tensor.Tensor, error) { return tensor.New(tokens, []int{1, T}, m.dev) })
	x := o.do(func() (*tensor.Tensor, error) { return m.LM.TokenEmb.Forward(ids) })
	x = o.cast(x, m.act)
	for _, s := range []struct {
		p    haruProj
		lat  []float32
		mask []bool
	}{{m.modelProj, model, modelMask}, {m.userProj, user, userMask}} {
		if s.lat == nil {
			continue
		}
		if len(s.lat) != T*D {
			return nil, fmt.Errorf("haru: %d latent values for %d positions", len(s.lat), T)
		}
		y := s.p.forward(o, m.actTensor(o, m.ScaleLatents(s.lat), 1, T, D))
		if s.mask != nil {
			mv := make([]float32, T)
			for i, on := range s.mask {
				if on {
					mv[i] = 1
				}
			}
			y = o.mul(y, m.actTensor(o, mv, 1, T, 1))
		}
		x = o.add(x, y)
	}
	return x, o.err
}

// HaruStep is one backbone pass: the last position's hidden state (1, H)
// in the backbone dtype and its text logits (F32, the vocabulary).
type HaruStep struct {
	Hidden *tensor.Tensor
	Logits []float32
}

// Forward runs embeddings (1, T, H) on top of cache.
func (m *Haru) Forward(emb *tensor.Tensor, cache *KVCache) (HaruStep, error) {
	var hidden *tensor.Tensor
	m.LM.onHidden = func(h *tensor.Tensor) { hidden = h }
	m.LM.lastOnly = true
	defer func() { m.LM.onHidden, m.LM.lastOnly = nil, false }()
	T := emb.Dim(1)
	prior := 0
	if cache != nil {
		prior = cache.Len
	}
	logits, err := m.LM.forwardHidden(emb, 1, T, prior, m.dev, cache)
	if err != nil {
		return HaruStep{}, err
	}
	o := &iop{}
	last := o.reshape(o.narrow(hidden, 1, T-1, 1), 1, hidden.Dim(2))
	lg := o.toHost(o.cast(logits, dtype.F32))
	if o.err != nil {
		return HaruStep{}, o.err
	}
	return HaruStep{Hidden: last, Logits: append([]float32(nil), lg...)}, nil
}

// StreamLogitsF32 is logits_fp32 for PAD and EOP: hidden · row in F32 (the
// silence / start-speaking decision is often finer than BF16).
func (m *Haru) StreamLogitsF32(hidden *tensor.Tensor) ([2]float32, error) {
	o := &iop{}
	h := o.toHost(o.cast(hidden, dtype.F32))
	if o.err != nil {
		return [2]float32{}, o.err
	}
	var out [2]float32
	for i, row := range m.padEOPRows {
		var s float32
		for j, v := range row {
			s += h[j] * v
		}
		out[i] = s
	}
	return out, nil
}

// scalarFeatures are ScalarEmbed's sinusoidal features of v (already
// rounded to the head dtype): cos then sin of v · 10000^(−i/128), F32.
func scalarFeatures(v float32) []float32 {
	const half = 128
	f := make([]float32, 2*half)
	for i := range half {
		freq := float32(math.Exp(-math.Log(10000) * float64(i) / half))
		a := float64(v * freq)
		f[i] = float32(math.Cos(a))
		f[half+i] = float32(math.Sin(a))
	}
	return f
}

func (m *Haru) roundAct(v float32) float32 {
	if m.act == dtype.BF16 {
		return dtype.BF16FromF32(v).ToF32()
	}
	return v
}

func (e haruScalarEmbed) forward(o *iop, m *Haru, v float32) *tensor.Tensor {
	x := m.actTensor(o, scalarFeatures(m.roundAct(v)), 1, 256)
	return o.lin(e.fc2, o.silu(o.lin(e.fc1, x)))
}

func (m *Haru) headNorm(o *iop, x *tensor.Tensor) *tensor.Tensor {
	// rms_norm in F32, back to the head dtype.
	xf := o.cast(x, dtype.F32)
	if o.err != nil {
		return nil
	}
	ones := o.do(func() (*tensor.Tensor, error) { return tensor.Ones(dtype.F32, []int{x.Dim(-1)}, m.dev) })
	return o.cast(o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(xf, ones, m.headEps) }), m.act)
}

func (m *Haru) velocity(o *iop, z, cond *tensor.Tensor, t, h, guidance float32) *tensor.Tensor {
	c := o.add(cond, m.tEmb.forward(o, m, t))
	c = o.add(c, m.dtEmb.forward(o, m, float32(m.Cfg.Head.IntervalEmbed)))
	c = o.add(c, m.hEmb.forward(o, m, h))
	c = o.add(c, m.omegaEmb.forward(o, m, 1-1/guidance))
	c = o.silu(c)
	x := o.lin(m.latentProj, z)
	H := x.Dim(-1)
	chunk := func(t *tensor.Tensor, i int) *tensor.Tensor { return o.narrowC(t, 1, i*H, H) }
	for _, l := range m.layers {
		a := o.lin(l.ada, c)
		if o.err != nil {
			return nil
		}
		shift, scale, gate := chunk(a, 0), chunk(a, 1), chunk(a, 2)
		n := o.mul(m.headNorm(o, x), l.norm)
		n = o.add(o.mul(n, o.affine(scale, 1, 1)), shift)
		f := o.lin(l.down, o.mul(o.silu(o.lin(l.gate, n)), o.lin(l.up, n)))
		x = o.add(x, o.mul(gate, f))
	}
	a := o.lin(m.final.ada, c)
	if o.err != nil {
		return nil
	}
	shift, scale := chunk(a, 0), chunk(a, 1)
	n := o.add(o.mul(m.headNorm(o, x), o.affine(scale, 1, 1)), shift)
	return o.lin(m.final.proj, n)
}

// SampleHead is MeanFlowHead.sample: the hidden state (1, H) and noise
// (D values, rounded to the head dtype) to a normalized latent (D, F32),
// in the config's number of steps.
func (m *Haru) SampleHead(hidden *tensor.Tensor, noise []float32, guidance float64) ([]float32, error) {
	steps := m.Cfg.Head.NumSteps
	o := &iop{}
	z := m.actTensor(o, noise, 1, len(noise))
	cond := o.lin(m.condProj, o.cast(hidden, m.act))
	h := float32(1) / float32(steps)
	for i := range steps {
		v := m.velocity(o, z, cond, float32(i)*h, h, float32(guidance))
		if h != 1 {
			v = o.affine(v, float64(m.roundAct(h)), 0)
		}
		z = o.add(z, v)
	}
	out := o.toHost(o.cast(z, dtype.F32))
	if o.err != nil {
		return nil, o.err
	}
	return append([]float32(nil), out...), nil
}
