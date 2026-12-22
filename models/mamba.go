package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MambaConfig describes a Mamba-1 language model (MambaForCausalLM,
// state-spaces/mamba-*-hf): pre-norm residual blocks of the selective SSM
// mixer, no attention, no position encoding.
type MambaConfig struct {
	VocabSize, HiddenSize, NumLayers int
	Mixer                            ops.Mamba // Inner (intermediate_size), State, Rank (time_step_rank)
	ConvKernel                       int
	NormEps                          float64
	UseBias, UseConvBias             bool // in_proj / out_proj bias, conv1d bias
	TieEmbed                         bool
	WeightDType                      dtype.DType
}

func (cfg MambaConfig) activationDType() dtype.DType {
	if cfg.WeightDType == dtype.BF16 {
		return dtype.BF16
	}
	return dtype.F32
}

type mambaBlock struct {
	Norm                           *nn.RMSNorm
	InProj, XProj, DtProj, OutProj *nn.Linear     // DtProj without its bias (in Coef)
	ConvW, ConvB                   *tensor.Tensor // (E, K), (E,) F32
	Coef                           *tensor.Tensor // (E, N+2) F32: -exp(A_log), dt_proj.bias, D
}

// MambaLM is a Mamba-1 causal LM. The KV cache carries each layer's conv
// state (Conv) and SSM state (Rec); its K / V stay empty.
type MambaLM struct {
	Cfg       MambaConfig
	TokenEmb  *nn.Embedding
	Blocks    []*mambaBlock
	FinalNorm *nn.RMSNorm
	LMHead    *nn.Linear
}

var _ CausalLM = (*MambaLM)(nil)

func (m *MambaLM) NumLayers() int     { return m.Cfg.NumLayers }
func (m *MambaLM) VocabSize() int     { return m.Cfg.VocabSize }
func (m *MambaLM) MaxContext() int    { return 1 << 20 } // a recurrent state has no length limit
func (m *MambaLM) SlidingWindow() int { return 0 }

// ParamCount counts the checkpoint's parameters.
func (m *MambaLM) ParamCount() int {
	n := m.TokenEmb.Weight.NumElements() + m.FinalNorm.Weight.NumElements()
	if !m.Cfg.TieEmbed {
		n += m.LMHead.W.NumElements()
	}
	for _, b := range m.Blocks {
		for _, l := range []*nn.Linear{b.InProj, b.XProj, b.DtProj, b.OutProj} {
			for _, p := range l.Parameters() {
				n += p.NumElements()
			}
		}
		n += b.Norm.Weight.NumElements() + b.ConvW.NumElements() + b.Coef.NumElements()
		if m.Cfg.UseConvBias {
			n += b.ConvB.NumElements()
		}
	}
	return n
}

// ForwardWithCache runs tokens (B, T) I64 and returns F32 logits (B, T, V).
func (m *MambaLM) ForwardWithCache(tokens *tensor.Tensor, cache *KVCache) (*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("Mamba.Forward: tokens must be (B, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	T, dev := tokens.Dim(1), tokens.Device()
	if cache != nil && (len(cache.Conv) != m.NumLayers() || len(cache.Rec) != m.NumLayers()) {
		return nil, fmt.Errorf("Mamba.ForwardWithCache: cache has %d layers, model %d", len(cache.Conv), m.NumLayers())
	}
	h, err := m.TokenEmb.Forward(tokens)
	if err != nil {
		return nil, err
	}
	rows := T
	if cache != nil { // the states carry from slice to slice
		rows = mambaRows(dev)
	}
	for i, b := range m.Blocks {
		x, err := b.Norm.Forward(h)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if cache != nil {
			x, err = byRows(x, rows, func(x *tensor.Tensor) (*tensor.Tensor, error) { return m.mixer(b, x, cache, i) })
		} else {
			x, err = m.mixer(b, x, nil, i)
		}
		if err == nil {
			h, err = ops.Add(h, x)
		}
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		prefillGC(dev, T, i)
	}
	if h, err = m.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	if cache != nil {
		if err := cache.advance(T); err != nil {
			return nil, err
		}
	}
	logits, err := m.LMHead.Forward(h)
	if err != nil {
		return nil, err
	}
	if logits.DType() != dtype.F32 {
		return ops.Cast(logits, dtype.F32)
	}
	return logits, nil
}

// mixer is the Mamba-1 selective SSM block body on the normed x (B, T, D).
// Between in_proj and out_proj it computes in F32.
func (m *MambaLM) mixer(b *mambaBlock, x *tensor.Tensor, cache *KVCache, layer int) (*tensor.Tensor, error) {
	M := m.Cfg.Mixer
	act := m.Cfg.activationDType()
	proj, err := b.InProj.Forward(x) // (B, T, 2E): x | z
	if err != nil {
		return nil, err
	}
	var conv, rec *tensor.Tensor
	if cache != nil {
		conv, rec = cache.Conv[layer], cache.Rec[layer]
	}
	inPlace := x.Dim(1) == 1 && conv != nil && rec != nil
	xs, conv, err := M.Conv(proj, b.ConvW, b.ConvB, conv, inPlace)
	if err != nil {
		return nil, err
	}
	xin := xs
	if act != dtype.F32 {
		if xin, err = ops.Cast(xs, act); err != nil {
			return nil, err
		}
	}
	xdbc, err := b.XProj.Forward(xin) // (B, T, R + 2N)
	if err != nil {
		return nil, err
	}
	dtIn, err := xdbc.Narrow(2, 0, M.Rank)
	if err != nil {
		return nil, err
	}
	if dtIn, err = dtIn.Contiguous(); err != nil {
		return nil, err
	}
	dt, err := b.DtProj.Forward(dtIn) // (B, T, E), bias added in the scan
	if err != nil {
		return nil, err
	}
	y, rec, err := M.Scan(xs, dt, xdbc, proj, b.Coef, rec, inPlace)
	if err != nil {
		return nil, err
	}
	if cache != nil {
		cache.Conv[layer], cache.Rec[layer] = conv, rec
	}
	if act != dtype.F32 {
		if y, err = ops.Cast(y, act); err != nil {
			return nil, err
		}
	}
	return b.OutProj.Forward(y)
}

// mambaHFConfig is MambaConfig's config.json.
type mambaHFConfig struct {
	ModelType         string          `json:"model_type"`
	VocabSize         int             `json:"vocab_size"`
	HiddenSize        int             `json:"hidden_size"`
	StateSize         int             `json:"state_size"`
	NumHiddenLayers   int             `json:"num_hidden_layers"`
	IntermediateSize  int             `json:"intermediate_size"`
	Expand            int             `json:"expand"`
	ConvKernel        int             `json:"conv_kernel"`
	TimeStepRank      json.RawMessage `json:"time_step_rank"` // an int or "auto"
	LayerNormEpsilon  float64         `json:"layer_norm_epsilon"`
	HiddenAct         string          `json:"hidden_act"`
	UseBias           bool            `json:"use_bias"`
	UseConvBias       *bool           `json:"use_conv_bias"`
	TieWordEmbeddings *bool           `json:"tie_word_embeddings"`
}

func fetchMambaConfig(repo string) (MambaConfig, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return MambaConfig{}, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return MambaConfig{}, err
	}
	var hf mambaHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return MambaConfig{}, fmt.Errorf("mamba config: %w", err)
	}
	if hf.ModelType != "mamba" {
		return MambaConfig{}, fmt.Errorf("mamba: model_type %q", hf.ModelType)
	}
	if a := hf.HiddenAct; a != "" && a != "silu" {
		return MambaConfig{}, fmt.Errorf("mamba: hidden_act %q not supported (silu)", a)
	}
	D := hf.HiddenSize
	cfg := MambaConfig{
		VocabSize: hf.VocabSize, HiddenSize: D, NumLayers: hf.NumHiddenLayers,
		ConvKernel: hf.ConvKernel, NormEps: hf.LayerNormEpsilon, UseBias: hf.UseBias,
		UseConvBias: hf.UseConvBias == nil || *hf.UseConvBias,
		TieEmbed:    hf.TieWordEmbeddings == nil || *hf.TieWordEmbeddings,
	}
	E := hf.IntermediateSize
	if E == 0 {
		e := hf.Expand
		if e == 0 {
			e = 2
		}
		E = e * D
	}
	rank := int(math.Ceil(float64(D) / 16)) // "auto"
	var r int
	if len(hf.TimeStepRank) > 0 && json.Unmarshal(hf.TimeStepRank, &r) == nil && r > 0 {
		rank = r
	}
	cfg.Mixer = ops.Mamba{Inner: E, State: hf.StateSize, Rank: rank}
	if cfg.Mixer.State == 0 {
		cfg.Mixer.State = 16
	}
	if cfg.ConvKernel == 0 {
		cfg.ConvKernel = 4
	}
	if cfg.NormEps == 0 {
		cfg.NormEps = 1e-5
	}
	return cfg, nil
}

// LoadMambaFromHF loads a MambaForCausalLM checkpoint (state-spaces/
// mamba-130m-hf … mamba-2.8b-hf, or a local directory). weightDT is
// dtype.F32 or dtype.BF16 (the linears and the embedding; the conv, the
// scan and its parameters stay F32).
func LoadMambaFromHF(repo string, dev device.Device, weightDT dtype.DType) (*MambaLM, error) {
	cfg, err := fetchMambaConfig(repo)
	if err != nil {
		return nil, err
	}
	if weightDT != dtype.BF16 {
		weightDT = dtype.F32
	}
	cfg.WeightDType = weightDT
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, fmt.Errorf("mamba: %w", err)
	}
	if _, ok := hf["lm_head.weight"]; ok && hf["backbone.embeddings.weight"] != nil {
		cfg.TieEmbed = false
	}
	D, E, N, R, K := cfg.HiddenSize, cfg.Mixer.Inner, cfg.Mixer.State, cfg.Mixer.Rank, cfg.ConvKernel
	m := &MambaLM{Cfg: cfg}
	if m.TokenEmb, err = nn.NewEmbeddingUninit(cfg.VocabSize, D, weightDT, dev); err != nil {
		return nil, err
	}
	cp := func(dst *tensor.Tensor, name string) error { return copyExactCast(dst, hf, name) }
	if err := cp(m.TokenEmb.Weight, "backbone.embeddings.weight"); err != nil {
		return nil, err
	}
	norm := func(name string) (*nn.RMSNorm, error) {
		n, err := nn.NewRMSNormWithDType(D, cfg.NormEps, weightDT, dev)
		if err != nil {
			return nil, err
		}
		return n, cp(n.Weight, name)
	}
	lin := func(in, out int, bias bool, name string) (*nn.Linear, error) {
		l, err := nn.NewLinearEmpty(in, out, bias, weightDT, dev)
		if err != nil {
			return nil, err
		}
		if err := cp(l.W, name+".weight"); err != nil {
			return nil, err
		}
		if bias {
			return l, cp(l.B, name+".bias")
		}
		return l, nil
	}
	// f32 reads a tensor as F32 on dev in the given shape.
	f32 := func(name string, dims ...int) (*tensor.Tensor, error) {
		t, err := tensor.Zeros(dtype.F32, dims, dev)
		if err != nil {
			return nil, err
		}
		src, ok := hf[name]
		if !ok {
			return nil, fmt.Errorf("mamba: missing tensor %q", name)
		}
		if src.NumElements() != t.NumElements() {
			return nil, fmt.Errorf("mamba: %s has shape %v, want %v", name, src.Shape(), dims)
		}
		if src, err = src.Contiguous(); err != nil {
			return nil, err
		}
		if hf[name], err = src.Reshape(dims...); err != nil {
			return nil, err
		}
		return t, cp(t, name)
	}
	for i := range cfg.NumLayers {
		p := "backbone.layers." + strconv.Itoa(i) + "."
		mx := p + "mixer."
		b := &mambaBlock{}
		if b.Norm, err = norm(p + "norm.weight"); err != nil {
			return nil, err
		}
		if b.InProj, err = lin(D, 2*E, cfg.UseBias, mx+"in_proj"); err != nil {
			return nil, err
		}
		if b.XProj, err = lin(E, R+2*N, false, mx+"x_proj"); err != nil {
			return nil, err
		}
		if b.DtProj, err = lin(R, E, false, mx+"dt_proj"); err != nil {
			return nil, err
		}
		if b.OutProj, err = lin(E, D, cfg.UseBias, mx+"out_proj"); err != nil {
			return nil, err
		}
		if b.ConvW, err = f32(mx+"conv1d.weight", E, K); err != nil {
			return nil, err
		}
		if cfg.UseConvBias {
			if b.ConvB, err = f32(mx+"conv1d.bias", E); err != nil {
				return nil, err
			}
		} else if b.ConvB, err = tensor.Zeros(dtype.F32, []int{E}, dev); err != nil {
			return nil, err
		}
		aLog, okA := hf[mx+"A_log"]
		dtB, okB := hf[mx+"dt_proj.bias"]
		dSkip, okD := hf[mx+"D"]
		if !okA || !okB || !okD {
			return nil, fmt.Errorf("mamba: layer %d: missing A_log, dt_proj.bias or D", i)
		}
		if aLog, err = ops.Cast(aLog, dtype.F32); err != nil {
			return nil, err
		}
		if aLog, err = ops.Exp(aLog); err != nil {
			return nil, err
		}
		if aLog, err = ops.Neg(aLog); err != nil {
			return nil, err
		}
		if b.Coef, err = ops.MambaCoef(aLog, dtB, dSkip, dev); err != nil {
			return nil, fmt.Errorf("mamba: layer %d: %w", i, err)
		}
		delete(hf, mx+"A_log")
		delete(hf, mx+"dt_proj.bias")
		delete(hf, mx+"D")
		m.Blocks = append(m.Blocks, b)
	}
	if m.FinalNorm, err = norm("backbone.norm_f.weight"); err != nil {
		return nil, err
	}
	if cfg.TieEmbed {
		m.LMHead, err = nn.NewLinearTied(m.TokenEmb.Weight, false, dev)
	} else {
		m.LMHead, err = lin(D, cfg.VocabSize, false, "lm_head")
	}
	if err != nil {
		return nil, err
	}
	return m, nil
}
