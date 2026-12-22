package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TimesFM is Google's time-series forecasting foundation model
// (google-research/timesfm, Apache 2.0): a decoder-only transformer over
// patches of a univariate series that predicts the next output patch of
// point and quantile forecasts, decoding longer horizons autoregressively.
//
// Version 2.5 (google/timesfm-2.5-200m-pytorch, or the transformers
// conversion google/timesfm-2.5-200m-transformers) normalises each patch by
// running statistics, uses rotary positions, QK RMS norm and pre/post RMS
// norm around attention and the MLP, and has a separate continuous quantile
// head. Version 2.0 (google/timesfm-2.0-500m-pytorch, transformers names)
// normalises by the first patch's statistics, adds a frequency embedding,
// and uses a LayerNorm MLP with a single horizon head.
type TimesFM struct {
	// Version is 25 (TimesFM 2.5) or 20 (TimesFM 2.0, also 1.0).
	Version int
	// Patch is the input patch length, OutPatch the output patch length,
	// QuantileLen the continuous quantile head's length (2.5).
	Patch, OutPatch, QuantileLen int
	// Context is the default context length (2.0: the config's).
	Context int
	// Quantiles are the levels of the quantile outputs (0.1 ... 0.9).
	Quantiles []float64

	dim, heads, headDim int
	eps                 float64
	posEmb              bool
	minTS, maxTS        float64
	dev                 device.Device

	tok        timesfmRes
	layers     []*timesfmLayer
	point, qnt timesfmRes // 2.5 heads; 2.0 uses point as the horizon head
	freq       []float32  // 2.0 frequency embedding (freq_size, dim)
}

type timesfmRes struct{ in, out, res *nn.Linear }

type timesfmLayer struct {
	// 2.5: pre/post attention and feed-forward RMS norms; 2.0: preAttn only.
	preAttn, postAttn, preFF, postFF *tensor.Tensor
	qkv, o                           *nn.Linear
	qn, kn                           *tensor.Tensor
	scale                            *tensor.Tensor // per-dimension query scale
	ff0, ff1                         *nn.Linear
	lnW, lnB                         *tensor.Tensor // 2.0 MLP LayerNorm
}

// TimesFMOptions are the forecasting flags (timesfm.ForecastConfig).
type TimesFMOptions struct {
	// Horizon is the number of steps to forecast.
	Horizon int
	// Context is the most recent values used (0: 2.5 all of the series,
	// 2.0 the model's context length). Shorter series are zero padded in
	// front and masked; 2.5 rounds it up to a multiple of the patch.
	Context int
	// Freq is TimesFM 2.0's frequency class: 0 high (daily or finer),
	// 1 medium (weekly, monthly), 2 low (quarterly, yearly).
	Freq int
	// NormalizeInputs (2.5) normalises the context by its mean and
	// standard deviation before decoding.
	NormalizeInputs bool
	// ContinuousQuantiles (2.5) takes the quantiles from the continuous
	// quantile head (up to QuantileLen steps) instead of the point head.
	ContinuousQuantiles bool
	// FlipInvariance (2.5) averages the forecast of x with that of -x.
	FlipInvariance bool
	// InferPositive clamps the forecast at zero when the context has no
	// negative values.
	InferPositive bool
	// FixQuantileCrossing (2.5) makes the quantiles monotone from the median.
	FixQuantileCrossing bool
}

// DefaultTimesFMOptions are the flags TimesFM 2.5's README recommends.
func DefaultTimesFMOptions(horizon int) TimesFMOptions {
	return TimesFMOptions{Horizon: horizon, NormalizeInputs: true, ContinuousQuantiles: true,
		FlipInvariance: true, InferPositive: true, FixQuantileCrossing: true}
}

// TimesFMForecast is one series' forecast: the point forecast (the median
// for 2.5, the mean head for 2.0) and Quantiles[t][i] at level
// m.Quantiles[i].
type TimesFMForecast struct {
	Point     []float32
	Quantiles [][]float32
}

const (
	timesfmTolerance = 1e-6
	timesfmLimit     = 16384 // TimesFM 2.5's context + horizon limit
	timesfmRopeBase  = 10000.0
	timesfmNegInf    = -1e30
)

type timesfmConfig struct {
	PatchLength            int       `json:"patch_length"`
	ContextLength          int       `json:"context_length"`
	HorizonLength          int       `json:"horizon_length"`
	Quantiles              []float64 `json:"quantiles"`
	RMSNormEps             float64   `json:"rms_norm_eps"`
	UsePositionalEmbedding bool      `json:"use_positional_embedding"`
	MinTimescale           float64   `json:"min_timescale"`
	MaxTimescale           float64   `json:"max_timescale"`
}

// LoadTimesFM loads a TimesFM checkpoint: a model.safetensors file or a
// folder holding one. A config.json (or <file>.json) beside it is read when
// present; dimensions come from the weights. Weights run at F32.
func LoadTimesFM(path string, dev device.Device) (*TimesFM, error) {
	file := path
	if st, err := os.Stat(path); err == nil && st.IsDir() {
		file = filepath.Join(path, "model.safetensors")
	}
	hf, _, err := safetensors.LoadFiles([]string{file}, device.CPU())
	if err != nil {
		return nil, err
	}
	cfg := timesfmConfig{RMSNormEps: 1e-6, MinTimescale: 1, MaxTimescale: 10000}
	for _, c := range []string{strings.TrimSuffix(file, ".safetensors") + ".json", filepath.Join(filepath.Dir(file), "config.json")} {
		raw, err := os.ReadFile(c)
		if err != nil {
			continue
		}
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("timesfm %s: %w", c, err)
		}
		break
	}
	if len(cfg.Quantiles) == 0 {
		cfg.Quantiles = []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}
	}
	m := &TimesFM{Quantiles: cfg.Quantiles, eps: cfg.RMSNormEps, posEmb: cfg.UsePositionalEmbedding,
		minTS: cfg.MinTimescale, maxTS: cfg.MaxTimescale, dev: dev}
	l := &idolLoader{hf: hf, dev: dev}
	res := func(p, hidden string) timesfmRes {
		return timesfmRes{in: l.linear(p + "." + hidden), out: l.linear(p + ".output_layer"), res: l.linear(p + ".residual_layer")}
	}
	nq := len(cfg.Quantiles) + 1
	count := func(prefix string) int {
		n := 0
		for {
			found := false
			for k := range hf {
				if strings.HasPrefix(k, fmt.Sprintf("%s%d.", prefix, n)) {
					found = true
					break
				}
			}
			if !found {
				return n
			}
			n++
		}
	}
	// fuse concatenates q, k, v projection weights into one qkv weight.
	fuse := func(p string) string {
		var parts []float32
		var rows, cols int
		for _, n := range []string{"q_proj", "k_proj", "v_proj"} {
			w, ok := hf[p+n+".weight"]
			if !ok {
				l.err = fmt.Errorf("timesfm: missing %s%s.weight", p, n)
				return ""
			}
			rows, cols = rows+w.Dim(0), w.Dim(1)
			parts = append(parts, l.host(p+n+".weight")...)
		}
		hasB := false
		var bias []float32
		if _, ok := hf[p+"q_proj.bias"]; ok {
			hasB = true
			for _, n := range []string{"q_proj", "k_proj", "v_proj"} {
				bias = append(bias, l.host(p+n+".bias")...)
			}
		}
		if l.err != nil {
			return ""
		}
		w, err := tensor.New(parts, []int{rows, cols}, device.CPU())
		if err != nil {
			l.err = err
			return ""
		}
		hf[p+"qkv.weight"] = w
		if hasB {
			b, err := tensor.New(bias, []int{rows}, device.CPU())
			if err != nil {
				l.err = err
				return ""
			}
			hf[p+"qkv.bias"] = b
		}
		return p + "qkv"
	}
	switch {
	case hf["stacked_xf.0.attn.qkv_proj.weight"] != nil:
		m.Version = 25
		m.tok = res("tokenizer", "hidden_layer")
		for i := range count("stacked_xf.") {
			p := fmt.Sprintf("stacked_xf.%d.", i)
			m.layers = append(m.layers, &timesfmLayer{
				preAttn: l.param(p + "pre_attn_ln.scale"), postAttn: l.param(p + "post_attn_ln.scale"),
				preFF: l.param(p + "pre_ff_ln.scale"), postFF: l.param(p + "post_ff_ln.scale"),
				qkv: l.linear(p + "attn.qkv_proj"), o: l.linear(p + "attn.out"),
				qn: l.param(p + "attn.query_ln.scale"), kn: l.param(p + "attn.key_ln.scale"),
				scale: m.perDimScale(l, p+"attn.per_dim_scale.per_dim_scale"),
				ff0:   l.linear(p + "ff0"), ff1: l.linear(p + "ff1")})
		}
		m.point = res("output_projection_point", "hidden_layer")
		m.qnt = res("output_projection_quantiles", "hidden_layer")
	case hf["model.layers.0.self_attn.q_norm.weight"] != nil:
		m.Version = 25
		m.tok = res("model.input_ff_layer", "input_layer")
		for i := range count("model.layers.") {
			p := fmt.Sprintf("model.layers.%d.", i)
			m.layers = append(m.layers, &timesfmLayer{
				preAttn: l.param(p + "input_layernorm.weight"), postAttn: l.param(p + "post_attention_layernorm.weight"),
				preFF: l.param(p + "pre_feedforward_layernorm.weight"), postFF: l.param(p + "post_feedforward_layernorm.weight"),
				qkv: l.linear(fuse(p + "self_attn.")), o: l.linear(p + "self_attn.o_proj"),
				qn: l.param(p + "self_attn.q_norm.weight"), kn: l.param(p + "self_attn.k_norm.weight"),
				scale: m.perDimScale(l, p+"self_attn.scaling"),
				ff0:   l.linear(p + "mlp.fc1"), ff1: l.linear(p + "mlp.fc2")})
		}
		m.point = res("output_projection_point", "input_layer")
		m.qnt = res("output_projection_quantiles", "input_layer")
	case hf["decoder.layers.0.self_attn.q_proj.weight"] != nil:
		m.Version = 20
		m.tok = res("decoder.input_ff_layer", "input_layer")
		m.freq = l.host("decoder.freq_emb.weight")
		for i := range count("decoder.layers.") {
			p := fmt.Sprintf("decoder.layers.%d.", i)
			m.layers = append(m.layers, &timesfmLayer{
				preAttn: l.param(p + "input_layernorm.weight"),
				qkv:     l.linear(fuse(p + "self_attn.")), o: l.linear(p + "self_attn.o_proj"),
				scale: m.perDimScale(l, p+"self_attn.scaling"),
				ff0:   l.linear(p + "mlp.gate_proj"), ff1: l.linear(p + "mlp.down_proj"),
				lnW: l.param(p + "mlp.layer_norm.weight"), lnB: l.param(p + "mlp.layer_norm.bias")})
		}
		m.point = res("horizon_ff_layer", "input_layer")
		m.Context = cfg.ContextLength
		if m.Context == 0 {
			m.Context = 512
		}
	default:
		return nil, fmt.Errorf("timesfm: %s is not a TimesFM 2.0 / 2.5 checkpoint", file)
	}
	if l.err != nil {
		return nil, l.err
	}
	if len(m.layers) == 0 {
		return nil, errors.New("timesfm: no layers")
	}
	m.Patch = m.tok.in.InFeatures() / 2
	m.dim = m.tok.out.OutFeatures()
	m.headDim = m.layers[0].scale.NumElements()
	m.heads = m.dim / m.headDim
	if m.point.out.OutFeatures()%nq != 0 || m.dim%m.headDim != 0 {
		return nil, fmt.Errorf("timesfm: head of %d outputs for %d quantiles, dim %d, head dim %d",
			m.point.out.OutFeatures(), nq, m.dim, m.headDim)
	}
	m.OutPatch = m.point.out.OutFeatures() / nq
	if m.qnt.out != nil {
		m.QuantileLen = m.qnt.out.OutFeatures() / nq
	}
	if m.Version == 25 && m.OutPatch%m.Patch != 0 {
		return nil, fmt.Errorf("timesfm: output patch %d is not a multiple of the patch %d", m.OutPatch, m.Patch)
	}
	return m, nil
}

// perDimScale is softplus(p) * 1.442695041 / sqrt(head_dim), the learned
// per-dimension query scale (the attention itself is unscaled).
func (m *TimesFM) perDimScale(l *idolLoader, name string) *tensor.Tensor {
	v := l.host(name)
	if l.err != nil {
		return nil
	}
	s := make([]float32, len(v))
	r := 1.442695041 / math.Sqrt(float64(len(v)))
	for i, x := range v {
		s[i] = float32(r * math.Log1p(math.Exp(float64(x))))
	}
	t, err := tensor.New(s, []int{len(v)}, m.dev)
	if err != nil {
		l.err = err
	}
	return t
}

// Forecast forecasts each series (oldest value first; NaN marks a missing
// value: leading ones are dropped, the rest linearly interpolated).
func (m *TimesFM) Forecast(series [][]float64, o TimesFMOptions) ([]TimesFMForecast, error) {
	if o.Horizon <= 0 {
		return nil, fmt.Errorf("timesfm: horizon %d", o.Horizon)
	}
	out := make([]TimesFMForecast, len(series))
	for i, s := range series {
		x := timesfmClean(s)
		if len(x) == 0 {
			return nil, fmt.Errorf("timesfm: series %d has no values", i)
		}
		var err error
		if m.Version == 25 {
			out[i], err = m.forecast25(x, o)
		} else {
			out[i], err = m.forecast20(x, o)
		}
		if err != nil {
			return nil, fmt.Errorf("timesfm: series %d: %w", i, err)
		}
	}
	return out, nil
}

// timesfmClean drops leading NaNs and interpolates the others linearly
// (np.interp: constant past the last value), at F32 as TimesFM reads them.
func timesfmClean(s []float64) []float32 {
	first := 0
	for first < len(s) && math.IsNaN(s[first]) {
		first++
	}
	s = s[first:]
	out := make([]float32, len(s))
	prev := -1
	for i := 0; i <= len(s); i++ {
		if i < len(s) && math.IsNaN(s[i]) {
			continue
		}
		if i < len(s) {
			out[i] = float32(s[i])
		}
		for j := prev + 1; j < i; j++ {
			if i == len(s) {
				out[j] = float32(s[prev])
			} else {
				f := float64(j-prev) / float64(i-prev)
				out[j] = float32(s[prev] + f*(s[i]-s[prev]))
			}
		}
		prev = i
	}
	return out
}

func timesfmSafe(s float64) float64 {
	if s < timesfmTolerance {
		return 1
	}
	return s
}

// timesfmStats is the running (Welford-style) mean and standard deviation
// TimesFM 2.5 keeps over its patches.
type timesfmStats struct{ n, mu, sigma float64 }

func (st timesfmStats) update(x []float32, mask []bool) timesfmStats {
	var n, sum float64
	for i, v := range x {
		if !mask[i] {
			n++
			sum += float64(v)
		}
	}
	if n == 0 {
		return st
	}
	mu := sum / n
	var vr float64
	for i, v := range x {
		if !mask[i] {
			d := float64(v) - mu
			vr += d * d
		}
	}
	vr /= n
	nn := st.n + n
	nmu := (st.n*st.mu + mu*n) / nn
	nv := (st.n*st.sigma*st.sigma + n*vr + st.n*(st.mu-nmu)*(st.mu-nmu) + n*(mu-nmu)*(mu-nmu)) / nn
	return timesfmStats{nn, nmu, math.Sqrt(math.Max(nv, 0))}
}

// timesfmCache holds each layer's rotated keys and values (B, H, S, hd).
type timesfmCache struct{ k, v []*tensor.Tensor }

func (m *TimesFM) forecast25(x []float32, o TimesFMOptions) (TimesFMForecast, error) {
	p, op := m.Patch, m.OutPatch
	ctx := o.Context
	if ctx <= 0 {
		ctx = len(x)
	}
	ctx = (ctx + p - 1) / p * p
	hz := (o.Horizon + op - 1) / op * op
	if ctx+hz > timesfmLimit {
		return TimesFMForecast{}, fmt.Errorf("context %d + horizon %d is over TimesFM 2.5's %d", ctx, hz, timesfmLimit)
	}
	vals, mask := make([]float32, ctx), make([]bool, ctx)
	if len(x) >= ctx {
		copy(vals, x[len(x)-ctx:])
	} else {
		pad := ctx - len(x)
		copy(vals[pad:], x)
		for i := range pad {
			mask[i] = true
		}
	}
	positive := true
	for _, v := range vals {
		if v < 0 {
			positive = false
		}
	}
	mu, sigma := 0.0, 1.0
	if o.NormalizeInputs {
		mag := 1.0
		for _, v := range vals {
			mag = math.Max(mag, math.Abs(float64(v)))
		}
		var s, s2 float64
		for _, v := range vals {
			s += float64(v) / mag
		}
		mean := s / float64(ctx)
		for _, v := range vals {
			d := float64(v)/mag - mean
			s2 += d * d
		}
		mu, sigma = mean*mag, math.Sqrt(s2/float64(ctx-1))*mag
		ss := timesfmSafe(sigma)
		for i, v := range vals {
			vals[i] = float32((float64(v) - mu) / ss)
		}
	}
	rows := [][]float32{vals}
	if o.FlipInvariance {
		neg := make([]float32, ctx)
		for i, v := range vals {
			neg[i] = -v
		}
		rows = append(rows, neg)
	}
	full, qs, err := m.decode25(rows, mask, hz)
	if err != nil {
		return TimesFMForecast{}, err
	}
	nq := len(m.Quantiles) + 1
	med := nq / 2
	flipq := func(r []float32, j int) float32 {
		if j == 0 {
			return r[0]
		}
		return r[nq-j]
	}
	f, q := full[0], qs[0]
	if o.FlipInvariance {
		for t := range f {
			a, b := f[t], full[1][t]
			c := make([]float32, nq)
			for j := range nq {
				c[j] = (a[j] - flipq(b, j)) / 2
			}
			f[t] = c
		}
		for t := range q {
			a, b := q[t], qs[1][t]
			c := make([]float32, nq)
			for j := range nq {
				c[j] = (a[j] - flipq(b, j)) / 2
			}
			q[t] = c
		}
	}
	f = f[:o.Horizon]
	if o.ContinuousQuantiles {
		for t := range min(len(f), len(q)) {
			for j := 1; j < nq; j++ {
				if j != med {
					f[t][j] = q[t][j] - q[t][med] + f[t][med]
				}
			}
		}
	}
	if o.FixQuantileCrossing {
		for t := range f {
			for j := med - 1; j >= 1; j-- {
				f[t][j] = min(f[t][j], f[t][j+1])
			}
			for j := med + 1; j < nq; j++ {
				f[t][j] = max(f[t][j], f[t][j-1])
			}
		}
	}
	ss := timesfmSafe(sigma)
	res := TimesFMForecast{Point: make([]float32, len(f)), Quantiles: make([][]float32, len(f))}
	for t, r := range f {
		for j := range r {
			v := r[j]
			if o.NormalizeInputs {
				v = float32(float64(v)*ss + mu)
			}
			if o.InferPositive && positive {
				v = max(v, 0)
			}
			r[j] = v
		}
		res.Point[t] = r[med]
		res.Quantiles[t] = r[1:]
	}
	return res, nil
}

// decode25 is TimesFM 2.5's decode for rows sharing one mask: the prefill
// forecast of the last patch, then (hz-1)/OutPatch autoregressive steps
// that feed the median back. It returns per row the forecast (hz, q) and
// the continuous quantile head's output (QuantileLen, q), both renormalised.
func (m *TimesFM) decode25(rows [][]float32, mask []bool, hz int) ([][][]float32, [][][]float32, error) {
	p, op, B := m.Patch, m.OutPatch, len(rows)
	np := len(mask) / p
	skip := 0 // fully masked patches: no valid query attends them
	for skip < np && mask[skip*p+p-1] {
		skip++
	}
	S := np - skip
	stats := make([]timesfmStats, B)
	lastStat := make([]timesfmStats, B)
	tokens := make([]float32, 0, B*S*2*p)
	for b, x := range rows {
		for i := range np {
			xs, ms := x[i*p:(i+1)*p], mask[i*p:(i+1)*p]
			stats[b] = stats[b].update(xs, ms)
			if i < skip {
				continue
			}
			s := timesfmSafe(stats[b].sigma)
			for j, v := range xs {
				if ms[j] {
					tokens = append(tokens, 0)
				} else {
					tokens = append(tokens, float32((float64(v)-stats[b].mu)/s))
				}
			}
			for _, mk := range ms {
				tokens = append(tokens, b2f32(mk))
			}
		}
		lastStat[b] = stats[b]
	}
	cache := &timesfmCache{}
	pt, qt, err := m.step25(tokens, B, S, cache, true)
	if err != nil {
		return nil, nil, err
	}
	nq := len(m.Quantiles) + 1
	renorm := func(v []float32, st timesfmStats, L int) [][]float32 {
		s := timesfmSafe(st.sigma)
		out := make([][]float32, L)
		for t := range L {
			out[t] = make([]float32, nq)
			for j := range nq {
				out[t][j] = float32(float64(v[t*nq+j])*s + st.mu)
			}
		}
		return out
	}
	full := make([][][]float32, B)
	qs := make([][][]float32, B)
	for b := range B {
		full[b] = renorm(pt[b*op*nq:(b+1)*op*nq], lastStat[b], op)
		qs[b] = renorm(qt[b*m.QuantileLen*nq:(b+1)*m.QuantileLen*nq], lastStat[b], m.QuantileLen)
	}
	mp := op / p
	med := nq / 2
	noMask := make([]bool, p)
	for range (hz - 1) / op {
		tokens = tokens[:0]
		last := make([]timesfmStats, B)
		for b := range B {
			prev := full[b][len(full[b])-op:]
			for i := range mp {
				xs := make([]float32, p)
				for j := range p {
					xs[j] = prev[i*p+j][med]
				}
				stats[b] = stats[b].update(xs, noMask)
				s := timesfmSafe(stats[b].sigma)
				for _, v := range xs {
					tokens = append(tokens, float32((float64(v)-stats[b].mu)/s))
				}
				for range p {
					tokens = append(tokens, 0)
				}
			}
			last[b] = stats[b]
		}
		pt, _, err := m.step25(tokens, B, mp, cache, false)
		if err != nil {
			return nil, nil, err
		}
		for b := range B {
			full[b] = append(full[b], renorm(pt[b*op*nq:(b+1)*op*nq], last[b], op)...)
		}
	}
	return full, qs, nil
}

func b2f32(b bool) float32 {
	if b {
		return 1
	}
	return 0
}

// step25 runs S new tokens (B, S, 2p) through the stack, extending the
// cache, and returns the last token's point head output (B, OutPatch*q) and,
// when quant, the quantile head's (B, QuantileLen*q).
func (m *TimesFM) step25(tokens []float32, B, S int, cache *timesfmCache, quant bool) ([]float32, []float32, error) {
	o := &iop{}
	x := o.do(func() (*tensor.Tensor, error) { return tensor.New(tokens, []int{B, S, 2 * m.Patch}, m.dev) })
	x = m.res(o, m.tok, x)
	past := 0
	if len(cache.k) > 0 {
		past = cache.k[0].Dim(2)
	}
	pos := make([]int64, S)
	for i := range pos {
		pos[i] = int64(past + i)
	}
	pt := o.do(func() (*tensor.Tensor, error) { return tensor.New(pos, []int{S}, m.dev) })
	mask := m.causalMask(o, S, past+S)
	rms := func(x, w *tensor.Tensor) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, w, m.eps) })
	}
	H, hd, D := m.heads, m.headDim, m.dim
	for i, ly := range m.layers {
		qkv := o.reshape(o.lin(ly.qkv, rms(x, ly.preAttn)), B, S, 3, H, hd)
		part := func(j int) *tensor.Tensor {
			return o.reshape(o.perm(o.reshape(o.narrow(qkv, 2, j, 1), B, S, H, hd), 0, 2, 1, 3), B, H, S, hd)
		}
		q, k, v := part(0), part(1), part(2)
		q = o.do(func() (*tensor.Tensor, error) { return ops.RoPE(q, pt, timesfmRopeBase) })
		k = o.do(func() (*tensor.Tensor, error) { return ops.RoPE(k, pt, timesfmRopeBase) })
		q = o.mul(rms(q, ly.qn), ly.scale)
		k = rms(k, ly.kn)
		if o.err != nil {
			return nil, nil, o.err
		}
		if i < len(cache.k) {
			k, v = o.cat(2, cache.k[i], k), o.cat(2, cache.v[i], v)
			cache.k[i], cache.v[i] = k, v
		} else {
			cache.k, cache.v = append(cache.k, k), append(cache.v, v)
		}
		y := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, mask, 1) })
		y = o.lin(ly.o, o.reshape(o.perm(y, 0, 2, 1, 3), B, S, D))
		x = o.add(rms(y, ly.postAttn), x)
		f := o.lin(ly.ff1, o.un(ops.SiLU, o.lin(ly.ff0, rms(x, ly.preFF))))
		x = o.add(rms(f, ly.postFF), x)
	}
	last := o.reshape(o.narrow(x, 1, S-1, 1), B, D)
	pv := o.toHost(m.res(o, m.point, last))
	var qv []float32
	if quant {
		qv = o.toHost(m.res(o, m.qnt, last))
	}
	return pv, qv, o.err
}

// causalMask is the additive (S, K) mask of S new queries after K-S cached
// keys; nil when every query sees every key.
func (m *TimesFM) causalMask(o *iop, S, K int) *tensor.Tensor {
	if S == 1 {
		return nil
	}
	v := make([]float32, S*K)
	for i := range S {
		for j := K - S + i + 1; j < K; j++ {
			v[i*K+j] = timesfmNegInf
		}
	}
	return o.do(func() (*tensor.Tensor, error) { return tensor.New(v, []int{S, K}, m.dev) })
}

func (m *TimesFM) res(o *iop, r timesfmRes, x *tensor.Tensor) *tensor.Tensor {
	h := o.lin(r.out, o.un(ops.SiLU, o.lin(r.in, x)))
	return o.add(h, o.lin(r.res, x))
}

// forecast20 is TimesFM 2.0's decode (the original v1 loop): each step
// forecasts one output patch from the last Context values and appends its
// mean.
func (m *TimesFM) forecast20(x []float32, o TimesFMOptions) (TimesFMForecast, error) {
	p, op := m.Patch, m.OutPatch
	ctx := o.Context
	if ctx <= 0 {
		ctx = m.Context
	}
	if ctx%p != 0 {
		return TimesFMForecast{}, fmt.Errorf("context %d is not a multiple of the patch %d", ctx, p)
	}
	if o.Freq < 0 || o.Freq*m.dim >= len(m.freq) {
		return TimesFMForecast{}, fmt.Errorf("frequency %d out of range", o.Freq)
	}
	if len(x) > ctx {
		x = x[len(x)-ctx:]
	}
	positive := true
	for _, v := range x {
		if v < 0 {
			positive = false
		}
	}
	pad := ctx - len(x)
	vals := append(make([]float32, pad), x...)
	pads := make([]bool, pad+len(x)+o.Horizon)
	for i := range pad {
		pads[i] = true
	}
	nq := len(m.Quantiles) + 1
	var out [][]float32
	for len(out) < o.Horizon {
		start := len(vals) - ctx
		pv, err := m.step20(vals[start:], pads[start:start+ctx], o.Freq)
		if err != nil {
			return TimesFMForecast{}, err
		}
		for t := range op {
			r := pv[t*nq : (t+1)*nq]
			out = append(out, r)
			vals = append(vals, r[0])
		}
	}
	out = out[:o.Horizon]
	res := TimesFMForecast{Point: make([]float32, len(out)), Quantiles: make([][]float32, len(out))}
	for t, r := range out {
		if o.InferPositive && positive {
			for j := range r {
				r[j] = max(r[j], 0)
			}
		}
		res.Point[t] = r[0]
		res.Quantiles[t] = r[1:]
	}
	return res, nil
}

// step20 runs one TimesFM 2.0 window and returns the last patch's
// renormalised output (OutPatch, q) flattened.
func (m *TimesFM) step20(x []float32, pad []bool, freq int) ([]float32, error) {
	p := m.Patch
	np := len(x) / p
	// Statistics of the first patch with at least three values.
	sp := np - 1
	for i := range np {
		n := 0
		for _, b := range pad[i*p : (i+1)*p] {
			if !b {
				n++
			}
		}
		if n >= 3 {
			sp = i
			break
		}
	}
	var n, sum, s2 float64
	for j := sp * p; j < (sp+1)*p; j++ {
		if !pad[j] {
			n++
			sum += float64(x[j])
		}
	}
	mu := sum / math.Max(n, 1)
	for j := sp * p; j < (sp+1)*p; j++ {
		if !pad[j] {
			d := float64(x[j]) - mu
			s2 += d * d
		}
	}
	sigma := math.Max(math.Sqrt(s2/math.Max(n, 1)), timesfmTolerance)
	// Fully padded patches attend nothing that matters: drop them.
	skip := 0
	for skip < np {
		all := true
		for _, b := range pad[skip*p : (skip+1)*p] {
			all = all && b
		}
		if !all {
			break
		}
		skip++
	}
	S := np - skip
	tokens := make([]float32, 0, S*2*p)
	for i := skip; i < np; i++ {
		for j := i * p; j < (i+1)*p; j++ {
			if pad[j] {
				tokens = append(tokens, 0)
			} else {
				tokens = append(tokens, float32((float64(x[j])-mu)/sigma))
			}
		}
		for j := i * p; j < (i+1)*p; j++ {
			tokens = append(tokens, b2f32(pad[j]))
		}
	}
	o := &iop{}
	D := m.dim
	h := o.do(func() (*tensor.Tensor, error) { return tensor.New(tokens, []int{1, S, 2 * p}, m.dev) })
	h = m.res(o, m.tok, h)
	add := make([]float32, S*D)
	for s := range S {
		copy(add[s*D:], m.freq[freq*D:(freq+1)*D])
		if m.posEmb {
			half := D / 2
			inc := math.Log(m.maxTS/m.minTS) / math.Max(float64(half-1), 1)
			for i := range half {
				a := float64(float32(s)) * float64(float32(m.minTS*math.Exp(-float64(i)*inc)))
				add[s*D+i] += float32(math.Sin(a))
				add[s*D+half+i] += float32(math.Cos(a))
			}
		}
	}
	h = o.add(h, o.do(func() (*tensor.Tensor, error) { return tensor.New(add, []int{1, S, D}, m.dev) }))
	mask := m.causalMask(o, S, S)
	H, hd := m.heads, m.headDim
	for _, ly := range m.layers {
		a := o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(h, ly.preAttn, m.eps) })
		qkv := o.reshape(o.lin(ly.qkv, a), 1, S, 3, H, hd)
		part := func(j int) *tensor.Tensor {
			return o.reshape(o.perm(o.reshape(o.narrow(qkv, 2, j, 1), 1, S, H, hd), 0, 2, 1, 3), 1, H, S, hd)
		}
		q, k, v := o.mul(part(0), ly.scale), part(1), part(2)
		y := o.do(func() (*tensor.Tensor, error) { return nn.SDPAScaled(q, k, v, mask, 1) })
		h = o.add(h, o.lin(ly.o, o.reshape(o.perm(y, 0, 2, 1, 3), 1, S, D)))
		f := o.lin(ly.ff1, o.un(ops.Relu, o.lin(ly.ff0, o.ln(h, ly.lnW, ly.lnB, 1e-6))))
		h = o.add(h, f)
	}
	last := o.reshape(o.narrow(h, 1, S-1, 1), 1, D)
	pv := o.toHost(m.res(o, m.point, last))
	if o.err != nil {
		return nil, o.err
	}
	out := make([]float32, len(pv))
	for i, v := range pv {
		out[i] = float32(float64(v)*sigma + mu)
	}
	return out, nil
}
