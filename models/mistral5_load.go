package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// mistral5DefaultSlots is the routed experts kept widened per MoE layer
// when LIGHT_EXPERT_SLOTS is unset (512 experts of 12.6 MB at BF16 each
// would not fit).
const mistral5DefaultSlots = 32

// LoadMistral5 loads a Mistral 5 consolidated checkpoint (params.json and
// consolidated-*.safetensors in dir) for text generation on dev. The
// vision tower, its adapter and the MTP head are not loaded.
func LoadMistral5(dir string, dev device.Device) (*Mistral5, error) {
	cfg, err := ReadMistral5Config(filepath.Join(dir, "params.json"))
	if err != nil {
		return nil, err
	}
	if cfg.Residual.Wide.Streams != 3 {
		return nil, fmt.Errorf("mistral5: %d residual streams, want 3", cfg.Residual.Wide.Streams)
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	return newMistral5(cfg, hf, dev)
}

// m5Loader builds Mistral 5's layers from the checkpoint's tensors.
type m5Loader struct {
	hf  map[string]*tensor.Tensor
	dev device.Device
	err error
}

func (l *m5Loader) get(name string) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t, ok := l.hf[name]
	if !ok {
		l.err = fmt.Errorf("mistral5: missing %s", name)
	}
	return t
}

// param is a tensor at F32 on the device.
func (l *m5Loader) param(name string) *tensor.Tensor {
	t := l.get(name)
	if l.err != nil {
		return nil
	}
	if t.DType() != dtype.F32 {
		if t, l.err = ops.Cast(t, dtype.F32); l.err != nil {
			return nil
		}
	}
	var out *tensor.Tensor
	out, l.err = t.To(l.dev)
	return out
}

// host is a tensor's values at F32.
func (l *m5Loader) host(name string) []float32 {
	t := l.get(name)
	if l.err != nil {
		return nil
	}
	if t.DType() != dtype.F32 {
		if t, l.err = ops.Cast(t, dtype.F32); l.err != nil {
			return nil
		}
	}
	c, err := t.Contiguous()
	if err != nil {
		l.err = err
		return nil
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...)
}

// linear is name.weight as stored (BF16), or, when name.qscale_weight is
// there, the MXFP8 weight vLLM serves: E4M3 codes of weight / scale under
// the (N, K/32) power-of-two scales.
func (l *m5Loader) linear(name string) *nn.Linear {
	w := l.get(name + ".weight")
	if l.err != nil {
		return nil
	}
	lin, err := nn.NewLinearPlaceholder(w.Dim(1), w.Dim(0), false, l.dev)
	if err != nil {
		l.err = err
		return nil
	}
	if sc, ok := l.hf[name+".qscale_weight"]; ok {
		codes, scale, err := mxfp8Weight(w, sc)
		if err != nil {
			l.err = fmt.Errorf("mistral5 %s: %w", name, err)
			return nil
		}
		if codes, l.err = codes.To(l.dev); l.err != nil {
			return nil
		}
		if scale, l.err = scale.To(l.dev); l.err != nil {
			return nil
		}
		l.err = lin.SetWeight(codes)
		lin.WBlockScale, lin.WBlock = scale, [2]int{1, w.Dim(1) / sc.Dim(1)}
		return lin
	}
	if w, l.err = w.To(l.dev); l.err == nil {
		l.err = lin.SetWeight(w)
	}
	return lin
}

// conn reads a wide-residual connection's logits under prefix (reader.
// read_logit, writer.write_logit, writer.discount.retention_logit).
func (l *m5Loader) conn(prefix string, maxForget float64) m5Conn {
	return m5Conn{Read: m5ReadFactors(l.host(prefix + "reader.read_logit")),
		Write:  m5Map(l.host(prefix+"writer.write_logit"), func(x float64) float64 { return 2 * m5Sigmoid(x) }),
		Retain: m5Map(l.host(prefix+"writer.discount.retention_logit"), func(x float64) float64 { return 1 - maxForget*m5Sigmoid(-x) })}
}

func m5Sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func m5Map(v []float32, f func(float64) float64) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(f(float64(x)))
	}
	return out
}

// m5ReadFactors is sigmoid(read_logit) rounded to BF16, the factor the
// fused read kernel multiplies a BF16 stream by.
func m5ReadFactors(logits []float32) []float32 {
	return m5Map(logits, func(x float64) float64 { return float64(bf16RoundF32(float32(m5Sigmoid(x)))) })
}

func newMistral5(cfg *Mistral5Config, hf map[string]*tensor.Tensor, dev device.Device) (*Mistral5, error) {
	l := &m5Loader{hf: hf, dev: dev}
	m := &Mistral5{Cfg: cfg, dev: dev, ones: map[int]*tensor.Tensor{}}
	m.Embed = l.get("tok_embeddings.weight")
	if l.err == nil && m.Embed.DType() != dtype.BF16 {
		return nil, fmt.Errorf("mistral5: tok_embeddings %v, want BF16", m.Embed.DType())
	}
	m.NormF = l.param("norm.weight")
	m.ReadF = m5ReadFactors(l.host("wide_residual_readout.read_logit"))
	m.Output = l.linear("output")
	mf := cfg.Residual.Wide.Retention.MaxForget
	g := cfg.GDP
	slots := mistral5DefaultSlots
	if n := envExpertSlots(); n > 0 {
		slots = n
	}
	for bi, spec := range cfg.Blocks {
		p := fmt.Sprintf("layers.%d.", spec.Sublayer)
		b := &m5Block{Spec: spec, AttnNorm: l.param(p + "attention_norm.weight"), AttnConn: l.conn(p+"attention_connection.", mf)}
		a := p + "attention."
		b.Wq, b.Wk, b.Wv, b.Wo = l.linear(a+"wq"), l.linear(a+"wk"), l.linear(a+"wv"), l.linear(a+"wo")
		if spec.Linear {
			b.WoGate, b.WDecay, b.WBeta = l.linear(a+"wo_gate"), l.linear(a+"w_decay"), l.linear(a+"w_beta")
			if l.err == nil {
				var parts []*tensor.Tensor
				for _, n := range []string{"q_conv1d", "k_conv1d", "v_conv1d"} {
					parts = append(parts, l.param(a+n+".weight"))
				}
				if l.err == nil {
					b.ConvW, l.err = ops.Concat(parts, 0)
				}
			}
			if l.err == nil && b.ConvW.Dim(1) != g.ConvKernel {
				l.err = fmt.Errorf("mistral5 %s: conv kernel %d, params.json says %d", a, b.ConvW.Dim(1), g.ConvKernel)
			}
			b.DtBias = l.param(a + "decay.dt_bias")
			if aLog := l.host(a + "decay.A_log"); l.err == nil {
				b.NegA, l.err = tensor.New(m5Map(aLog, func(x float64) float64 { return -math.Exp(x) }), []int{len(aLog)}, dev)
			}
			b.ONorm = l.param(a + "o_norm.weight")
		} else if spec.Indexer {
			ix := a + "indexer."
			b.Idx = &m5Indexer{QNormW: l.param(ix + "q_input_norm.weight"), QNormB: l.param(ix + "q_input_norm.bias"),
				KNormW: l.param(ix + "k_norm.weight"), KNormB: l.param(ix + "k_norm.bias"),
				WqB: l.linear(ix + "wq_b"), Wk: l.linear(ix + "wk"), Weights: l.linear(ix + "weights_proj")}
		}
		switch spec.FFN {
		case "dense":
			q := fmt.Sprintf("layers.%d.", spec.FFNSub)
			b.FFNNorm, b.FFNConn = l.param(q+"ffn_norm.weight"), l.conn(q+"ffn_connection.", mf)
			b.W1, b.W2 = l.linear(q+"ffn.ffn.w1"), l.linear(q+"ffn.ffn.w2")
		case "moe":
			b.FFNNorm, b.FFNConn = l.param(p+"ffn_norm.weight"), l.conn(p+"ffn_connection.", mf)
			b.W1, b.W2 = l.linear(p+"shared_experts.w1"), l.linear(p+"shared_experts.w2")
			b.ShortRead = m5ReadFactors(l.host(p + "shortcut_moe_reader.read_logit"))
			b.ShortNorm = l.param(p + "shortcut_moe_pre_norm.weight")
			b.Gate, b.RouterBias = l.linear(p+"gate"), l.host(p+"router_biases")
			b.Down, b.Up, b.LatNorm = l.linear(p+"routed_expert_down_proj"), l.linear(p+"routed_expert_up_proj"), l.param(p+"routed_expert_norm.weight")
			for e := range cfg.MoE.Experts {
				for _, w := range []string{".w1.weight", ".w1.weight_scale", ".w2.weight", ".w2.weight_scale"} {
					l.get(p + "experts." + strconv.Itoa(e) + w)
				}
			}
			prefix := p + "experts."
			if l.err == nil {
				b.Experts, l.err = nn.NewExpertCache(min(slots, cfg.MoE.Experts), func(e int) (*m5Expert, error) {
					return m5LoadExpert(hf, prefix+strconv.Itoa(e), dev)
				})
			}
		}
		if l.err != nil {
			return nil, fmt.Errorf("mistral5 block %d: %w", bi, l.err)
		}
		m.Blocks = append(m.Blocks, b)
	}
	if l.err != nil {
		return nil, l.err
	}
	return m, nil
}

// m5LoadExpert widens a routed expert's packed MXFP4 w1 / w2 to BF16
// (exact: an E2M1 value times a power of two).
func m5LoadExpert(hf map[string]*tensor.Tensor, name string, dev device.Device) (*m5Expert, error) {
	lin := func(n string) (*nn.Linear, error) {
		w, err := mxfp4ToBF16(hf[n+".weight"], hf[n+".weight_scale"])
		if err != nil {
			return nil, fmt.Errorf("mistral5 %s: %w", n, err)
		}
		if w, err = w.To(dev); err != nil {
			return nil, err
		}
		l, err := nn.NewLinearPlaceholder(w.Dim(1), w.Dim(0), false, dev)
		if err != nil {
			return nil, err
		}
		return l, l.SetWeight(w)
	}
	w1, err := lin(name + ".w1")
	if err != nil {
		return nil, err
	}
	w2, err := lin(name + ".w2")
	if err != nil {
		return nil, err
	}
	return &m5Expert{W1: w1, W2: w2}, nil
}

// u8Bytes is a U8 tensor's bytes on the host, read in place for a host
// tensor: keep t alive while they are used (they may be a file mapping).
func u8Bytes(t *tensor.Tensor) ([]byte, error) {
	c, err := t.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	return c.Storage().CPUBytes()[c.Offset() : c.Offset()+c.NumElements()], nil
}

// mxfp4ToBF16 widens a packed MXFP4 weight (N, K/2) U8 - two E2M1 codes a
// byte along K, the low nibble first - with its (N, K/32) E8M0 scales to a
// BF16 (N, K) tensor.
func mxfp4ToBF16(w, scale *tensor.Tensor) (*tensor.Tensor, error) {
	if w == nil || scale == nil || w.Rank() != 2 || scale.Rank() != 2 || w.Dim(0) != scale.Dim(0) || w.DType() != dtype.U8 || scale.DType() != dtype.U8 {
		return nil, fmt.Errorf("mxfp4 weight %v with scale %v", w, scale)
	}
	N, K, nb := w.Dim(0), 2*w.Dim(1), scale.Dim(1)
	if nb == 0 || K%nb != 0 {
		return nil, fmt.Errorf("mxfp4 weight %v with scale %v", w.Shape(), scale.Shape())
	}
	blk := K / nb
	pb, err := u8Bytes(w)
	if err != nil {
		return nil, err
	}
	sb, err := u8Bytes(scale)
	if err != nil {
		return nil, err
	}
	out := make([]byte, 2*N*K)
	m5Rows(N, func(i int) {
		for j := 0; j < K; j += 2 {
			b := pb[(i*K+j)/2]
			s := e8m0ToF32(sb[i*nb+j/blk])
			for h, code := range [2]byte{b & 0xF, b >> 4} {
				v := fp4E2M1[code] * s
				bits := math.Float32bits(v) >> 16 // exact: few mantissa bits
				o := 2 * (i*K + j + h)
				out[o], out[o+1] = byte(bits), byte(bits>>8)
			}
		}
	})
	// pb / sb may be w's and scale's mapped bytes (u8Bytes reads in place).
	runtime.KeepAlive(w)
	runtime.KeepAlive(scale)
	return tensor.FromBytes(out, dtype.BF16, []int{N, K}, device.CPU())
}

// mxfp8Weight rounds a BF16 / F32 weight (N, K) to E4M3 codes under its
// power-of-two block scales (N, K/blk) F32 - clamp(w / scale, ±448), round
// to nearest even - as vLLM's quantize_weight_to_mxfp8; returns the codes
// and the scales at F32.
func mxfp8Weight(w, scale *tensor.Tensor) (codes, sc *tensor.Tensor, err error) {
	if w.Rank() != 2 || scale.Rank() != 2 || scale.Dim(0) != w.Dim(0) || scale.Dim(1) == 0 || w.Dim(1)%scale.Dim(1) != 0 {
		return nil, nil, fmt.Errorf("mxfp8 weight %v with scale %v", w.Shape(), scale.Shape())
	}
	if sc, err = ops.Cast(scale, dtype.F32); err == nil {
		sc, err = sc.Contiguous()
	}
	if err != nil {
		return nil, nil, err
	}
	wf, err := ops.Cast(w, dtype.F32)
	if err == nil {
		wf, err = wf.Contiguous()
	}
	if err != nil {
		return nil, nil, err
	}
	N, K, nb := w.Dim(0), w.Dim(1), scale.Dim(1)
	blk := K / nb
	wv, sv := tensor.MustSlice[float32](wf), tensor.MustSlice[float32](sc)
	out := make([]byte, N*K)
	m5Rows(N, func(i int) {
		for j := range K {
			out[i*K+j] = e4m3RNE(wv[i*K+j] / sv[i*nb+j/blk])
		}
	})
	codes, err = tensor.FromBytes(out, dtype.F8E4M3, []int{N, K}, device.CPU())
	return codes, sc, err
}

// m5Rows runs f on rows 0..n-1, spread over GOMAXPROCS goroutines.
func m5Rows(n int, f func(i int)) {
	w := min(runtime.GOMAXPROCS(0), n)
	var wg sync.WaitGroup
	for g := range w {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := g * n / w; i < (g+1)*n/w; i++ {
				f(i)
			}
		}()
	}
	wg.Wait()
}

// e4m3RNE is v as an E4M3 (fn) code: clamped to ±448, rounded to nearest
// even.
func e4m3RNE(v float32) byte {
	var sign byte
	if math.Signbit(float64(v)) {
		sign, v = 0x80, -v
	}
	switch {
	case v != v:
		return 0x7F
	case v >= 448:
		return sign | 0x7E
	case v < 1.0/64: // subnormal: m · 2⁻⁹
		return sign | byte(math.RoundToEven(float64(v)*512)) // 8 rounds into the first normal (0x08)
	}
	bits := math.Float32bits(v)
	bits += 0x7FFFF + (bits>>20)&1 // round the 23-bit mantissa to 3 bits
	e := int(bits>>23) - 127 + 7
	m := byte(bits>>20) & 7
	if e > 15 || e == 15 && m == 7 {
		return sign | 0x7E
	}
	return sign | byte(e)<<3 | m
}

// IsMistral5 reports whether repo (a local folder or a Hugging Face repo)
// is a Mistral 5 consolidated checkpoint: a params.json with a
// hybrid_layer_pattern and no config.json.
func IsMistral5(repo string) bool {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		if _, err := os.Stat(filepath.Join(repo, "config.json")); err == nil {
			return false
		}
	} else if _, err := hub.Download(repo, "main", "config.json"); err == nil {
		return false
	}
	p, err := hub.Download(repo, "main", "params.json")
	if err != nil {
		return false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return false
	}
	var c struct {
		Pattern string `json:"hybrid_layer_pattern"`
	}
	return json.Unmarshal(raw, &c) == nil && c.Pattern != ""
}

// mistral5Snapshot is repo's folder with params.json, tekken.json and the
// consolidated shards (downloaded for a Hugging Face repo).
func mistral5Snapshot(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	p, err := hub.Download(repo, "main", "params.json")
	if err != nil {
		return "", err
	}
	if _, err := hub.Download(repo, "main", "tekken.json"); err != nil {
		return "", err
	}
	idx, err := hub.Download(repo, "main", "consolidated.safetensors.index.json")
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(idx)
	if err != nil {
		return "", err
	}
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &ix); err != nil {
		return "", err
	}
	files := map[string]bool{}
	for _, f := range ix.WeightMap {
		files[f] = true
	}
	for f := range files {
		if _, err := hub.Download(repo, "main", f); err != nil {
			return "", err
		}
	}
	return filepath.Dir(p), nil
}

// LoadMistral5Chat loads a Mistral 5 checkpoint (local folder or Hugging
// Face repo) for chat on dev.
func LoadMistral5Chat(repo string, dev device.Device) (CausalLM, error) {
	dir, err := mistral5Snapshot(repo)
	if err != nil {
		return nil, err
	}
	m, err := LoadMistral5(dir, dev)
	if err != nil {
		return nil, err
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	params := 0
	for _, p := range paths {
		if f, err := os.Open(p); err == nil {
			if infos, _, err := safetensors.Header(f); err == nil {
				for name, in := range infos {
					if !strings.HasPrefix(name, "mtp_") && !strings.HasPrefix(name, "vision_") {
						n := 1
						for _, d := range in.Shape {
							n *= d
						}
						params += n
					}
				}
			}
			f.Close()
		}
	}
	return &statefulLM[*Mistral5Cache]{fwd: m.ForwardWithCache, newCache: m.NewCache,
		layers: len(m.Blocks), vocab: m.Cfg.Vocab, maxCtx: m.Cfg.MaxContext(), params: params}, nil
}
