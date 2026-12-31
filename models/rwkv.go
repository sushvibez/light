package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// RWKV is an RWKV v5 (Eagle, x052) or v6 (Finch, x060) language model, the
// RNN with multi-head linear attention BlinkDL releases as .pth files and
// RWKV/*-HF repos mirror. A block is
//
//	x = x + att(ln1(x));  x = x + ffn(ln2(x))   (ln0 after the embedding)
//
// att, the time mix: token shift (v5 lerps each input with the previous
// token by a static mix; v6 "ddlerp"s with mixes from a LoRA of the
// shifted difference), receptance / key / value / gate projections, the
// WKV recurrence (ops.WKV; v5's decay is static per channel, v6's comes
// from a second LoRA), a GroupNorm per head (eps 64e-5), the SiLU gate and
// the output projection. ffn, the channel mix: token shift, sigmoid(r) ·
// value(relu(key)²). The state per layer is the two shifted inputs (in
// KVCache.Conv as (B, 2, C)) and the WKV state (KVCache.Rec, (B, H, N, N)).
//
// The computation follows BlinkDL's RWKV-LM / ChatRWKV in F32 with no
// fp16 layer rescaling; RWKV/v5-Eagle-*-HF's remote code normalises the
// heads with eps 1e-5 instead of x052's 64e-5 (on x / 8), this port keeps
// the official form.
type RWKV struct {
	Cfg    RWKVConfig
	Emb    *nn.Embedding
	Blocks []*rwkvBlock
	LNOut  idolNorm
	Head   *nn.Linear
	params int
	dev    device.Device
}

// RWKVConfig is read from the checkpoint's tensors (config.json only
// confirms the model type).
type RWKVConfig struct {
	Version                      int // 5 or 6
	VocabSize, Hidden, NumLayers int
	Heads, HeadSize, FFN         int
	MixLoRA, DecayLoRA           int // v6 LoRA widths
}

type rwkvBlock struct {
	LN0, LN1, LN2 idolNorm // LN0 only on layer 0 (W nil elsewhere)
	// time mix: v6 maa_{x,w,k,v,r,g} / v5 mix_{k,v,r,g} as (1, 1, C)
	Maa              map[string]*tensor.Tensor
	Maa1             *nn.Linear    // v6: C -> 5·MixLoRA
	Maa2             [5]*nn.Linear // v6: MixLoRA -> C for w, k, v, r, g
	Dec1, Dec2       *nn.Linear    // v6: C -> DecayLoRA -> C
	Decay            *tensor.Tensor
	U                *tensor.Tensor // (C,) time_faaaa
	R, K, V, G, O    *nn.Linear
	LNx              idolNorm
	FMixK, FMixR     *tensor.Tensor // (1, 1, C)
	FKey, FRec, FVal *nn.Linear
}

var _ CausalLM = (*RWKV)(nil)

func (m *RWKV) NumLayers() int     { return m.Cfg.NumLayers }
func (m *RWKV) VocabSize() int     { return m.Cfg.VocabSize }
func (m *RWKV) MaxContext() int    { return 1 << 20 } // a recurrent state has no length limit
func (m *RWKV) SlidingWindow() int { return 0 }
func (m *RWKV) ParamCount() int    { return m.params }

// rwkvKey maps an RWKV/*-HF name to BlinkDL's.
func rwkvKey(k string) string {
	r := strings.NewReplacer("rwkv.embeddings.", "emb.", "rwkv.ln_out.", "ln_out.", "rwkv.blocks.", "blocks.",
		".pre_ln.", ".ln0.", ".attention.", ".att.", ".feed_forward.", ".ffn.")
	k = r.Replace(k)
	for _, s := range []struct{ hf, bl string }{{"time_mix_key", "time_mix_k"}, {"time_mix_value", "time_mix_v"},
		{"time_mix_receptance", "time_mix_r"}, {"time_mix_gate", "time_mix_g"}} {
		if strings.HasSuffix(k, s.hf) {
			return strings.TrimSuffix(k, s.hf) + s.bl
		}
	}
	return k
}

// RWKVPth returns the BlinkDL-style .pth checkpoint path names: path
// itself when it is a .pth file, or the only .pth file of a folder with no
// config.json.
func RWKVPth(path string) (string, bool) {
	st, err := os.Stat(path)
	if err != nil {
		return "", false
	}
	if !st.IsDir() {
		return path, strings.EqualFold(filepath.Ext(path), ".pth")
	}
	if _, err := os.Stat(filepath.Join(path, "config.json")); err == nil {
		return "", false
	}
	if p, _ := filepath.Glob(filepath.Join(path, "*.pth")); len(p) == 1 {
		return p[0], true
	}
	return "", false
}

// RWKVPthModelType reads the tensor names (not the data) of a BlinkDL .pth
// file and returns the model_type its RWKV/*-HF conversion would carry:
// "rwkv6" (Finch, x060) or "rwkv5" (Eagle, x052).
func RWKVPthModelType(file string) (string, error) {
	pf, err := pth.Open(file, "")
	if err != nil {
		return "", err
	}
	defer pf.Close()
	infos := pf.Infos()
	has := func(n string) bool { _, ok := infos[n]; return ok }
	switch {
	case !has("emb.weight") || !has("blocks.0.ln1.weight"):
		return "", fmt.Errorf("rwkv: %s is not an RWKV checkpoint", file)
	case has("blocks.0.att.time_maa_w1"):
		return "rwkv6", nil
	case has("blocks.0.att.time_mix_k") && has("blocks.0.att.gate.weight"):
		return "rwkv5", nil
	}
	return "", fmt.Errorf("rwkv: %s is not an RWKV v5.2 / v6 checkpoint (RWKV-4 and v7 are not supported)", file)
}

// rwkvTensors reads a checkpoint: a BlinkDL .pth file (or a folder with
// one and no config.json), else a folder or HF repo in the RWKV/*-HF
// layout (safetensors or pytorch_model.bin). Names come back in BlinkDL's
// form, with the config.json head size when there is one (0 otherwise).
func rwkvTensors(path string) (map[string]*tensor.Tensor, int, error) {
	if file, ok := RWKVPth(path); ok {
		hf, err := pth.Load(file, "", device.CPU())
		return hf, 0, err
	}
	headSize := 0
	var cfgPath string
	var err error
	if st, e := os.Stat(path); e == nil && st.IsDir() {
		cfgPath = filepath.Join(path, "config.json")
	} else if cfgPath, err = hub.Download(path, "main", "config.json"); err != nil {
		return nil, 0, err
	}
	if raw, err := os.ReadFile(cfgPath); err == nil {
		var c struct {
			ModelType string `json:"model_type"`
			HeadSize  int    `json:"head_size"`
		}
		if err := json.Unmarshal(raw, &c); err != nil {
			return nil, 0, fmt.Errorf("rwkv config: %w", err)
		}
		if c.ModelType != "rwkv5" && c.ModelType != "rwkv6" {
			return nil, 0, fmt.Errorf("rwkv: model_type %q (rwkv5 or rwkv6)", c.ModelType)
		}
		headSize = c.HeadSize
	}
	hf, err := loadCheckpointTensors(path)
	if err != nil {
		return nil, 0, err
	}
	out := make(map[string]*tensor.Tensor, len(hf))
	for k, t := range hf {
		out[rwkvKey(k)] = t
	}
	return out, headSize, nil
}

// LoadRWKV loads an RWKV v5 / v6 checkpoint (see rwkvTensors) onto dev.
// The computation is F32; weightDT BF16 or F16 keeps the matmul weights
// in that storage (StoreWeights16).
func LoadRWKV(path string, dev device.Device, weightDT dtype.DType) (*RWKV, error) {
	hf, headSize, err := rwkvTensors(path)
	if err != nil {
		return nil, fmt.Errorf("rwkv: %w", err)
	}
	emb, ok := hf["emb.weight"]
	if !ok || emb.Rank() != 2 {
		return nil, fmt.Errorf("rwkv: no emb.weight")
	}
	cfg := RWKVConfig{VocabSize: emb.Dim(0), Hidden: emb.Dim(1)}
	for {
		if _, ok := hf["blocks."+strconv.Itoa(cfg.NumLayers)+".ln1.weight"]; !ok {
			break
		}
		cfg.NumLayers++
	}
	C := cfg.Hidden
	switch {
	case hf["blocks.0.att.time_maa_w1"] != nil:
		cfg.Version = 6
		w1, w2 := hf["blocks.0.att.time_maa_w1"], hf["blocks.0.att.time_decay_w1"]
		cfg.MixLoRA, cfg.DecayLoRA = w1.Dim(1)/5, w2.Dim(1)
	case hf["blocks.0.att.time_mix_k"] != nil && hf["blocks.0.att.gate.weight"] != nil:
		cfg.Version = 5
	default:
		return nil, fmt.Errorf("rwkv: not an RWKV v5.2 / v6 checkpoint (RWKV-4 and v7 are not supported)")
	}
	if cfg.NumLayers == 0 {
		return nil, fmt.Errorf("rwkv: no blocks")
	}
	if u := hf["blocks.0.att.time_faaaa"]; u != nil && u.Rank() == 2 {
		cfg.Heads, cfg.HeadSize = u.Dim(0), u.Dim(1)
	} else {
		if headSize == 0 {
			headSize = 64
		}
		cfg.HeadSize, cfg.Heads = headSize, C/headSize
	}
	if cfg.Heads*cfg.HeadSize != C {
		return nil, fmt.Errorf("rwkv: %d heads of %d for width %d", cfg.Heads, cfg.HeadSize, C)
	}
	if fk := hf["blocks.0.ffn.key.weight"]; fk != nil {
		cfg.FFN = fk.Dim(0)
	}
	m := &RWKV{Cfg: cfg, dev: dev}
	for _, t := range hf {
		m.params += t.NumElements()
	}
	l := &idolLoader{hf: hf, dev: dev}
	norm := func(name string) idolNorm {
		return idolNorm{W: l.param(name + ".weight"), B: l.param(name + ".bias"), Eps: 1e-5}
	}
	// vec uploads a (…, C) parameter as F32 in the given shape.
	vec := func(name string, dims ...int) *tensor.Tensor {
		t := l.param(name)
		if l.err != nil {
			return nil
		}
		if t.NumElements() != C {
			l.err = fmt.Errorf("%s has shape %v, want %d values", name, t.Shape(), C)
			return nil
		}
		t, l.err = t.Reshape(dims...)
		return t
	}
	// tlin builds a Linear from an (in, out) matrix (x @ W).
	tlin := func(name string, w *tensor.Tensor) *nn.Linear {
		if l.err != nil {
			return nil
		}
		if w == nil {
			l.err = fmt.Errorf("missing %s", name)
			return nil
		}
		t, err := florence2Transpose(w)
		if err != nil {
			l.err = fmt.Errorf("%s: %w", name, err)
			return nil
		}
		lin, err := nn.NewLinearUninit(t.Dim(1), t.Dim(0), false, dtype.F32, dev)
		if err == nil {
			err = copyExactCast(lin.W, map[string]*tensor.Tensor{name: t}, name)
		}
		l.err = err
		return lin
	}
	ew := l.param("emb.weight")
	if l.err != nil {
		return nil, fmt.Errorf("rwkv: %w", l.err)
	}
	if m.Emb, err = nn.NewEmbeddingFromWeight(ew); err != nil {
		return nil, err
	}
	for i := range cfg.NumLayers {
		p := "blocks." + strconv.Itoa(i) + "."
		a, f := p+"att.", p+"ffn."
		b := &rwkvBlock{Maa: map[string]*tensor.Tensor{}}
		if i == 0 {
			b.LN0 = norm(p + "ln0")
		}
		b.LN1, b.LN2 = norm(p+"ln1"), norm(p+"ln2")
		if cfg.Version == 6 {
			for _, c := range "xwkvrg" {
				b.Maa[string(c)] = vec(a+"time_maa_"+string(c), 1, 1, C)
			}
			b.Maa1 = tlin(a+"time_maa_w1", hf[a+"time_maa_w1"])
			if w2 := hf[a+"time_maa_w2"]; w2 == nil || w2.Rank() != 3 || w2.Dim(0) != 5 {
				return nil, fmt.Errorf("rwkv: %stime_maa_w2 missing or not (5, D, C)", a)
			} else if w2, err = w2.Contiguous(); err != nil {
				return nil, err
			} else {
				for j := range 5 {
					s, err := w2.Narrow(0, j, 1)
					if err == nil {
						s, err = s.Contiguous()
					}
					if err == nil {
						s, err = s.Reshape(w2.Dim(1), w2.Dim(2))
					}
					if err != nil {
						return nil, err
					}
					b.Maa2[j] = tlin(fmt.Sprintf("%stime_maa_w2[%d]", a, j), s)
				}
			}
			b.Dec1 = tlin(a+"time_decay_w1", hf[a+"time_decay_w1"])
			b.Dec2 = tlin(a+"time_decay_w2", hf[a+"time_decay_w2"])
			b.Decay = vec(a+"time_decay", 1, 1, C)
			b.FMixK, b.FMixR = vec(f+"time_maa_k", 1, 1, C), vec(f+"time_maa_r", 1, 1, C)
		} else {
			for _, c := range "kvrg" {
				b.Maa[string(c)] = vec(a+"time_mix_"+string(c), 1, 1, C)
			}
			b.Decay = vec(a+"time_decay", C)
			b.FMixK, b.FMixR = vec(f+"time_mix_k", 1, 1, C), vec(f+"time_mix_r", 1, 1, C)
		}
		b.U = vec(a+"time_faaaa", C)
		b.R, b.K, b.V, b.G, b.O = l.linear(a+"receptance"), l.linear(a+"key"), l.linear(a+"value"), l.linear(a+"gate"), l.linear(a+"output")
		b.LNx = idolNorm{W: l.param(a + "ln_x.weight"), B: l.param(a + "ln_x.bias"), Eps: 64e-5}
		b.FKey, b.FRec, b.FVal = l.linear(f+"key"), l.linear(f+"receptance"), l.linear(f+"value")
		if l.err != nil {
			return nil, fmt.Errorf("rwkv: layer %d: %w", i, l.err)
		}
		m.Blocks = append(m.Blocks, b)
	}
	m.LNOut = norm("ln_out")
	m.Head = l.linear("head")
	if l.err != nil {
		return nil, fmt.Errorf("rwkv: %w", l.err)
	}
	if weightDT == dtype.BF16 || weightDT == dtype.F16 {
		if _, err := StoreWeights16(m, weightDT); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// ForwardWithCache runs tokens (B, T) I64 and returns F32 logits (B, T, V);
// with a cache the shifted inputs and WKV states carry from call to call.
func (m *RWKV) ForwardWithCache(tokens *tensor.Tensor, cache *KVCache) (*tensor.Tensor, error) {
	if tokens.Rank() != 2 || tokens.DType() != dtype.I64 {
		return nil, fmt.Errorf("RWKV.Forward: tokens must be (B, T) I64, got %v %v", tokens.Shape(), tokens.DType())
	}
	if cache != nil && (len(cache.Conv) != m.NumLayers() || len(cache.Rec) != m.NumLayers()) {
		return nil, fmt.Errorf("RWKV.ForwardWithCache: cache has %d layers, model %d", len(cache.Conv), m.NumLayers())
	}
	T := tokens.Dim(1)
	o := &iop{}
	x := o.do(func() (*tensor.Tensor, error) { return m.Emb.Forward(tokens) })
	if x != nil && x.DType() != dtype.F32 {
		x = o.do(func() (*tensor.Tensor, error) { return ops.Cast(x, dtype.F32) })
	}
	for i, b := range m.Blocks {
		if b.LN0.W != nil {
			x = o.ln(x, b.LN0.W, b.LN0.B, b.LN0.Eps)
		}
		var prevA, prevF, state *tensor.Tensor
		if cache != nil && cache.Conv[i] != nil {
			prevA = o.cont(o.narrow(cache.Conv[i], 1, 0, 1))
			prevF = o.cont(o.narrow(cache.Conv[i], 1, 1, 1))
			state = cache.Rec[i]
		}
		h := o.ln(x, b.LN1.W, b.LN1.B, b.LN1.Eps)
		a, lastA, state := m.timeMix(o, b, h, prevA, state)
		x = o.add(x, a)
		h = o.ln(x, b.LN2.W, b.LN2.B, b.LN2.Eps)
		f, lastF := m.channelMix(o, b, h, prevF)
		x = o.add(x, f)
		if cache != nil && o.err == nil {
			cache.Conv[i], cache.Rec[i] = o.cat(1, lastA, lastF), state
		}
		if o.err != nil {
			return nil, fmt.Errorf("rwkv layer %d: %w", i, o.err)
		}
		prefillGC(m.dev, T, i)
	}
	x = o.ln(x, m.LNOut.W, m.LNOut.B, m.LNOut.Eps)
	logits := o.lin(m.Head, x)
	if o.err != nil {
		return nil, o.err
	}
	if cache != nil {
		if err := cache.advance(T); err != nil {
			return nil, err
		}
	}
	if logits.DType() != dtype.F32 {
		return ops.Cast(logits, dtype.F32)
	}
	return logits, nil
}

// cont makes a tensor contiguous.
func (o *iop) cont(t *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return t.Contiguous() })
}

// shift returns the token-shifted input (each position sees the previous
// one; the first sees prev, zeros when nil) and the last position, the
// next call's prev. x is (B, T, C).
func (m *RWKV) shift(o *iop, x, prev *tensor.Tensor) (shifted, last *tensor.Tensor) {
	if o.err != nil {
		return nil, nil
	}
	B, T, C := x.Dim(0), x.Dim(1), x.Dim(2)
	if prev == nil {
		prev = o.do(func() (*tensor.Tensor, error) { return tensor.Zeros(dtype.F32, []int{B, 1, C}, m.dev) })
	}
	last = o.cont(o.narrow(x, 1, T-1, 1))
	if T == 1 {
		return prev, last
	}
	return o.cat(1, prev, o.cont(o.narrow(x, 1, 0, T-1))), last
}

// timeMix is the attention half on the normed x (B, T, C): its output, the
// last position's input (the next shift) and the WKV state.
func (m *RWKV) timeMix(o *iop, b *rwkvBlock, x, prev, state *tensor.Tensor) (out, last, final *tensor.Tensor) {
	shifted, last := m.shift(o, x, prev)
	var xw, xk, xv, xr, xg, w *tensor.Tensor
	if m.Cfg.Version == 6 {
		xx := o.sub(shifted, x)
		t := o.un(ops.Tanh, o.lin(b.Maa1, o.add(x, o.mul(xx, b.Maa["x"]))))
		D := m.Cfg.MixLoRA
		mix := func(j int, key string) *tensor.Tensor {
			mj := o.lin(b.Maa2[j], o.cont(o.narrow(t, 2, j*D, D)))
			return o.add(x, o.mul(xx, o.add(mj, b.Maa[key])))
		}
		xw, xk, xv, xr, xg = mix(0, "w"), mix(1, "k"), mix(2, "v"), mix(3, "r"), mix(4, "g")
		w = o.add(o.lin(b.Dec2, o.un(ops.Tanh, o.lin(b.Dec1, xw))), b.Decay)
	} else {
		d := o.sub(x, shifted)
		mix := func(key string) *tensor.Tensor { return o.add(shifted, o.mul(d, b.Maa[key])) }
		xk, xv, xr, xg = mix("k"), mix("v"), mix("r"), mix("g")
		w = b.Decay
	}
	r, k, v := o.lin(b.R, xr), o.lin(b.K, xk), o.lin(b.V, xv)
	g := o.un(ops.SiLU, o.lin(b.G, xg))
	if o.err != nil {
		return nil, nil, nil
	}
	inPlace := x.Dim(1) == 1 && state != nil
	y, final, err := ops.WKV{Heads: m.Cfg.Heads, HeadSize: m.Cfg.HeadSize}.Forward(r, k, v, w, b.U, state, inPlace)
	if err != nil {
		o.err = err
		return nil, nil, nil
	}
	B, T, C := x.Dim(0), x.Dim(1), x.Dim(2)
	y = o.reshape(y, B*T, C, 1, 1)
	y = o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(y, b.LNx.W, b.LNx.B, m.Cfg.Heads, b.LNx.Eps) })
	y = o.reshape(y, B, T, C)
	return o.lin(b.O, o.mul(y, g)), last, final
}

// channelMix is the feed-forward half on the normed x (B, T, C).
func (m *RWKV) channelMix(o *iop, b *rwkvBlock, x, prev *tensor.Tensor) (out, last *tensor.Tensor) {
	shifted, last := m.shift(o, x, prev)
	var xk, xr *tensor.Tensor
	if m.Cfg.Version == 6 {
		xx := o.sub(shifted, x)
		xk, xr = o.add(x, o.mul(xx, b.FMixK)), o.add(x, o.mul(xx, b.FMixR))
	} else {
		d := o.sub(x, shifted)
		xk, xr = o.add(shifted, o.mul(d, b.FMixK)), o.add(shifted, o.mul(d, b.FMixR))
	}
	k := o.un(ops.Sqr, o.un(ops.Relu, o.lin(b.FKey, xk)))
	return o.mul(o.un(ops.Sigmoid, o.lin(b.FRec, xr)), o.lin(b.FVal, k)), last
}
