package models

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/gguf"
	"github.com/sushvibez/light/internal/simd"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// NeuTTS Mini 1 (neuphonic/neutts-mini-1): an on-device TTS whose backbone
// writes continuous frames (12.5 per second) interleaved with timing events,
// a flow head that draws each frame, and a streaming decoder (a windowed
// transformer and a SEANet with snake activations) to 24 kHz audio. Port of
// the release's C++ runtime (runtime/src/runtime/models/minitts and
// runtime/src/engine/neutts_mini.cpp of github.com/neuphonic/neutts), whose
// three GGUF files (backbone, decoder, voice encoder) Light reads as they
// are; the q8_0 weights are dequantized to F32.
//
// The stream: -1 is a frame; the events are
//
//	0 FRAME, 1 EOS, 2..5 START+o, 6..9 END+o, 10..110 DUR+g
//
// where o places a word boundary at frame*0.08 + o*0.02 s and g is a length
// in 0.02 s steps (a word's duration, or the pause after it). A grammar
// forces the events the timing already decides, so each word gets exact
// start and end times: the word timings.
const (
	ntFrame  = 0
	ntEOS    = 1
	ntStart0 = 2
	ntEnd0   = 6
	ntDur0   = 10
	ntSteps  = 4
	ntDurMax = 100
	ntNE     = ntDur0 + ntDurMax + 1

	ntF   = 0.08
	ntRes = 0.02
	ntY   = 512 // the decoder's latent size, the voice files' frame size

	ntFrameIn = -1 // an element that is a frame
	ntBOSIn   = -2 // the BOS element
)

// NeuTTSMiniHParams is the backbone's minitts.* metadata.
type NeuTTSMiniHParams struct {
	TokVocab, XDim, D, Layers, Heads, FFN int
	HeadDepth, HeadWidth, ZDim, Table     int
	Lang0, TextUnit, Timestamps, Ev0, IPA int
	Languages                             []string
	FramesScale                           float32
}

// NeuTTSMiniSettings are the backbone's generation settings
// (minitts.settings.*).
type NeuTTSMiniSettings struct {
	Steps        int     // flow steps per frame
	Temp         float64 // the flow's noise variance
	Text, Voice  float64 // guidance: text (1 = off) and voice (0 = off)
	RefGap       bool    // draw the pause after the voice's last word first
	DurFloor     int     // the first word's shortest duration (0.02 s steps)
	EventTemp    float64
	R50          []float64 // frames per Qwen token, per language
	MaxFramesCap int
}

type ntBlock struct {
	ln1w, ln1b, qkv, o, ln2w, ln2b, w1, w2 []float32
}

type ntHeadBlock struct {
	lnw, lnb, mlp0w, mlp0b, mlp2w, mlp2b, adaw, adab []float32
	mid                                              int
}

type ntApp struct{ block, pass int }

// NeuTTSMini is the backbone with its flow head and text front end.
type NeuTTSMini struct {
	HP  NeuTTSMiniHParams
	Set NeuTTSMiniSettings

	emb, inp, bos, lnw, lnb, zproj, evw, evb []float32
	blocks                                   []ntBlock
	schedule                                 []ntApp
	loopGate                                 []float32
	loopEmb                                  []float32 // (gates, d) or nil

	hInpW, hInpB, hCondW, hCondB, hFadaW, hFadaB, hOutW, hOutB []float32
	hblocks                                                    []ntHeadBlock
	timeEmb                                                    []float32 // (steps, width)

	frMean, frDown, frUp []float32
	postA, postB         []float64

	// Quantized is true for the release's q8_0 weights: the runtime then
	// keeps its KV caches in F16 and uses the exp form of the tanh GELU.
	Quantized bool

	spm       *ntUnigram
	hangulPUA bool
	qwen      *tokenizer.BPE
	ropeInv   []float32
	pause     []float32 // the pause stand-in frame, or nil
}

// ntGGUF reads tensors of a GGUF file as F32 (dequantizing).
type ntGGUF struct {
	f    *gguf.File
	path string
	err  error
	q    bool // a block-quantized tensor was read
}

func openNtGGUF(path string) (*ntGGUF, *os.File, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	g, err := gguf.Open(fh)
	if err != nil {
		fh.Close()
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	return &ntGGUF{f: g, path: path}, fh, nil
}

func (g *ntGGUF) has(name string) bool { _, ok := g.f.Tensors[name]; return ok }

// t returns the tensor's values in file order (ne[0] fastest: a weight of
// ne [in, out] is the row-major (out, in) matrix).
func (g *ntGGUF) t(name string) []float32 {
	if g.err != nil {
		return nil
	}
	t, err := g.f.Tensor(name, device.CPU())
	if err != nil {
		g.err = fmt.Errorf("%s: %w", g.path, err)
		return nil
	}
	if t.DType().IsQuantized() {
		g.q = true
		if t, err = quant.Dequantize(t); err != nil {
			g.err = err
			return nil
		}
	} else if t.DType() != dtype.F32 {
		if t, err = castCPU(t, dtype.F32); err != nil {
			g.err = err
			return nil
		}
	}
	v, err := tensor.ToSlice[float32](t)
	if err != nil {
		g.err = err
	}
	return v
}

// dims is the tensor's ne (innermost first).
func (g *ntGGUF) dims(name string) []int {
	if i, ok := g.f.Tensors[name]; ok {
		return i.Dims
	}
	if g.err == nil {
		g.err = fmt.Errorf("%s: tensor %q not found", g.path, name)
	}
	return nil
}

func (g *ntGGUF) u(key string) int {
	v, ok := g.f.Int64(key)
	if !ok && g.err == nil {
		g.err = fmt.Errorf("%s: missing metadata %s", g.path, key)
	}
	return int(v)
}

func (g *ntGGUF) uOr(key string, d int) int {
	if v, ok := g.f.Int64(key); ok {
		return int(v)
	}
	return d
}

func (g *ntGGUF) fl(key string) float64 {
	v, ok := g.f.Float64(key)
	if !ok && g.err == nil {
		g.err = fmt.Errorf("%s: missing metadata %s", g.path, key)
	}
	return v
}

func (g *ntGGUF) flOr(key string, d float64) float64 {
	if v, ok := g.f.Float64(key); ok {
		return v
	}
	return d
}

func (g *ntGGUF) str(key string) string {
	s, _ := g.f.String(key)
	return s
}

func (g *ntGGUF) boolOr(key string, d bool) bool {
	if v, ok := g.f.Meta[key].(bool); ok {
		return v
	}
	return d
}

func (g *ntGGUF) strs(key string) []string {
	var out []string
	switch a := g.f.Meta[key].(type) {
	case []string:
		out = a
	case []any:
		for _, v := range a {
			s, _ := v.(string)
			out = append(out, s)
		}
	}
	return out
}

func (g *ntGGUF) nums(key string) []float64 {
	var out []float64
	add := func(v any) {
		switch x := v.(type) {
		case float32:
			out = append(out, float64(x))
		case float64:
			out = append(out, x)
		default:
			if i, ok := toInt64Any(x); ok {
				out = append(out, float64(i))
			}
		}
	}
	switch a := g.f.Meta[key].(type) {
	case []any:
		for _, v := range a {
			add(v)
		}
	case []float32:
		for _, v := range a {
			out = append(out, float64(v))
		}
	case []float64:
		out = a
	case []int32:
		for _, v := range a {
			out = append(out, float64(v))
		}
	case []uint32:
		for _, v := range a {
			out = append(out, float64(v))
		}
	}
	return out
}

func toInt64Any(v any) (int64, bool) {
	switch x := v.(type) {
	case int8:
		return int64(x), true
	case uint8:
		return int64(x), true
	case int16:
		return int64(x), true
	case uint16:
		return int64(x), true
	case int32:
		return int64(x), true
	case uint32:
		return int64(x), true
	case int64:
		return x, true
	case uint64:
		return int64(x), true
	case int:
		return int64(x), true
	}
	return 0, false
}

func (g *ntGGUF) ints(key string) []int {
	var out []int
	for _, v := range g.nums(key) {
		out = append(out, int(v))
	}
	return out
}

// LoadNeuTTSMini reads the backbone GGUF (neutts-backbone-q8_0.gguf).
func LoadNeuTTSMini(path string) (*NeuTTSMini, error) {
	g, fh, err := openNtGGUF(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	if a := g.str("general.architecture"); a != "minitts" {
		return nil, fmt.Errorf("%s: not a NeuTTS Mini backbone (general.architecture %q)", path, a)
	}
	k := func(s string) string { return "minitts." + s }
	m := &NeuTTSMini{}
	hp := &m.HP
	hp.TokVocab, hp.XDim, hp.D = g.u(k("tok_vocab")), g.u(k("xdim")), g.u(k("d"))
	hp.Layers, hp.Heads, hp.FFN = g.u(k("layers")), g.u(k("heads")), g.u(k("ffn"))
	hp.HeadDepth, hp.HeadWidth, hp.ZDim = g.u(k("head_depth")), g.u(k("head_width")), g.u(k("z_dim"))
	hp.Table, hp.Lang0, hp.TextUnit = g.u(k("table_size")), g.u(k("ids.lang0")), g.u(k("ids.text_unit"))
	hp.Timestamps, hp.Ev0, hp.IPA = g.u(k("ids.timestamps")), g.u(k("ids.ev0")), g.uOr(k("ids.n_ipa"), 0)
	hp.Languages = g.strs(k("languages"))
	hp.FramesScale = float32(g.fl(k("frames.scale")))
	if g.err != nil {
		return nil, g.err
	}
	if g.u(k("frames.k")) != hp.XDim {
		return nil, fmt.Errorf("%s: frames.k != xdim", path)
	}
	if hp.Ev0+ntNE+hp.IPA != hp.Table {
		return nil, fmt.Errorf("%s: unexpected table layout", path)
	}
	if hp.ZDim <= 0 || hp.D%hp.Heads != 0 {
		return nil, fmt.Errorf("%s: unsupported backbone shape", path)
	}
	s := &m.Set
	s.Steps, s.Temp, s.Text, s.Voice = g.u(k("settings.steps")), g.fl(k("settings.temp")), g.fl(k("settings.text")), g.fl(k("settings.voice"))
	s.RefGap = g.boolOr(k("settings.ref_gap"), false)
	s.DurFloor = g.uOr(k("settings.dur_floor"), 0)
	s.EventTemp = g.flOr(k("settings.event_temp"), 1)
	s.MaxFramesCap = g.u(k("settings.max_frames_cap"))
	s.R50 = g.nums(k("settings.r50"))
	if len(s.R50) != len(hp.Languages) {
		return nil, fmt.Errorf("%s: settings.r50 doesn't match languages", path)
	}

	m.emb, m.inp, m.bos = g.t("emb.weight"), g.t("inp.weight"), g.t("bos")
	m.lnw, m.lnb, m.zproj = g.t("ln.weight"), g.t("ln.bias"), g.t("zproj.weight")
	m.evw, m.evb = g.t("ev.weight"), g.t("ev.bias")
	for i := 0; i < hp.Layers; i++ {
		p := fmt.Sprintf("blocks.%d.", i)
		m.blocks = append(m.blocks, ntBlock{g.t(p + "ln1.weight"), g.t(p + "ln1.bias"), g.t(p + "qkv.weight"), g.t(p + "o.weight"),
			g.t(p + "ln2.weight"), g.t(p + "ln2.bias"), g.t(p + "w1.weight"), g.t(p + "w2.weight")})
	}
	nGates := 0
	if _, ok := g.f.Meta[k("loop.a")]; ok {
		a, b, n, use := g.u(k("loop.a")), g.u(k("loop.b")), g.u(k("loop.n")), g.u(k("loop.use"))
		mode := g.str(k("loop.mode"))
		if !(0 <= a && a < b && b <= hp.Layers && n >= 1 && 0 <= use && use <= n) || (mode != "range" && mode != "each") {
			return nil, fmt.Errorf("%s: unexpected loop configuration", path)
		}
		if mode == "each" {
			for i := 0; i < hp.Layers; i++ {
				m.schedule = append(m.schedule, ntApp{i, -1})
				if i >= a && i < b {
					for j := 0; j < use; j++ {
						m.schedule = append(m.schedule, ntApp{i, (i-a)*n + j})
					}
				}
			}
			nGates = n * (b - a)
		} else {
			for i := 0; i < b; i++ {
				m.schedule = append(m.schedule, ntApp{i, -1})
			}
			for p := 0; p < use; p++ {
				for i := a; i < b; i++ {
					m.schedule = append(m.schedule, ntApp{i, p})
				}
			}
			for i := b; i < hp.Layers; i++ {
				m.schedule = append(m.schedule, ntApp{i, -1})
			}
			nGates = n
		}
		m.loopGate = g.t("loop_gate")
		if g.err == nil && len(m.loopGate) != nGates {
			return nil, fmt.Errorf("%s: loop_gate doesn't fit the loop", path)
		}
		if g.has("loop_emb") {
			m.loopEmb = g.t("loop_emb")
		}
	} else {
		for i := 0; i < hp.Layers; i++ {
			m.schedule = append(m.schedule, ntApp{i, -1})
		}
	}
	m.hInpW, m.hInpB = g.t("head.inp.weight"), g.t("head.inp.bias")
	m.hCondW, m.hCondB = g.t("head.cond.weight"), g.t("head.cond.bias")
	m.hFadaW, m.hFadaB = g.t("head.fada.1.weight"), g.t("head.fada.1.bias")
	m.hOutW, m.hOutB = g.t("head.out.weight"), g.t("head.out.bias")
	for i := 0; i < hp.HeadDepth; i++ {
		p := fmt.Sprintf("head.blocks.%d.", i)
		hb := ntHeadBlock{g.t(p + "ln.weight"), g.t(p + "ln.bias"), g.t(p + "mlp.0.weight"), g.t(p + "mlp.0.bias"),
			g.t(p + "mlp.2.weight"), g.t(p + "mlp.2.bias"), g.t(p + "ada.1.weight"), g.t(p + "ada.1.bias"), 0}
		hb.mid = len(hb.mlp0b)
		m.hblocks = append(m.hblocks, hb)
	}
	m.frMean, m.frDown, m.frUp = g.t("frames.mean"), g.t("frames.down_t"), g.t("frames.up_t")
	if tag := g.str(k("post.tag")); tag != "" {
		m.postA, m.postB = g.nums(k("post.a")), g.nums(k("post.b"))
		if len(m.postA) != hp.XDim || len(m.postB) != hp.XDim {
			return nil, fmt.Errorf("%s: the output rescale's a and b aren't [xdim]", path)
		}
	}
	m.computeTimeEmb(g)
	if g.err != nil {
		return nil, g.err
	}
	m.Quantized = g.q
	if len(m.blocks) > 0 && len(m.blocks[0].qkv) != 3*hp.D*hp.D {
		return nil, fmt.Errorf("%s: unexpected qkv shape", path)
	}
	if m.spm, err = loadNtUnigram(g, k("spm.")); err != nil {
		return nil, err
	}
	m.hangulPUA = g.boolOr(k("spm.hangul_pua"), false)
	if m.qwen, err = loadNtQwen(g, k("qwen.")); err != nil {
		return nil, err
	}
	dh := hp.D / hp.Heads
	for i := 0; i < dh/2; i++ {
		e := float32(2*i) / float32(dh)
		m.ropeInv = append(m.ropeInv, 1/float32(math.Pow(10000, float64(e))))
	}
	if hp.XDim == len(ntPauseFrame) {
		m.pause = ntPauseFrame[:]
	}
	return m, nil
}

func (m *NeuTTSMini) computeTimeEmb(g *ntGGUF) {
	freq := g.t("head.times.0.freq")
	w0, b0 := g.t("head.times.0.mlp.0.weight"), g.t("head.times.0.mlp.0.bias")
	w2, b2 := g.t("head.times.0.mlp.2.weight"), g.t("head.times.0.mlp.2.bias")
	alpha := g.t("head.times.0.mlp.3.alpha")
	if g.err != nil {
		return
	}
	nf, W, S := len(freq), m.HP.HeadWidth, m.Set.Steps
	if len(w0) != 2*nf*W || len(w2) != W*W {
		g.err = fmt.Errorf("%s: unexpected time embedding shapes", g.path)
		return
	}
	m.timeEmb = make([]float32, S*W)
	in, h1, h2 := make([]float32, 2*nf), make([]float32, W), make([]float32, W)
	for s := 0; s < S; s++ {
		t := float32(float64(s) / float64(S))
		for j := 0; j < nf; j++ {
			a := t * freq[j]
			in[j] = float32(math.Cos(float64(a)))
			in[nf+j] = float32(math.Sin(float64(a)))
		}
		for o := 0; o < W; o++ {
			acc := 0.0
			for j := 0; j < 2*nf; j++ {
				acc += float64(w0[o*2*nf+j]) * float64(in[j])
			}
			h1[o] = ntSilu(float32(acc) + b0[o])
		}
		mean := 0.0
		for o := 0; o < W; o++ {
			acc := 0.0
			for j := 0; j < W; j++ {
				acc += float64(w2[o*W+j]) * float64(h1[j])
			}
			h2[o] = float32(acc) + b2[o]
			mean += float64(h2[o])
		}
		mean /= float64(W)
		v := 0.0
		for o := 0; o < W; o++ {
			d := float64(h2[o]) - mean
			v += d * d
		}
		den := float32(math.Sqrt(float64(float32(v/float64(W-1)) + 1e-5)))
		for o := 0; o < W; o++ {
			m.timeEmb[s*W+o] = h2[o] * alpha[o] / den
		}
	}
}

// LangIndex is the language's index in the model's list, or -1.
func (m *NeuTTSMini) LangIndex(iso string) int { return slices.Index(m.HP.Languages, iso) }

// ---------------------------------------------------------------- math

func ntSilu(x float32) float32 { return x / (1 + float32(math.Exp(float64(-x)))) }

// ntLinear sets out[r*O+o] = b[o] + sum_i x[r*I+i]*w[o*I+i] for n rows,
// splitting the outputs over goroutines when the product is large.
func ntLinear(out, x []float32, n, I int, w []float32, O int, b []float32) {
	do := func(o0, o1 int) {
		for r := 0; r < n; r++ {
			xr := x[r*I : r*I+I]
			orow := out[r*O : r*O+O]
			for o := o0; o < o1; o++ {
				orow[o] = ntDot(xr, w[o*I:o*I+I])
				if b != nil {
					orow[o] += b[o]
				}
			}
		}
	}
	work := n * I * O
	nt := runtime.GOMAXPROCS(0)
	if work < 1<<17 || nt < 2 || O < 2*nt {
		do(0, O)
		return
	}
	var wg sync.WaitGroup
	per := (O + nt - 1) / nt
	for o0 := 0; o0 < O; o0 += per {
		wg.Add(1)
		go func(o0 int) {
			defer wg.Done()
			do(o0, min(O, o0+per))
		}(o0)
	}
	wg.Wait()
}

func ntDot(a, b []float32) float32 { return simd.Dot(a, b) }

// ntLayerNorm is ggml_norm (population variance) with an optional affine.
func ntLayerNorm(out, x []float32, w, b []float32, eps float32) {
	n := len(x)
	sum := 0.0
	for _, v := range x {
		sum += float64(v)
	}
	mean := float32(sum / float64(n))
	ss := 0.0
	for _, v := range x {
		d := float64(v - mean)
		ss += d * d
	}
	scale := 1 / float32(math.Sqrt(float64(float32(ss/float64(n))+eps)))
	for i, v := range x {
		y := (v - mean) * scale
		if w != nil {
			y *= w[i]
		}
		if b != nil {
			y += b[i]
		}
		out[i] = y
	}
}

// ntRMSNorm is ggml_rms_norm times w.
func ntRMSNorm(out, x, w []float32, eps float32) {
	ss := 0.0
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	scale := 1 / float32(math.Sqrt(float64(float32(ss/float64(len(x)))+eps)))
	for i, v := range x {
		out[i] = v * scale * w[i]
	}
}

// ntRope rotates one head (NeoX halves) at position p.
func ntRope(v []float32, inv []float32, p int) {
	half := len(inv)
	fp := float32(p)
	for i := 0; i < half; i++ {
		ang := float64(fp * inv[i])
		c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
		x1, x2 := v[i], v[i+half]
		v[i] = x1*c - x2*s
		v[i+half] = x1*s + x2*c
	}
}

func ntGeluTanh(v float32, fast bool) float32 {
	const beta = float32(1.41421356237309504880 * 1.12837916709551257390 * 0.5)
	const kappa = float32(0.044715)
	if fast {
		inner := beta * (v + kappa*(v*v*v))
		return v / (1 + float32(math.Exp(float64(-2*inner))))
	}
	cube := v * v * v
	inner := beta * (v + kappa*cube)
	return 0.5 * v * (1 + float32(math.Tanh(float64(inner))))
}

func ntHalf(v float32) float32 { return dtype.HalfFromF32(v).ToF32() }

// ntSoftmaxRow is softmax(s*scale) in place over a row.
func ntSoftmaxRow(s []float32, scale float32) {
	mx := float32(math.Inf(-1))
	for i := range s {
		s[i] *= scale
		mx = max(mx, s[i])
	}
	sum := 0.0
	for i := range s {
		e := float32(math.Exp(float64(s[i] - mx)))
		s[i] = e
		sum += float64(e)
	}
	inv := float32(1 / sum)
	for i := range s {
		s[i] *= inv
	}
}

// ---------------------------------------------------------------- backbone

// ntElem is one input of the backbone: a token id (text, language, event),
// a frame (ntFrameIn with its x) or the BOS (ntBOSIn).
type ntElem struct {
	id int32
	x  []float32
}

// ntBranch is one guidance branch: its KV caches per scheduled block.
type ntBranch struct {
	k, v [][]float32 // per app: (n, d)
	n    int
}

func (m *NeuTTSMini) newBranch() *ntBranch {
	return &ntBranch{k: make([][]float32, len(m.schedule)), v: make([][]float32, len(m.schedule))}
}

// embed is the elements' input rows.
func (m *NeuTTSMini) embed(els []ntElem) []float32 {
	d, X := m.HP.D, m.HP.XDim
	x := make([]float32, len(els)*d)
	xin := make([]float32, X)
	proj := make([]float32, d)
	for i, e := range els {
		id := int(e.id)
		if id < 0 {
			id = 0
		}
		row := x[i*d : i*d+d]
		copy(row, m.emb[id*d:id*d+d])
		if e.id == ntFrameIn {
			for j := 0; j < X; j++ {
				xin[j] = ntHalf(e.x[j])
			}
			ntLinear(proj, xin, 1, X, m.inp, d, nil)
			for j := range row {
				row[j] += proj[j]
			}
		}
		if e.id == ntBOSIn {
			for j := range row {
				row[j] += m.bos[j]
			}
		}
	}
	return x
}

// append runs els through the backbone on branch br (after its cached
// elements) and returns z of the last element.
func (m *NeuTTSMini) append(br *ntBranch, els []ntElem) []float32 {
	x := m.forward(br, m.embed(els), len(els), nil)
	n, d := len(els), m.HP.D
	h := make([]float32, d)
	ntLayerNorm(h, x[(n-1)*d:n*d], m.lnw, m.lnb, 1e-5)
	z := make([]float32, m.HP.ZDim)
	ntLinear(z, h, 1, d, m.zproj, m.HP.ZDim, nil)
	return z
}

// forward runs n input rows x through the scheduled blocks, caching K and V
// in br (nil: a fresh causal pass). probs, when set, gets the attention
// probabilities of the apps it has entries for: probs[l] = (H, n, nkv).
func (m *NeuTTSMini) forward(br *ntBranch, x []float32, n int, probs map[int][]float32) []float32 {
	d, H := m.HP.D, m.HP.Heads
	dh := d / H
	if br == nil {
		br = m.newBranch()
	}
	n0 := br.n
	h := make([]float32, n*d)
	qkv := make([]float32, n*3*d)
	att := make([]float32, n*d)
	tmp := make([]float32, n*d)
	ff := make([]float32, n*m.HP.FFN)
	scale := 1 / float32(math.Sqrt(float64(dh)))
	var x0, u []float32
	apps := m.schedule
	for l, app := range apps {
		p := app.pass
		B := &m.blocks[app.block]
		if p >= 0 && (l == 0 || apps[l-1].pass != p) {
			x0 = slices.Clone(x)
			if m.loopEmb != nil {
				e := m.loopEmb[p*d : p*d+d]
				for i := 0; i < n; i++ {
					for j := 0; j < d; j++ {
						x[i*d+j] += e[j]
					}
				}
			}
			u = slices.Clone(x)
		}
		for i := 0; i < n; i++ {
			ntLayerNorm(h[i*d:i*d+d], x[i*d:i*d+d], B.ln1w, B.ln1b, 1e-5)
		}
		ntLinear(qkv, h, n, d, B.qkv, 3*d, nil)
		for i := 0; i < n; i++ {
			r := qkv[i*3*d:]
			for hh := 0; hh < 2*H; hh++ {
				ntRope(r[hh*dh:hh*dh+dh], m.ropeInv, n0+i)
			}
			k, v := r[d:2*d], r[2*d:3*d]
			if m.Quantized {
				k, v = slices.Clone(k), slices.Clone(v)
				for j := range k {
					k[j], v[j] = ntHalf(k[j]), ntHalf(v[j])
				}
			}
			br.k[l] = append(br.k[l], k...)
			br.v[l] = append(br.v[l], v...)
		}
		nkv := n0 + n
		var pr []float32
		if probs != nil {
			if _, ok := probs[l]; ok {
				pr = make([]float32, H*n*nkv)
				probs[l] = pr
			}
		}
		K, Vc := br.k[l], br.v[l]
		ntParallel(n*H, func(job int) {
			i, hh := job/H, job%H
			q := qkv[i*3*d+hh*dh : i*3*d+hh*dh+dh]
			L := n0 + i + 1
			s := make([]float32, L)
			for j := 0; j < L; j++ {
				s[j] = ntDot(q, K[j*d+hh*dh:j*d+hh*dh+dh])
			}
			ntSoftmaxRow(s, scale)
			if pr != nil {
				copy(pr[(hh*n+i)*nkv:], s)
			}
			o := att[i*d+hh*dh : i*d+hh*dh+dh]
			for c := range o {
				o[c] = 0
			}
			for j := 0; j < L; j++ {
				w := s[j]
				vr := Vc[j*d+hh*dh : j*d+hh*dh+dh]
				for c := range o {
					o[c] += w * vr[c]
				}
			}
		})
		ntLinear(tmp, att, n, d, B.o, d, nil)
		for i := range x {
			x[i] += tmp[i]
		}
		for i := 0; i < n; i++ {
			ntLayerNorm(h[i*d:i*d+d], x[i*d:i*d+d], B.ln2w, B.ln2b, 1e-5)
		}
		ntLinear(ff, h, n, d, B.w1, m.HP.FFN, nil)
		for i := range ff {
			ff[i] = ntGeluTanh(ff[i], m.Quantized)
		}
		ntLinear(tmp, ff, n, m.HP.FFN, B.w2, d, nil)
		for i := range x {
			x[i] += tmp[i]
		}
		if p >= 0 && (l+1 == len(apps) || apps[l+1].pass != p) {
			g := m.loopGate[p]
			for i := range x {
				x[i] = x0[i] + (x[i]-u[i])*g
			}
		}
	}
	br.n = n0 + n
	return x
}

// ntParallel runs f(0..n-1) over the CPUs.
func ntParallel(n int, f func(int)) {
	nt := min(runtime.GOMAXPROCS(0), n)
	if nt < 2 {
		for i := 0; i < n; i++ {
			f(i)
		}
		return
	}
	var wg sync.WaitGroup
	var mu sync.Mutex
	next := 0
	for t := 0; t < nt; t++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				i := next
				next++
				mu.Unlock()
				if i >= n {
					return
				}
				f(i)
			}
		}()
	}
	wg.Wait()
}

// logits is the event head on z.
func (m *NeuTTSMini) logits(z []float32) []float32 {
	l := make([]float32, ntNE)
	ntLinear(l, z, 1, m.HP.ZDim, m.evw, ntNE, m.evb)
	return l
}

// flow draws a frame from x0 (the scaled noise) by Euler steps of the flow
// head conditioned on z.
func (m *NeuTTSMini) flow(z, x0 []float32) []float32 {
	W, S, X := m.HP.HeadWidth, m.Set.Steps, m.HP.XDim
	cz := make([]float32, W)
	ntLinear(cz, z, 1, m.HP.ZDim, m.hCondW, W, m.hCondB)
	sy := make([]float32, S*W)
	for s := 0; s < S; s++ {
		for j := 0; j < W; j++ {
			sy[s*W+j] = ntSilu(m.timeEmb[s*W+j] + cz[j])
		}
	}
	ada := make([][]float32, len(m.hblocks))
	for b, B := range m.hblocks {
		ada[b] = make([]float32, S*3*W)
		ntLinear(ada[b], sy, S, W, B.adaw, 3*W, B.adab)
	}
	f := make([]float32, S*2*W)
	ntLinear(f, sy, S, W, m.hFadaW, 2*W, m.hFadaB)
	x := slices.Clone(x0)
	h, t := make([]float32, W), make([]float32, W)
	v := make([]float32, X)
	inv := 1 / float32(S)
	for i := 0; i < S; i++ {
		ntLinear(h, x, 1, X, m.hInpW, W, m.hInpB)
		for b, B := range m.hblocks {
			a := ada[b][i*3*W:]
			ntLayerNorm(t, h, B.lnw, B.lnb, 1e-6)
			for j := 0; j < W; j++ {
				t[j] = t[j]*(a[W+j]+1) + a[j]
			}
			mid := make([]float32, B.mid)
			ntLinear(mid, t, 1, W, B.mlp0w, B.mid, B.mlp0b)
			for j := range mid {
				mid[j] = ntSilu(mid[j])
			}
			ntLinear(t, mid, 1, B.mid, B.mlp2w, W, B.mlp2b)
			for j := 0; j < W; j++ {
				h[j] += a[2*W+j] * t[j]
			}
		}
		fi := f[i*2*W:]
		ntLayerNorm(t, h, nil, nil, 1e-6)
		for j := 0; j < W; j++ {
			t[j] = t[j]*(fi[W+j]+1) + fi[j]
		}
		ntLinear(v, t, 1, W, m.hOutW, X, m.hOutB)
		for j := range x {
			x[j] += v[j] * inv
		}
	}
	return x
}

// ntFrameDots is out[r*O+o] = sum_i in[r*I+i]*W[o*I+i] in float64.
func ntFrameDots(in []float64, n, I int, W []float32, O int, out []float64) {
	for r := 0; r < n; r++ {
		for o := 0; o < O; o++ {
			acc := 0.0
			for i := 0; i < I; i++ {
				acc += in[r*I+i] * float64(W[o*I+i])
			}
			out[r*O+o] = acc
		}
	}
}

// XOfY maps decoder latents (n, 512) to the backbone's frames (n, xdim).
func (m *NeuTTSMini) XOfY(y []float32, n int) []float32 {
	X := m.HP.XDim
	x := make([]float32, n*X)
	c, acc := make([]float64, ntY), make([]float64, X)
	for r := 0; r < n; r++ {
		for j := 0; j < ntY; j++ {
			c[j] = float64(y[r*ntY+j] - m.frMean[j])
		}
		ntFrameDots(c, 1, ntY, m.frDown, X, acc)
		for k := 0; k < X; k++ {
			x[r*X+k] = float32(acc[k]) / m.HP.FramesScale
		}
	}
	return x
}

// OutputY maps frames (n, xdim) to decoder latents (n, 512), with the
// model's output rescale.
func (m *NeuTTSMini) OutputY(x []float32, n int) []float32 {
	X := m.HP.XDim
	y := make([]float32, n*ntY)
	s, acc := make([]float64, X), make([]float64, ntY)
	for r := 0; r < n; r++ {
		for k := 0; k < X; k++ {
			s[k] = float64(x[r*X+k] * m.HP.FramesScale)
		}
		ntFrameDots(s, 1, X, m.frUp, ntY, acc)
		for j := 0; j < ntY; j++ {
			y[r*ntY+j] = m.frMean[j] + float32(acc[j])
		}
	}
	if m.postA == nil {
		return y
	}
	c, xs, dx, up := make([]float64, ntY), make([]float64, X), make([]float64, X), make([]float64, ntY)
	for r := 0; r < n; r++ {
		yr := y[r*ntY : r*ntY+ntY]
		for j := 0; j < ntY; j++ {
			c[j] = float64(yr[j] - m.frMean[j])
		}
		ntFrameDots(c, 1, ntY, m.frDown, X, xs)
		for k := 0; k < X; k++ {
			xp := float64(float32(xs[k]))
			dx[k] = m.postA[k]*xp + m.postB[k] - xp
		}
		ntFrameDots(dx, 1, X, m.frUp, ntY, up)
		for j := 0; j < ntY; j++ {
			yr[j] = float32(float64(yr[j]) + up[j])
		}
	}
	return y
}

// ---------------------------------------------------------------- sampling

// ntMT64 is std::mt19937_64.
type ntMT64 struct {
	mt  [312]uint64
	idx int
}

func newNtMT64(seed uint64) *ntMT64 {
	g := &ntMT64{}
	g.mt[0] = seed
	for i := 1; i < 312; i++ {
		g.mt[i] = 6364136223846793005*(g.mt[i-1]^(g.mt[i-1]>>62)) + uint64(i)
	}
	g.idx = 312
	return g
}

func (g *ntMT64) next() uint64 {
	const upper, lower = 0xFFFFFFFF80000000, 0x7FFFFFFF
	if g.idx >= 312 {
		for i := 0; i < 312; i++ {
			x := (g.mt[i] & upper) | (g.mt[(i+1)%312] & lower)
			xa := x >> 1
			if x&1 != 0 {
				xa ^= 0xB5026F5AA96619E9
			}
			g.mt[i] = g.mt[(i+156)%312] ^ xa
		}
		g.idx = 0
	}
	y := g.mt[g.idx]
	g.idx++
	y ^= (y >> 29) & 0x5555555555555555
	y ^= (y << 17) & 0x71D67FFFEDA60000
	y ^= (y << 37) & 0xFFF7EEE000000000
	y ^= y >> 43
	return y
}

func (g *ntMT64) unit() float32 { return float32(g.next()) / 18446744073709551616.0 }

// ntDraws is the runtime's NativeDraws: the flow noise from one generator
// and the event races' exponentials from another.
type ntDraws struct{ g, gc *ntMT64 }

func newNtDraws(seed uint64) *ntDraws {
	return &ntDraws{newNtMT64(seed), newNtMT64(seed ^ 0x9E3779B97F4A7C15)}
}

func (d *ntDraws) eps(out []float32) {
	for i := 0; i < len(out); i += 2 {
		var u, v, s float32
		for {
			u = 2*d.g.unit() - 1
			v = 2*d.g.unit() - 1
			s = u*u + v*v
			if !(s > 1 || s == 0) {
				break
			}
		}
		f := float32(math.Sqrt(float64(-2 * float32(math.Log(float64(s))) / s)))
		out[i] = u * f
		if i+1 < len(out) {
			out[i+1] = v * f
		}
	}
}

func (d *ntDraws) q(out []float32) {
	for i := range out {
		var v float32
		for {
			v = -float32(math.Log(float64(1 - d.gc.unit())))
			if v > 0 {
				break
			}
		}
		out[i] = v
	}
}

// ntDraw is the runtime's draw: the allowed event with the largest p/q
// (an exponential race, i.e. a sample from the softmax).
func ntDraw(lg []float32, al []bool, q []float32) int {
	mx := float32(math.Inf(-1))
	for i := range lg {
		if al[i] {
			mx = max(mx, lg[i])
		}
	}
	p := make([]float32, len(lg))
	var sum float32
	for i := range lg {
		if al[i] {
			p[i] = float32(math.Exp(float64(lg[i] - mx)))
			sum += p[i]
		}
	}
	inv := 1 / sum
	best, bv := -1, float32(-1)
	for i := range lg {
		p[i] *= inv
		r := p[i] / q[i]
		if best < 0 || r > bv {
			best, bv = i, r
		}
	}
	return best
}

// ---------------------------------------------------------------- grammar

type ntPhase int

const (
	ntFree ntPhase = iota
	ntStress
	ntOpen
	ntGap
	ntPause
	ntTrail
)

type ntGrammar struct {
	nUnits, done               int
	phase                      ntPhase
	lastEnd, start, end, until float64
	hasEnd                     bool
}

func newNtGrammar(n int, refTimed bool) *ntGrammar {
	g := &ntGrammar{nUnits: n}
	if refTimed && n > 0 {
		g.phase = ntPause
	}
	return g
}

func ntTime(frames, o int) float64 { return float64(frames)*ntF + float64(o)*ntRes }

func ntSlot(t float64, frames int) (int, bool) {
	j0 := float64(frames) * ntF
	o := int(math.RoundToEven((t - j0) / ntRes))
	return o, 0 <= o && o < ntSteps && math.Abs(t-(j0+float64(o)*ntRes)) < 1e-6
}

// allowed fills al with the events allowed after frames frames, or returns
// the one event the timing forces (al untouched then).
func (g *ntGrammar) allowed(frames int, al []bool) int {
	for i := range al {
		al[i] = false
	}
	switch g.phase {
	case ntGap:
		last := g.done == g.nUnits
		o, _ := ntSlot(g.lastEnd, frames)
		e := int(math.RoundToEven(g.lastEnd / ntRes))
		for k := 1; k <= ntDurMax; k++ {
			al[ntDur0+k] = !last || (e+k)%ntSteps == 0
		}
		if last {
			al[ntEOS] = o == 0
		} else if o >= 0 && o < ntSteps {
			al[ntStart0+o] = true
		}
		return -1
	case ntPause, ntTrail:
		if o, fits := ntSlot(g.until, frames); fits {
			if g.phase == ntTrail {
				return ntEOS
			}
			return ntStart0 + o
		}
		al[ntFrame] = true
		return -1
	case ntStress:
		for k := 1; k <= ntDurMax; k++ {
			al[ntDur0+k] = true
		}
		return -1
	case ntOpen:
		if !g.hasEnd {
			al[ntFrame] = true
			for o := 0; o < ntSteps; o++ {
				al[ntEnd0+o] = ntTime(frames, o) >= g.start+ntRes-1e-6
			}
			return -1
		}
		if o, fits := ntSlot(g.end, frames); fits {
			return ntEnd0 + o
		}
		al[ntFrame] = true
		return -1
	}
	al[ntFrame] = true
	if g.done < g.nUnits {
		for o := 0; o < ntSteps; o++ {
			al[ntStart0+o] = ntTime(frames, o) >= g.lastEnd-1e-6
		}
		return -1
	}
	al[ntEOS] = true
	return -1
}

func (g *ntGrammar) advance(c, frames int) {
	switch {
	case c >= ntStart0 && c < ntEnd0:
		g.start = ntTime(frames, c-ntStart0)
		g.phase = ntStress
	case g.phase == ntGap && c >= ntDur0 && c < ntNE:
		g.until = g.lastEnd + float64(c-ntDur0)*ntRes
		if g.done == g.nUnits {
			g.phase = ntTrail
		} else {
			g.phase = ntPause
		}
	case c >= ntDur0 && c < ntNE:
		g.end = g.start + float64(c-ntDur0)*ntRes
		g.hasEnd = true
		g.phase = ntOpen
	case c >= ntEnd0 && c < ntDur0:
		if g.hasEnd {
			g.lastEnd = g.end
		} else {
			g.lastEnd = ntTime(frames, c-ntEnd0)
		}
		g.done++
		g.hasEnd = false
		g.phase = ntGap
	}
}

// ntParseStream reads the word spans out of a stream.
func ntParseStream(stream []int32) (units [][2]float64, viol []string) {
	j := 0
	pending, open, afterEnd := false, false, false
	var pendT, openT float64
	openD := 0
	var durs, gaps []int
	for _, c32 := range stream {
		c := int(c32)
		gapSlot := afterEnd
		afterEnd = false
		if c == -1 {
			j++
			if pending {
				viol = append(viol, "START without DUR")
				pending = false
			}
			continue
		}
		switch {
		case c >= ntStart0 && c < ntEnd0:
			if open {
				viol = append(viol, "START inside a unit")
			}
			pending = true
			pendT = ntTime(j, c-ntStart0)
			open = false
		case gapSlot && c >= ntDur0 && c < ntNE:
			gaps[len(gaps)-1] = c - ntDur0
		case c >= ntDur0 && c < ntNE:
			if !pending {
				viol = append(viol, "DUR outside a START")
				continue
			}
			open = true
			openT = pendT
			openD = c - ntDur0
			pending = false
		case c >= ntEnd0 && c < ntDur0:
			if !open {
				viol = append(viol, "END outside a unit")
				continue
			}
			units = append(units, [2]float64{openT, ntTime(j, c-ntEnd0)})
			durs = append(durs, openD)
			open = false
			gaps = append(gaps, 0)
			afterEnd = true
		}
	}
	if open || pending {
		viol = append(viol, "unit left open")
	}
	for i, u := range units {
		if math.Abs((u[1]-u[0])-float64(durs[i])*ntRes) > 1e-6 {
			viol = append(viol, "stated DUR differs from END")
		}
	}
	for i := 0; i+1 < len(units); i++ {
		if math.Abs(units[i+1][0]-(units[i][1]+float64(gaps[i])*ntRes)) > 1e-6 {
			viol = append(viol, "START differs from stated pause")
		}
	}
	if len(units) > 0 && math.Abs(float64(j)*ntF-(units[len(units)-1][1]+float64(gaps[len(gaps)-1])*ntRes)) > 1e-6 {
		viol = append(viol, "trailing silence differs from stated pause")
	}
	return units, viol
}

// ---------------------------------------------------------------- generation

// NeuTTSMiniVoice is a voice: its latents (frames, 512), the backbone's
// frames of them, and its timed stream (-1 per frame and the timing events).
type NeuTTSMiniVoice struct {
	Frames int
	Y      []float32
	X      []float32
	Stream []int32
	Units  []string // the transcript's whitespace units (normalised)
}

// ntPrompt is the backbone's prompt for one request.
type ntPrompt struct {
	iso           string
	prefix, text  []int32
	units         []string
	nUnits        int
	maxFrames     int
	typicalFrames float64
}

// ntResult is what generate makes.
type ntResult struct {
	stream      []int32
	x           []float32
	frames      int
	eos         bool
	units       [][2]float64
	violations  []string
	pauseFrames int
}

// generate is Generator::run on the CPU path: the conditional branch (the
// prompt, the voice's stream and the speech so far), the voice-dropped
// branch (no voice) and, when the text guidance is on, the text-dropped
// branch; the reference gap; then a frame or an event per step.
// ntForce teacher-forces generate: the events and fed-back frames are the
// given stream's and frames' (another run's), while each frame Light draws
// itself goes to Own and each drawn event that differs is counted.
type ntForce struct {
	Stream []int32
	X      []float32
	Own    []float32 // Light's own frames, one per forced frame
	Differ int       // drawn events that differ from the forced ones
}

func (m *NeuTTSMini) generate(pr *ntPrompt, voice *NeuTTSMiniVoice, draws *ntDraws, trace func(step int, z []float32)) (*ntResult, error) {
	return m.generateForced(pr, voice, draws, trace, nil)
}

func (m *NeuTTSMini) generateForced(pr *ntPrompt, voice *NeuTTSMiniVoice, draws *ntDraws, trace func(step int, z []float32), force *ntForce) (*ntResult, error) {
	S := m.Set
	X := m.HP.XDim
	if pr.nUnits <= 0 {
		return nil, fmt.Errorf("neutts: the text has no speech units")
	}
	res := &ntResult{}
	rs := slices.Clone(voice.Stream)
	rx := voice.X
	timed := slices.ContainsFunc(rs, func(c int32) bool { return c >= 0 })
	useT, useV := S.Text != 1, S.Voice != 0
	mf := pr.maxFrames

	var headC, headT []ntElem
	for _, id := range pr.prefix {
		headC = append(headC, ntElem{id: id})
		headT = append(headT, ntElem{id: id})
	}
	for _, id := range pr.text {
		headC = append(headC, ntElem{id: id})
	}
	headC = append(headC, ntElem{id: ntBOSIn})
	headT = append(headT, ntElem{id: ntBOSIn})
	headV := slices.Clone(headC)
	streamElems := func(st []int32, from, to int, fi *int, out []ntElem) []ntElem {
		for i := from; i < to; i++ {
			if st[i] == -1 {
				out = append(out, ntElem{id: ntFrameIn, x: rx[*fi*X : *fi*X+X]})
				*fi++
			} else {
				out = append(out, ntElem{id: int32(m.HP.Ev0) + st[i]})
			}
		}
		return out
	}
	var zc, zv, zt []float32
	zg := make([]float32, m.HP.ZDim)
	guide := func() {
		for i := range zg {
			g := zc[i]
			if useT {
				g = zt[i] + float32(S.Text)*(zc[i]-zt[i])
			}
			if useV {
				g = g + float32(S.Voice)*(zc[i]-zv[i])
			}
			zg[i] = g
		}
	}
	fiC, fiT := 0, 0
	e := -1
	if S.RefGap && timed {
		for i, c := range rs {
			if c >= ntEnd0 && c < ntDur0 {
				e = i
			}
		}
	}
	nv := len(rs)
	if e >= 0 {
		nv = e + 1
	}
	brC, brV, brT := m.newBranch(), m.newBranch(), m.newBranch()
	ec := streamElems(rs, 0, nv, &fiC, slices.Clone(headC))
	var et []ntElem
	if useT {
		et = streamElems(rs, 0, nv, &fiT, slices.Clone(headT))
	}
	zc = m.append(brC, ec)
	if useV {
		zv = m.append(brV, headV)
	}
	if useT {
		zt = m.append(brT, et)
	}

	type gapPlan struct {
		endS, P, R, until float64
		kept, pause       int
	}
	plan := func(g int) gapPlan {
		var gp gapPlan
		nfr := voice.Frames
		gp.endS = float64(fiC)*ntF + float64(rs[e]-ntEnd0)*ntRes
		gp.P = gp.endS + float64(g)*ntRes
		gp.R = float64(nfr) * ntF
		gp.kept = min(nfr, int(math.Floor(gp.P/ntF+1e-6)))
		gp.until = math.RoundToEven((gp.P-float64(gp.kept)*ntF)/ntRes) * ntRes
		if m.pause != nil {
			gr := newNtGrammar(pr.nUnits, timed)
			gr.phase, gr.until = ntPause, gp.until
			al := make([]bool, ntNE)
			n, c := 0, 0
			for {
				if c = gr.allowed(n, al); c >= 0 || n+1 >= mf {
					break
				}
				n++
			}
			if c >= ntStart0 && c < ntEnd0 && n >= 2 {
				gp.pause = n - 1
			}
		}
		return gp
	}
	var pauseEl []ntElem
	refDone := false
	var refUntil float64
	if e >= 0 {
		guide()
		lg := m.logits(zg)
		nd := ntDurMax + 1
		l, q := make([]float32, nd), make([]float32, nd)
		for i := 0; i < nd; i++ {
			l[i] = lg[ntDur0+i] / float32(max(S.EventTemp, 1e-4))
		}
		draws.q(q)
		all := make([]bool, nd)
		for i := range all {
			all[i] = true
		}
		g := ntDraw(l, all, q)
		gp := plan(g)
		refDone, refUntil = true, gp.until
		tail := []int32{int32(ntDur0 + g)}
		for i := fiC; i < gp.kept; i++ {
			tail = append(tail, -1)
		}
		rs = append(rs[:e+1], tail...)
		more := streamElems(rs, e+1, len(rs), &fiC, nil)
		var moreT []ntElem
		if useT {
			moreT = streamElems(rs, e+1, len(rs), &fiT, nil)
		}
		for i := 0; i < gp.pause; i++ {
			pauseEl = append(pauseEl, ntElem{id: ntFrameIn, x: m.pause})
		}
		more = append(more, pauseEl...)
		if useT {
			moreT = append(moreT, pauseEl...)
		}
		zc = m.append(brC, more)
		if useV && len(pauseEl) > 0 {
			zv = m.append(brV, pauseEl)
		}
		if useT {
			zt = m.append(brT, moreT)
		}
	}
	res.pauseFrames = len(pauseEl)

	gram := newNtGrammar(pr.nUnits, timed)
	if refDone {
		gram.phase, gram.until = ntPause, refUntil
	}
	sq := float32(math.Sqrt(S.Temp))
	eps, x0, q := make([]float32, X), make([]float32, X), make([]float32, ntNE)
	al := make([]bool, ntNE)
	nfr, step := 0, 0
	for ; step < len(pauseEl); step++ {
		draws.eps(eps)
		draws.q(q)
		res.x = append(res.x, m.pause...)
		res.stream = append(res.stream, -1)
		nfr++
	}
	for ; ; step++ {
		guide()
		if trace != nil {
			trace(step, zg)
		}
		draws.eps(eps)
		for i := range x0 {
			x0[i] = eps[i] * sq
		}
		lg := m.logits(zg)
		if S.EventTemp != 1 {
			t := float32(max(S.EventTemp, 1e-4))
			for i := range lg {
				lg[i] /= t
			}
		}
		c := gram.allowed(nfr, al)
		if c < 0 {
			if S.DurFloor > 0 && gram.phase == ntStress && gram.done == 0 {
				for i := 0; i < S.DurFloor; i++ {
					al[ntDur0+i] = false
				}
			}
			draws.q(q)
			c = ntDraw(lg, al, q)
		}
		if force != nil {
			want := int32(ntEOS)
			if p := len(res.stream); p < len(force.Stream) {
				want = force.Stream[p]
				if want == -1 {
					want = ntFrame
				}
			}
			if int32(c) != want {
				force.Differ++
				c = int(want)
			}
		}
		if c == ntEOS {
			res.eos = true
			break
		}
		alive := true
		var el ntElem
		if c == ntFrame {
			x := m.flow(zg, x0)
			if force != nil {
				force.Own = append(force.Own, x...)
				if len(force.X) >= (nfr+1)*X {
					x = force.X[nfr*X : (nfr+1)*X]
				}
			}
			res.x = append(res.x, x...)
			res.stream = append(res.stream, -1)
			nfr++
			if nfr >= mf {
				alive = false
			}
			el = ntElem{id: ntFrameIn, x: x}
		} else {
			res.stream = append(res.stream, int32(c))
			gram.advance(c, nfr)
			el = ntElem{id: int32(m.HP.Ev0 + c)}
		}
		if len(res.stream) > 4*mf {
			alive = false
		}
		if !alive {
			break
		}
		els := []ntElem{el}
		eos := false
		for (useV || useT) && len(els) < 2 {
			nx := gram.allowed(nfr, al)
			if nx < 0 {
				break
			}
			step++
			draws.eps(eps)
			if nx == ntEOS {
				eos = true
				break
			}
			res.stream = append(res.stream, int32(nx))
			gram.advance(nx, nfr)
			if len(res.stream) > 4*mf {
				alive = false
				break
			}
			els = append(els, ntElem{id: int32(m.HP.Ev0 + nx)})
		}
		if eos {
			res.eos = true
			break
		}
		if !alive {
			break
		}
		zc = m.append(brC, els)
		if useV {
			zv = m.append(brV, els)
		}
		if useT {
			zt = m.append(brT, els)
		}
	}
	res.frames = nfr
	res.units, res.violations = ntParseStream(res.stream)
	if len(res.units) != pr.nUnits {
		res.violations = append(res.violations, "unit count")
	}
	return res, nil
}

// ntPauseFrame is the runtime's stand-in for a pause frame (pause_stand_in):
// with it the frames of the pause before the first word are not generated.
var ntPauseFrame = [96]float32{
	0.6112762, 0.24949366, 0.1665063, 0.4025403, 0.5646205, -0.4149166, 0.10755532, -0.038453653,
	0.3853294, 0.1757354, -0.550444, 0.10692329, 0.10014097, -0.23271012, 0.26907453, 0.61406296,
	-0.047926623, 0.5332284, -1.126599, -0.2731144, 0.3273891, 0.3373711, -0.9643106, 0.1506864,
	-0.35352263, -0.20590968, 0.1990969, -0.52834076, -0.06728998, -0.39207283, 0.41507992, 0.03517689,
	0.04766832, 0.43705487, 0.25113392, -0.8302005, 0.20948689, -0.48914346, -0.18777925, 1.1601789,
	-0.03142424, -0.18367578, 0.29389355, 0.030138498, -0.1018864, 0.31021658, -0.19949816, -0.11135071,
	0.49549243, -0.27706102, -0.16384463, 0.38984975, -0.22244768, -0.5266474, 0.11486789, -0.15722695,
	-0.39986977, -0.36638632, -0.52667964, -0.26790655, 0.19017392, 0.4445065, -0.11385598, 0.12889928,
	-0.27398425, 0.35831022, -0.3820128, -0.547522, -1.0243864, 0.65310645, 0.12512888, 0.74695355,
	-0.06483613, 0.02257923, 0.020700276, -0.6066596, -0.25877777, -0.30546424, 0.29634687, -0.0680371,
	0.17914379, -0.10488617, 0.29672763, -0.3475399, 0.18124537, 0.005471935, -0.41592774, 0.028068697,
	0.11583642, 0.38030186, 0.21914835, -0.11258179, -0.015433341, -0.40923777, 0.5304573, 0.0395652,
}
