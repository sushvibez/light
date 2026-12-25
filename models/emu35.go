package models

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Emu3.5 (BAAI/Emu3.5-Image, BAAI/Emu3.5): one Qwen3-style decoder (64
// layers, width 5120, GQA 64 / 8, q / k norms) over text and image tokens.
// The vocabulary is Qwen's 151643 byte-level BPE ranks, then <|endoftext|>,
// <|im_start|>, <|im_end|>, <|extra_0|> ... <|extra_204|>, the image
// markers and the 131072 codes of the vision tokenizer
// (<|visual token 000000|> ...). An image is
//
//	<|image start|> h * w <|image token|> w codes <|extra_200|> ... w codes <|image end|>
//
// h and w in tokens as decimal digits (16 pixels each), <|extra_200|>
// ending every row but the last.
const (
	Emu35EOL = 151846 // <|extra_200|>
	Emu35BOS = 151849 // <|extra_203|>
	Emu35EOS = 151850 // <|extra_204|>
	Emu35IMG = 151851 // <|image token|>
	Emu35BOI = 151852 // <|image start|>
	Emu35EOI = 151853 // <|image end|>
	Emu35BOV = 151854 // the first code

	emu35Star  = 9  // '*' in the BPE ranks
	emu35Digit = 15 // '0'; '1' ... '9' follow
)

// Emu35Specials maps the tokenizer's special tokens (all but the codes) to
// their ids (tokenization_emu3.py: SPECIAL_START_ID 151643).
func Emu35Specials() map[string]int32 {
	m := map[string]int32{"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645,
		"<|image token|>": Emu35IMG, "<|image start|>": Emu35BOI, "<|image end|>": Emu35EOI}
	for i := range 205 {
		m["<|extra_"+strconv.Itoa(i)+"|>"] = int32(151646 + i)
	}
	return m
}

// Emu35SizeTokens is the tokenization of "h*w": one token per digit.
func Emu35SizeTokens(h, w int) []int64 {
	var out []int64
	for i, n := range []int{h, w} {
		if i == 1 {
			out = append(out, emu35Star)
		}
		for _, c := range strconv.Itoa(n) {
			out = append(out, int64(emu35Digit+int(c-'0')))
		}
	}
	return out
}

// Emu35ImageTokens is an image's token string (format_image_string): codes
// row-major (h·w, 0-based), rows ended by <|extra_200|> but the last.
func Emu35ImageTokens(codes []int64, h, w int) []int64 {
	out := []int64{Emu35BOI}
	out = append(out, Emu35SizeTokens(h, w)...)
	out = append(out, Emu35IMG)
	for r := range h {
		for c := range w {
			out = append(out, Emu35BOV+codes[r*w+c])
		}
		if r < h-1 {
			out = append(out, Emu35EOL)
		}
	}
	return append(out, Emu35EOI)
}

// emu35ParseSize reads "h*w" from the tokens between an image's start and
// its <|image token|> (parse_hw).
func emu35ParseSize(toks []int64) (h, w int, err error) {
	s := make([]byte, 0, len(toks))
	for _, t := range toks {
		switch {
		case t == emu35Star:
			s = append(s, '*')
		case t >= emu35Digit && t < emu35Digit+10:
			s = append(s, byte('0'+t-emu35Digit))
		default:
			return 0, 0, fmt.Errorf("emu3.5: token %d in an image size", t)
		}
	}
	i := slices.Index(s, '*')
	if i < 0 {
		return 0, 0, fmt.Errorf("emu3.5: image size %q has no '*'", s)
	}
	if h, err = strconv.Atoi(string(s[:i])); err != nil {
		return 0, 0, fmt.Errorf("emu3.5: image size %q", s)
	}
	if w, err = strconv.Atoi(string(s[i+1:])); err != nil {
		return 0, 0, fmt.Errorf("emu3.5: image size %q", s)
	}
	return h, w, nil
}

// Emu35AR is the decoder with its LM head.
type Emu35AR struct{ LM *Llama }

// LoadEmu35AR loads repo's decoder (config.json model_type "Emu3").
func LoadEmu35AR(repo string, dev device.Device, wdt dtype.DType) (*Emu35AR, error) {
	lm, err := LoadCausalLMFromHF(repo, dev, wdt)
	if err != nil {
		return nil, fmt.Errorf("emu3.5: %w", err)
	}
	if !lm.Cfg.QKNorm || lm.Cfg.VocabSize <= Emu35BOV {
		return nil, fmt.Errorf("emu3.5: %s is not an Emu3.5 decoder", repo)
	}
	return &Emu35AR{LM: lm}, nil
}

// emu35Stream is one sequence on the decoder: its cache and the tokens
// not run yet.
type emu35Stream struct {
	m       *Llama
	cache   *KVCache
	pending []int64
}

func (m *Emu35AR) stream(ids []int64, capacity int) *emu35Stream {
	c := NewKVCache(m.LM.Cfg.NumLayers)
	c.MinCapacity = capacity
	return &emu35Stream{m: m.LM, cache: c, pending: slices.Clone(ids)}
}

// logits runs the pending tokens and returns the logits after the last
// (F32, host).
func (s *emu35Stream) logits() ([]float32, error) {
	if len(s.pending) == 0 {
		return nil, fmt.Errorf("emu3.5: no token to run")
	}
	x, err := tensor.New(s.pending, []int{1, len(s.pending)}, s.m.TokenEmb.Weight.Device())
	if err != nil {
		return nil, err
	}
	s.m.setLastOnly(true)
	defer s.m.setLastOnly(false)
	lg, err := s.m.ForwardWithCache(x, s.cache)
	if err != nil {
		return nil, err
	}
	s.pending = s.pending[:0]
	if lg.DType() != dtype.F32 {
		if lg, err = ops.Cast(lg, dtype.F32); err != nil {
			return nil, err
		}
	}
	if lg, err = lg.To(device.CPU()); err != nil {
		return nil, err
	}
	if lg, err = lg.Contiguous(); err != nil {
		return nil, err
	}
	row := tensor.MustSlice[float32](lg)
	V := s.m.Cfg.VocabSize
	return slices.Clone(row[len(row)-V:]), nil
}

func (s *emu35Stream) reset() { s.cache.Reset() }

// Emu35Sampling is the release's sampling_params with use_differential_sampling:
// text tokens and image tokens each get their temperature, top-k and top-p.
type Emu35Sampling struct {
	TextTopK                    int
	TextTopP, TextTemperature   float64
	ImageTopK                   int
	ImageTopP, ImageTemperature float64
}

// Emu35DefaultSampling is the release's configs (example_config_t2i / x2i).
var Emu35DefaultSampling = Emu35Sampling{TextTopK: 1024, TextTopP: 0.9, TextTemperature: 1,
	ImageTopK: 5120, ImageTopP: 1, ImageTemperature: 1}

// Emu35Options drives Emu35AR.Generate.
type Emu35Options struct {
	Guidance float64 // classifier_free_guidance ("no_text": the unconditional prompt drops the text)
	Sampling Emu35Sampling
	// Height and Width are the image's size in tokens; 0 lets the model
	// write it (two digits each). A reference image in the unconditional
	// prompt sets them to its own size, as the release does.
	Height, Width int
	MaxNewTokens  int  // the release's 5120 when 0
	StopAtImage   bool // stop after the first <|image end|> (the release runs on to <|extra_204|>)
	Seed          uint64
	// Force (tests) takes these tokens instead of drawing; OnScores sees
	// each step's processed scores (−Inf where masked).
	Force    []int64
	OnScores func(step int, scores []float32)
	OnToken  func(done int, tok int64) error
}

// emu35Proc is UnbatchedClassifierFreeGuidanceLogitsForVisualTokenWithDifferentialTopKProcessor
// with unconditional_type "no_text" and force_same_image_size true.
type emu35Proc struct {
	o                               Emu35Options
	unc                             *emu35Stream
	h, w                            int
	hw                              []int64
	inImage, inVisual, firstInImage bool
}

func newEmu35Proc(o Emu35Options, uids []int64, unc *emu35Stream) (*emu35Proc, error) {
	p := &emu35Proc{o: o, unc: unc, h: o.Height, w: o.Width, firstInImage: true}
	if slices.Contains(uids, Emu35IMG) { // a reference image: its size is the output's
		if err := p.parseSize(uids); err != nil {
			return nil, err
		}
		p.firstInImage = false
	}
	return p, nil
}

func lastIndex(s []int64, v int64) int {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i] == v {
			return i
		}
	}
	return -1
}

func (p *emu35Proc) parseSize(seq []int64) error {
	if p.h > 0 && p.w > 0 {
		return nil
	}
	b, i := lastIndex(seq, Emu35BOI), lastIndex(seq, Emu35IMG)
	if b < 0 || i < b {
		return fmt.Errorf("emu3.5: no image size before <|image token|>")
	}
	p.hw = slices.Clone(seq[b+1 : i])
	var err error
	p.h, p.w, err = emu35ParseSize(p.hw)
	return err
}

// only leaves id alone (scores + a −Inf mask elsewhere).
func emu35Only(scores []float32, keep func(i int) bool) {
	for i := range scores {
		if !keep(i) {
			scores[i] = float32(math.Inf(-1))
		}
	}
}

// process is __call__: seq is the prompt and the tokens so far, scores the
// conditional logits after it (changed in place and returned).
func (p *emu35Proc) process(seq []int64, scores []float32) ([]float32, error) {
	last := seq[len(seq)-1]
	if last == Emu35BOI {
		p.inImage = true
	}
	if last == Emu35EOI { // exit_image: <|image end|> goes into the unconditional cache
		p.inImage, p.inVisual = false, false
		p.unc.pending = append(p.unc.pending, Emu35EOI)
	}
	if !p.inImage {
		emu35Only(scores, func(i int) bool { return i < Emu35BOV })
		return emu35Filter(scores, p.o.Sampling.TextTemperature, p.o.Sampling.TextTopK, p.o.Sampling.TextTopP), nil
	}
	// every image step feeds the last token to the unconditional sequence;
	// it runs when its logits are needed
	p.unc.pending = append(p.unc.pending, last)
	var err error
	if p.inVisual {
		k := len(seq) - lastIndex(seq, Emu35IMG)
		switch {
		case k == p.h*(p.w+1):
			emu35Only(scores, func(i int) bool { return i == Emu35EOI })
		case k%(p.w+1) == 0:
			emu35Only(scores, func(i int) bool { return i == Emu35EOL })
		default:
			if scores, err = p.guide(scores); err != nil {
				return nil, err
			}
		}
	} else if last == Emu35IMG {
		p.inVisual = true
		if p.firstInImage {
			if p.h <= 0 || p.w <= 0 {
				if err := p.parseSize(seq); err != nil {
					return nil, err
				}
			}
			p.firstInImage = false
		}
		if scores, err = p.guide(scores); err != nil {
			return nil, err
		}
	} else {
		k := len(seq) - lastIndex(seq, Emu35BOI)
		var allow func(i int) bool
		switch {
		case p.h > 0 && p.w > 0:
			hw := Emu35SizeTokens(p.h, p.w)
			want := int64(Emu35IMG)
			if k <= len(hw) {
				want = hw[k-1]
			}
			allow = func(i int) bool { return int64(i) == want }
		case p.firstInImage: // the model writes two digits, '*', two digits
			switch k {
			case 1, 4:
				allow = func(i int) bool { return i >= emu35Digit+1 && i < emu35Digit+10 }
			case 2, 5:
				allow = func(i int) bool { return i >= emu35Digit && i < emu35Digit+10 }
			case 3:
				allow = func(i int) bool { return i == emu35Star }
			default:
				allow = func(i int) bool { return i == Emu35IMG }
			}
		default: // a later image repeats the first one's size
			want := int64(Emu35IMG)
			if k <= len(p.hw) {
				want = p.hw[k-1]
			}
			allow = func(i int) bool { return int64(i) == want }
		}
		emu35Only(scores, allow)
	}
	s := p.o.Sampling
	return emu35Filter(scores, s.ImageTemperature, s.ImageTopK, s.ImageTopP), nil
}

// guide is apply_cfg "no_text" on the full vocabulary (log-softmax of both,
// unc + g·(cond − unc)), then everything but the codes masked.
func (p *emu35Proc) guide(scores []float32) ([]float32, error) {
	unc, err := p.unc.logits()
	if err != nil {
		return nil, err
	}
	c, u := logSoftmax64(scores), logSoftmax64(unc)
	g := float32(p.o.Guidance)
	for i := range scores {
		if i < Emu35BOV {
			scores[i] = float32(math.Inf(-1))
			continue
		}
		scores[i] = g*(c[i]-u[i]) + u[i]
	}
	return scores, nil
}

// logSoftmax64 is F.log_softmax in F32: x − max − log Σ exp(x − max).
func logSoftmax64(x []float32) []float32 {
	m := float32(math.Inf(-1))
	for _, v := range x {
		m = max(m, v)
	}
	var s float64
	for _, v := range x {
		s += math.Exp(float64(v - m))
	}
	ls := float32(math.Log(s))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v - m - ls
	}
	return out
}

// emu35Filter is apply_differential_topk: temperature, then top-k (scores
// below the k-th largest dropped, ties kept), then top-p over the sorted
// probabilities (the token crossing p kept).
func emu35Filter(scores []float32, temp float64, topK int, topP float64) []float32 {
	inf := float32(math.Inf(-1))
	if temp != 1 {
		for i := range scores {
			scores[i] = float32(float64(scores[i]) / temp)
		}
	}
	if topK > 0 && topK < len(scores) {
		finite := make([]float32, 0, len(scores))
		for _, v := range scores {
			if v > inf {
				finite = append(finite, v)
			}
		}
		if len(finite) > topK { // else the k-th largest is −Inf: nothing goes
			kth := kthLargest(finite, topK)
			for i, v := range scores {
				if v < kth {
					scores[i] = inf
				}
			}
		}
	}
	if topP < 1 {
		idx := make([]int, 0, len(scores))
		for i, v := range scores {
			if v > inf {
				idx = append(idx, i)
			}
		}
		sort.SliceStable(idx, func(a, b int) bool { return scores[idx[a]] > scores[idx[b]] })
		if len(idx) > 0 {
			m := float64(scores[idx[0]])
			var z float64
			for _, i := range idx {
				z += math.Exp(float64(scores[i]) - m)
			}
			var cum float64
			drop := false
			for _, i := range idx {
				if drop {
					scores[i] = inf
					continue
				}
				cum += math.Exp(float64(scores[i])-m) / z
				drop = cum > topP // the next token on goes
			}
		}
	}
	return scores
}

// kthLargest returns the k-th largest of x (1-based), reordering x
// (quickselect).
func kthLargest(x []float32, k int) float32 {
	lo, hi, want := 0, len(x)-1, k-1
	for lo < hi {
		pivot := x[(lo+hi)/2]
		i, j := lo, hi
		for i <= j {
			for x[i] > pivot {
				i++
			}
			for x[j] < pivot {
				j--
			}
			if i <= j {
				x[i], x[j] = x[j], x[i]
				i++
				j--
			}
		}
		switch {
		case want <= j:
			hi = j
		case want >= i:
			lo = i
		default:
			return x[want]
		}
	}
	return x[want]
}

// emu35Draw samples from softmax(scores) (torch.multinomial's draw, not
// its random stream).
func emu35Draw(scores []float32, rng *rand.Rand) int64 {
	m := float32(math.Inf(-1))
	for _, v := range scores {
		m = max(m, v)
	}
	var z float64
	for _, v := range scores {
		z += math.Exp(float64(v - m))
	}
	u := rng.Float64() * z
	last := 0
	for i, v := range scores {
		if v == float32(math.Inf(-1)) {
			continue
		}
		last = i
		u -= math.Exp(float64(v - m))
		if u < 0 {
			return int64(i)
		}
	}
	return int64(last)
}

// Generate continues ids (the prompt) with uids the unconditional prompt and
// returns the new tokens: the release's generate() (HF sampling with its
// logits processor; no other warper changes the scores).
func (m *Emu35AR) Generate(ids, uids []int64, o Emu35Options) ([]int64, error) {
	if len(ids) == 0 || len(uids) == 0 {
		return nil, fmt.Errorf("emu3.5: empty prompt")
	}
	if o.MaxNewTokens <= 0 {
		o.MaxNewTokens = 5120
	}
	if o.Sampling == (Emu35Sampling{}) {
		o.Sampling = Emu35DefaultSampling
	}
	cond := m.stream(ids, len(ids)+o.MaxNewTokens)
	unc := m.stream(uids, len(uids)+o.MaxNewTokens)
	defer cond.reset()
	defer unc.reset()
	p, err := newEmu35Proc(o, uids, unc)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(o.Seed, 0x656d75332e35))
	seq := slices.Clone(ids)
	var out []int64
	for step := range o.MaxNewTokens {
		lg, err := cond.logits()
		if err != nil {
			return nil, fmt.Errorf("emu3.5 token %d: %w", step, err)
		}
		if lg, err = p.process(seq, lg); err != nil {
			return nil, err
		}
		if o.OnScores != nil {
			o.OnScores(step, lg)
		}
		var t int64
		if step < len(o.Force) {
			t = o.Force[step]
		} else {
			t = emu35Draw(lg, rng)
		}
		out = append(out, t)
		seq = append(seq, t)
		cond.pending = append(cond.pending, t)
		if o.OnToken != nil {
			if err := o.OnToken(len(out), t); err != nil {
				return nil, err
			}
		}
		if t == Emu35EOS || (o.StopAtImage && t == Emu35EOI) {
			break
		}
		if o.Force != nil && len(out) == len(o.Force) {
			break
		}
	}
	return out, nil
}

// Emu35Grid reads the first complete image of toks (Generate's output, the
// image start possibly in the prompt): the codes row-major and the grid.
func Emu35Grid(toks []int64) (codes []int64, h, w int, err error) {
	i := slices.Index(toks, Emu35IMG)
	j := slices.Index(toks, Emu35EOI)
	if i < 0 || j < i {
		return nil, 0, 0, fmt.Errorf("emu3.5: no complete image in the output")
	}
	var rows [][]int64
	row := []int64{}
	for _, t := range toks[i+1 : j] {
		switch {
		case t == Emu35EOL:
			rows = append(rows, row)
			row = []int64{}
		case t >= Emu35BOV:
			row = append(row, t-Emu35BOV)
		}
	}
	rows = append(rows, row)
	h, w = len(rows), len(rows[0])
	for _, r := range rows {
		if len(r) != w {
			return nil, 0, 0, fmt.Errorf("emu3.5: ragged image rows (%d and %d codes)", w, len(r))
		}
		codes = append(codes, r...)
	}
	return codes, h, w, nil
}
