package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// CaramelRepo is Caramel-2's Hub repo.
const CaramelRepo = "naklecha/caramel-2"

// CaramelSampleRate is the vocoder's output rate.
const CaramelSampleRate = 48000

// CaramelVoices are the release's voices; CaramelTones its delivery tones
// (the text written before the prompt in parentheses).
var (
	CaramelVoices = []string{"caramel-2-female", "caramel-2-male"}
	CaramelTones  = map[string]string{
		"normal":   "",
		"thinking": "thoughtful and warm, speaking clearly with little pauses",
		"happy":    "warm, smiling, cheerful tone",
		"excited":  "joyful, warm and animated, speaking clearly at an easy pace",
		"serious":  "serious, lower pitched, slow and restrained",
		"shout":    "shouting loudly, projecting the voice over a long distance",
	}
)

// CaramelToneNames lists the tones in a fixed order.
func CaramelToneNames() []string {
	names := make([]string, 0, len(CaramelTones))
	for n := range CaramelTones {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// IsCaramelRepo reports a Caramel-2 checkpoint: its config.json has the
// vocoder rates and the FSQ size.
func IsCaramelRepo(repo string) bool {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return false
	}
	var c struct {
		Rates []int `json:"vocoder_rates"`
		FSQ   int   `json:"fsq_dim"`
	}
	return json.Unmarshal(raw, &c) == nil && len(c.Rates) > 0 && c.FSQ > 0
}

// CaramelTTS is Caramel-2 ready to speak: the acoustic model, the vocoder
// and the tokenizer.
type CaramelTTS struct {
	Model   *Caramel
	Vocoder *CaramelVocoder
	Tok     tokenizer.Tokenizer
}

// LoadCaramelTTS fetches (Hub repo) or reads (folder) Caramel-2's five files.
func LoadCaramelTTS(repo string, dev device.Device) (*CaramelTTS, error) {
	var dir string
	for _, f := range []string{"config.json", "tokenizer.json", "voices.safetensors", "vocoder.safetensors", "model.safetensors"} {
		p, err := repoFile(repo, f)
		if err != nil {
			return nil, fmt.Errorf("caramel: %s: %w", f, err)
		}
		dir = filepath.Dir(p)
	}
	m, err := LoadCaramel(dir, dev)
	if err != nil {
		return nil, err
	}
	voc, err := LoadCaramelVocoder(dir, m.Cfg.VocoderRates, dev)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	return &CaramelTTS{Model: m, Vocoder: voc, Tok: tok}, nil
}

// CaramelRequest is one utterance.
type CaramelRequest struct {
	Text, Voice, Tone string
	Seed              uint64
	Steps             int    // flow steps (default 16)
	Schedule          string // guidance schedule (default cosine125_180)
	// BestOf is the release's best-of-N (1 to 4; 0 is 1): N draws with
	// seeds Seed, Seed+1, ... in lockstep, the one _score_candidates
	// rates highest kept. The release's command line uses 4.
	BestOf int
	// Noise, when set, gives candidate k's flow noise for patch i (P·F
	// values) in place of Light's generator (checks feed the release's).
	Noise func(k, i int) []float32
}

// CaramelResult is a spoken utterance: the chosen candidate's raw samples
// (before mastering) and every candidate.
type CaramelResult struct {
	Samples    []float32
	Best       int
	Candidates []CaramelCandidate
}

// Speak generates the utterance's raw 48 kHz samples (before mastering).
// The flow noise comes from Light's own generator, so a seed does not give
// the release's audio.
func (c *CaramelTTS) Speak(r CaramelRequest) ([]float32, error) {
	res, err := c.SpeakBest(r)
	if err != nil {
		return nil, err
	}
	return res.Samples, nil
}

// caramelPrep is an utterance ready to draw: the prefilled state, the
// schedule, the patch cap and the request with its defaults.
type caramelPrep struct {
	r   CaramelRequest
	st  *CaramelState
	s   *CaramelSchedule
	cap int
}

func (c *CaramelTTS) prepare(r CaramelRequest) (*caramelPrep, error) {
	m := c.Model
	if r.Voice == "" {
		r.Voice = CaramelVoices[0]
	}
	if r.Tone == "" {
		r.Tone = "normal"
	}
	if r.Steps == 0 {
		r.Steps = 16
	}
	if r.Schedule == "" {
		r.Schedule = "cosine125_180"
	}
	if r.BestOf == 0 {
		r.BestOf = 1
	}
	if r.BestOf < 1 || r.BestOf > 4 {
		return nil, fmt.Errorf("caramel: best-of %d (1 to 4)", r.BestOf)
	}
	style, ok := CaramelTones[r.Tone]
	if !ok {
		return nil, fmt.Errorf("caramel: unknown tone %q (%s)", r.Tone, strings.Join(CaramelToneNames(), ", "))
	}
	v, ok := m.Voices[r.Voice]
	if !ok {
		return nil, fmt.Errorf("caramel: unknown voice %q", r.Voice)
	}
	text := strings.TrimSpace(r.Text)
	if style != "" {
		text = "(" + style + ")" + text
	}
	ids, err := CaramelEncode(c.Tok, text)
	if err != nil {
		return nil, err
	}
	st, err := m.Prefill(ids, r.Voice)
	if err != nil {
		return nil, err
	}
	s, err := m.Schedule(r.Steps, r.Schedule)
	if err != nil {
		return nil, err
	}
	if r.Noise == nil {
		P, F := m.Cfg.PatchSize, m.Cfg.FeatDim
		rngs := make([]*rand.Rand, r.BestOf)
		for k := range rngs {
			rngs[k] = rand.New(rand.NewPCG(r.Seed+uint64(k), 0x6361726d656c))
		}
		r.Noise = func(k, _ int) []float32 {
			nz := make([]float32, P*F)
			for j := range nz {
				nz[j] = float32(rngs[k].NormFloat64())
			}
			return nz
		}
	}
	return &caramelPrep{r: r, st: st, s: s, cap: m.MaxPatches(len(ids), v.Len)}, nil
}

// patch draws candidate k's patch i from st and steps st past it; it
// returns the patch (1, P, F) on the CPU and the stop decision.
func (c *CaramelTTS) patch(p *caramelPrep, st *CaramelState, k, i int) ([]float32, bool, error) {
	m := c.Model
	x, err := tensor.New(p.r.Noise(k, i), []int{1, m.Cfg.PatchSize, m.Cfg.FeatDim}, m.dev)
	if err != nil {
		return nil, false, err
	}
	pt, err := m.Patch(st, p.s, x, nil)
	if err != nil {
		return nil, false, err
	}
	pc, err := pt.To(device.CPU())
	if err != nil {
		return nil, false, err
	}
	stop, err := m.Step(st, pt)
	if err != nil {
		return nil, false, err
	}
	return tensor.MustSlice[float32](pc), stop, nil
}

// SpeakBest is the release's generate before mastering: BestOf candidates
// drawn from one prefill in lockstep (_patches_batch: each stops at its
// stop head after the fourth patch; once half have stopped the rest get
// 1.35 times their median length plus 4), each decoded, the best by
// _score_candidates kept. One candidate is _patches: it runs to its stop
// or the cap and counts as stopped.
func (c *CaramelTTS) SpeakBest(r CaramelRequest) (*CaramelResult, error) {
	p, err := c.prepare(r)
	if err != nil {
		return nil, err
	}
	b := p.r.BestOf
	states := make([]*CaramelState, b)
	for k := range states {
		s := *p.st
		s.BK, s.BV = slices.Clone(s.BK), slices.Clone(s.BV)
		s.RK, s.RV = slices.Clone(s.RK), slices.Clone(s.RV)
		states[k] = &s
	}
	cands := make([]CaramelCandidate, b)
	done := make([]bool, b)
	var finish []int
	runaway := p.cap
	for i := range p.cap {
		for k := range b {
			if done[k] {
				continue
			}
			pt, stop, err := c.patch(p, states[k], k, i)
			if err != nil {
				return nil, err
			}
			cands[k].Latent = append(cands[k].Latent, pt...)
			if i > 2 && stop {
				done[k] = true
				finish = append(finish, i+1)
			}
		}
		if !slices.Contains(done, false) {
			break
		}
		if b > 1 {
			runaway = caramelRunaway(p.cap, b, finish)
		}
		if i+1 >= runaway {
			break
		}
	}
	F := c.Model.Cfg.FeatDim
	for k := range cands {
		cands[k].Stopped = done[k] || b == 1
		if cands[k].Samples, err = c.Vocoder.Decode(cands[k].Latent, len(cands[k].Latent)/F); err != nil {
			return nil, err
		}
	}
	best := caramelScore(cands, c.Model.Voices[p.r.Voice].Vec, F, CaramelSampleRate)
	return &CaramelResult{Samples: cands[best].Samples, Best: best, Candidates: cands}, nil
}

// SpeakStream is the release's stream: one candidate (BestOf 1), its
// samples handed to emit every two patches (320 ms) as the vocoder's
// causal convolutions allow, before the utterance is finished. The chunks
// joined equal Speak's samples.
func (c *CaramelTTS) SpeakStream(r CaramelRequest, emit func([]float32) error) error {
	if r.BestOf > 1 {
		return fmt.Errorf("caramel: streaming speaks one candidate (best-of 1)")
	}
	p, err := c.prepare(r)
	if err != nil {
		return err
	}
	F := c.Model.Cfg.FeatDim
	voc := c.Vocoder.Stream()
	var pending []float32
	flush := func() error {
		if len(pending) == 0 {
			return nil
		}
		out, err := voc.Decode(pending, len(pending)/F)
		pending = nil
		if err != nil {
			return err
		}
		return emit(out)
	}
	for i := range p.cap {
		pt, stop, err := c.patch(p, p.st, 0, i)
		if err != nil {
			return err
		}
		pending = append(pending, pt...)
		if len(pending) == 2*len(pt) {
			if err := flush(); err != nil {
				return err
			}
		}
		if i > 2 && stop {
			break
		}
	}
	return flush()
}

// CaramelMaster is a light version of the release's mastering: its 72 Hz
// high-pass and +1 dB presence peak at 2.7 kHz, then one gain that brings
// the speech's level to about -16 LUFS (an un-weighted, gated RMS stands in
// for the loudness meter) held under a -1.35 dBFS peak. The release's Opus
// round trip and smooth limiter are left out.
func CaramelMaster(x []float32, rate int) []float32 {
	y := make([]float64, len(x))
	peak := 0.0
	for i, v := range x {
		y[i] = float64(v)
		peak = max(peak, math.Abs(y[i]))
	}
	if peak < 0.001 {
		return x
	}
	// RBJ high-pass with Q = 1/sqrt(2): scipy's second-order Butterworth.
	w := 2 * math.Pi * 72 / float64(rate)
	al := math.Sin(w) / (2 / math.Sqrt2)
	cw := math.Cos(w)
	biquad(y, [3]float64{(1 + cw) / 2, -(1 + cw), (1 + cw) / 2}, [3]float64{1 + al, -2 * cw, 1 - al})
	w = 2 * math.Pi * 2700 / float64(rate)
	a := math.Pow(10, 1.0/40)
	al = math.Sin(w) / 1.6
	mid := -2 * math.Cos(w)
	biquad(y, [3]float64{1 + al*a, mid, 1 - al*a}, [3]float64{1 + al/a, mid, 1 - al/a})
	// Gated RMS over 400 ms blocks: blocks within 20 dB of the loudest.
	blk := rate * 4 / 10
	var levels []float64
	for i := 0; i < len(y); i += blk {
		var s float64
		n := min(blk, len(y)-i)
		for _, v := range y[i : i+n] {
			s += v * v
		}
		levels = append(levels, s/float64(n))
	}
	top := 0.0
	for _, l := range levels {
		top = max(top, l)
	}
	var sum float64
	var cnt int
	for _, l := range levels {
		if l > top/100 {
			sum += l
			cnt++
		}
	}
	gain := 1.0
	if cnt > 0 && sum > 0 {
		rmsDB := 10 * math.Log10(sum/float64(cnt))
		gain = math.Pow(10, min(24, -16-3-rmsDB)/20) // speech RMS sits ~3 dB under its LUFS
	}
	peak = 0
	for _, v := range y {
		peak = max(peak, math.Abs(v*gain))
	}
	if ceiling := math.Pow(10, -1.35/20); peak > ceiling {
		gain *= ceiling / peak
	}
	out := make([]float32, len(y))
	for i, v := range y {
		out[i] = float32(v * gain)
	}
	return out
}

// biquad filters y in place with b / a (a[0] normalises).
func biquad(y []float64, b, a [3]float64) {
	b0, b1, b2 := b[0]/a[0], b[1]/a[0], b[2]/a[0]
	a1, a2 := a[1]/a[0], a[2]/a[0]
	var x1, x2, y1, y2 float64
	for i, x := range y {
		o := b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2
		x2, x1, y2, y1 = x1, x, y1, o
		y[i] = o
	}
}
