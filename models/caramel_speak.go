package models

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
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
}

// Speak generates the utterance's raw 48 kHz samples (before mastering).
// The flow noise comes from Light's own generator, so a seed does not give
// the release's audio.
func (c *CaramelTTS) Speak(r CaramelRequest) ([]float32, error) {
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
	P, F := m.Cfg.PatchSize, m.Cfg.FeatDim
	rng := rand.New(rand.NewPCG(r.Seed, 0x6361726d656c))
	var latent []float32
	for i := range m.MaxPatches(len(ids), v.Len) {
		nz := make([]float32, P*F)
		for j := range nz {
			nz[j] = float32(rng.NormFloat64())
		}
		x, err := tensor.New(nz, []int{1, P, F}, m.dev)
		if err != nil {
			return nil, err
		}
		p, err := m.Patch(st, s, x, nil)
		if err != nil {
			return nil, err
		}
		pc, err := p.To(device.CPU())
		if err != nil {
			return nil, err
		}
		latent = append(latent, tensor.MustSlice[float32](pc)...)
		stop, err := m.Step(st, p)
		if err != nil {
			return nil, err
		}
		if i > 2 && stop {
			break
		}
	}
	return c.Vocoder.Decode(latent, len(latent)/F)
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
