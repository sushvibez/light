package models

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
)

// NeuTTSMiniTTS is the backbone and the decoder together: the release's
// engine (runtime/src/engine/neutts_mini.cpp) without its streaming and
// Core ML paths.
type NeuTTSMiniTTS struct {
	Model *NeuTTSMini
	Dec   *NeuTTSMiniDecoder
}

// LoadNeuTTSMiniTTS opens the backbone and decoder GGUFs.
func LoadNeuTTSMiniTTS(backbone, decoder string) (*NeuTTSMiniTTS, error) {
	m, err := LoadNeuTTSMini(backbone)
	if err != nil {
		return nil, err
	}
	d, err := LoadNeuTTSMiniDecoder(decoder)
	if err != nil {
		return nil, err
	}
	return &NeuTTSMiniTTS{m, d}, nil
}

// ReadNeuTTSMiniVoice reads an MTV1 voice file: latents and the timed
// stream.
func ReadNeuTTSMiniVoice(path string) (*NeuTTSMiniVoice, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return ParseNeuTTSMiniVoice(b, path)
}

// ParseNeuTTSMiniVoice parses MTV1 bytes.
func ParseNeuTTSMiniVoice(b []byte, name string) (*NeuTTSMiniVoice, error) {
	if len(b) < 16 || string(b[:4]) != "MTV1" || binary.LittleEndian.Uint32(b[8:]) != 512 {
		return nil, fmt.Errorf("%s: not an MTV1 voice file", name)
	}
	P, S := int(binary.LittleEndian.Uint32(b[4:])), int(binary.LittleEndian.Uint32(b[12:]))
	if uint64(len(b)) < 16+(uint64(P)*512+uint64(S))*4 {
		return nil, fmt.Errorf("%s: damaged voice file (shorter than its header says)", name)
	}
	v := &NeuTTSMiniVoice{Frames: P, Y: make([]float32, P*512), Stream: make([]int32, S)}
	off := 16
	for i := range v.Y {
		v.Y[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[off:]))
		if f := float64(v.Y[i]); math.IsNaN(f) || math.IsInf(f, 0) || math.Abs(f) > 10000 {
			return nil, fmt.Errorf("%s: damaged voice file (bad values)", name)
		}
		off += 4
	}
	nf := 0
	for i := range v.Stream {
		c := int32(binary.LittleEndian.Uint32(b[off:]))
		off += 4
		if c == -1 {
			nf++
		} else if c < ntStart0 || c >= ntNE {
			return nil, fmt.Errorf("%s: bad event in the voice's stream", name)
		}
		v.Stream[i] = c
	}
	if nf != P {
		return nil, fmt.Errorf("%s: the voice's stream doesn't have one -1 per frame", name)
	}
	return v, nil
}

// Bytes is the voice as an MTV1 file.
func (v *NeuTTSMiniVoice) Bytes() []byte {
	var buf bytes.Buffer
	buf.WriteString("MTV1")
	binary.Write(&buf, binary.LittleEndian, [3]uint32{uint32(v.Frames), 512, uint32(len(v.Stream))})
	binary.Write(&buf, binary.LittleEndian, v.Y)
	binary.Write(&buf, binary.LittleEndian, v.Stream)
	return buf.Bytes()
}

// NeuTTSMiniOpenVoice is an opened voice: its frames, transcript units and
// the decoder state it leaves.
type NeuTTSMiniOpenVoice struct {
	*NeuTTSMiniVoice
	warm *ntDecState
	// TranscriptMismatch: the transcript's word count differs from the
	// voice's timed words (the release's TRANSCRIPT warning).
	TranscriptMismatch bool
}

// OpenVoice prepares a voice for synthesis. transcript is what the
// recording says, normalised (see NeuTTSMiniNormalise).
func (e *NeuTTSMiniTTS) OpenVoice(v *NeuTTSMiniVoice, transcript string) (*NeuTTSMiniOpenVoice, error) {
	if v.Frames <= 0 {
		return nil, fmt.Errorf("neutts: the voice has no frames")
	}
	v.X = e.Model.XOfY(v.Y, v.Frames)
	v.Units = ntWhitespaceUnits(ntQuoteMap(transcript))
	ov := &NeuTTSMiniOpenVoice{NeuTTSMiniVoice: v, warm: e.Dec.warm(v.Y, v.Frames)}
	timed, words := 0, 0
	for _, c := range v.Stream {
		if c >= ntStart0 && c < ntEnd0 {
			timed++
		}
	}
	for _, u := range v.Units {
		if !ntIsNonspeech(u) {
			words++
		}
	}
	ov.TranscriptMismatch = timed != words
	return ov, nil
}

// NeuTTSMiniWord is a word and where it is in the audio.
type NeuTTSMiniWord struct {
	Text       string
	Start, End float64
}

// NeuTTSMiniAudio is a synthesis result.
type NeuTTSMiniAudio struct {
	Samples    []float32
	SampleRate int
	Words      []NeuTTSMiniWord
	CutShort   bool // the frame budget ran out before the end
	Frames     int
	Stream     []int32
	Violations []string
}

// Synthesize speaks norm (normalised text, see NeuTTSMiniNormalise) in
// voice v. iso is a language code of the model's list. The same seed gives
// the release's audio.
func (e *NeuTTSMiniTTS) Synthesize(v *NeuTTSMiniOpenVoice, norm, iso string, seed uint64) (*NeuTTSMiniAudio, error) {
	return e.synthesize(v, norm, iso, seed, nil)
}

// synthesize is Synthesize, teacher-forced when force is set.
func (e *NeuTTSMiniTTS) synthesize(v *NeuTTSMiniOpenVoice, norm, iso string, seed uint64, force *ntForce) (*NeuTTSMiniAudio, error) {
	m := e.Model
	if m.LangIndex(iso) < 0 {
		return nil, fmt.Errorf("neutts: language %q isn't one of the model's (%s)", iso, strings.Join(m.HP.Languages, ", "))
	}
	norm = ntQuoteMap(norm)
	units := ntWhitespaceUnits(norm)
	pr, err := m.prompt(iso, v.Units, norm, units)
	if err != nil {
		return nil, err
	}
	if pr.nUnits <= 0 {
		return nil, fmt.Errorf("neutts: the text has no word to speak")
	}
	if capf := float64(m.Set.MaxFramesCap); pr.typicalFrames > 1.5*capf {
		spf, sr := float64(e.Dec.SPF), float64(e.Dec.SR)
		return nil, fmt.Errorf("neutts: the text is too long: about %.0f s of speech, and one request speaks at most %.0f s: split it",
			pr.typicalFrames*spf/sr, capf*spf/sr)
	}
	r, err := m.generateForced(pr, v.NeuTTSMiniVoice, newNtDraws(seed), nil, force)
	if err != nil {
		return nil, err
	}
	sr := e.Dec.SR
	audio := make([]float32, 0)
	if r.frames > 0 {
		y := m.OutputY(r.x, r.frames)
		in := e.Dec.latentIn(y, r.frames)
		audio = e.Dec.decode(v.warm.clone(), in, r.frames)
	}
	cut := 0
	if len(r.units) > 0 && r.units[0][0] > 0 {
		s := math.RoundToEven(r.units[0][0]*1e4) / 1e4
		cut = min(len(audio), int(math.RoundToEven(s*float64(sr))))
	}
	out := &NeuTTSMiniAudio{Samples: audio[cut:], SampleRate: sr, CutShort: !r.eos, Frames: r.frames, Stream: r.stream, Violations: r.violations}
	cutS := float64(cut) / float64(sr)
	texts := ntWordTexts(units)
	for w := 0; w < len(texts) && w < len(r.units); w++ {
		out.Words = append(out.Words, NeuTTSMiniWord{texts[w], r.units[w][0] - cutS, r.units[w][1] - cutS})
	}
	return out, nil
}
