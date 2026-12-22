package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestGLM4VoiceTinyMatchesReference runs the three parts of GLM-4-Voice
// with tiny random weights against GLM-4-Voice's own classes
// (scripts/verify/ref_glm4_voice.py, testdata/glm4-voice-tiny/): the
// speech tokenizer (WhisperVQ, shared with Kimi-Audio) from audio to tokens, the chatglm LM on a prompt holding
// those speech tokens (logits and greedy steps), the flow-matching decoder
// (whole sequence, and a second chunk with the first as prompt) and the
// HiFT vocoder. CPU and WebGPU.
func TestGLM4VoiceTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/glm4-voice-tiny/")
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Chunk int `json:"chunk"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	f32 := func(name string) []float32 {
		v := ref[name]
		if v == nil {
			t.Fatalf("ref.safetensors has no %q", name)
		}
		return tensor.MustSlice[float32](v)
	}
	ints := func(name string) []int {
		var out []int
		for _, v := range tensor.MustSlice[int64](ref[name]) {
			out = append(out, int(v))
		}
		return out
	}
	cmp := func(t *testing.T, name string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md := 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > tol || math.IsNaN(md) {
			t.Errorf("%s differs by %.3g (tolerance %.3g)", name, md, tol)
		}
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String()+"/tokenizer", func(t *testing.T) {
			tk, err := LoadGLM4VoiceTokenizer(dir+"tokenizer", dev)
			if err != nil {
				t.Fatal(err)
			}
			audio := f32("tok_audio")
			mel, frames, err := tk.VQMel(audio)
			if err != nil {
				t.Fatal(err)
			}
			if mask := f32("tok_feature_mask"); frames != len(mask) {
				t.Fatalf("features: %d frames, want %d", frames, len(mask))
			}
			cmp(t, "features", mel, f32("tok_features"), 1e-4)
			want := tensor.MustSlice[int64](ref["tok_tokens"])
			ids, err := tk.TokenizeMel(f32("tok_features"), frames, len(audio))
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(ids, want) {
				t.Errorf("tokens %v, want %v", ids, want)
			}
			all, err := tk.Tokenize(audio)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(all, want) {
				t.Errorf("Tokenize %v, want %v", all, want)
			}
		})
		t.Run(dev.String()+"/lm", func(t *testing.T) {
			m, err := LoadGLM4VoiceLM(dir+"lm", dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			if c := m.Cfg; c.NumKVHeads != 2 || c.HeadDim != 16 || m.rotaryDim() != 8 || !c.QKVBias {
				t.Fatalf("config %+v", c)
			}
			ids := tensor.MustSlice[int64](ref["lm_ids"])
			x, err := tensor.New(ids, []int{1, len(ids)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			cache := NewKVCache(m.NumLayers())
			logits, err := m.ForwardWithCache(x, cache)
			if err != nil {
				t.Fatal(err)
			}
			lv, err := kHost(logits)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "logits", lv, f32("lm_logits"), 1e-4)
			steps := f32("lm_steps")
			greedy := tensor.MustSlice[int64](ref["lm_greedy"])
			V := m.VocabSize()
			row := lv[(len(ids)-1)*V:]
			rep, err := GenerateGLM4Voice(m, ids, GLM4VoiceGenOpts{MaxTokens: len(greedy), Audio0: 200})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(rep.Tokens, greedy) || len(rep.Text)+len(rep.Speech) != len(greedy) {
				t.Errorf("GenerateGLM4Voice %v (text %v, speech %v), want %v", rep.Tokens, rep.Text, rep.Speech, greedy)
			}
			for i, g := range greedy {
				cmp(t, "step", row, steps[i*V:(i+1)*V], 1e-4)
				next := int64(argmax(row))
				if next != g {
					t.Fatalf("greedy step %d: %d, want %d", i, next, g)
				}
				x, err := tensor.New([]int64{next}, []int{1, 1}, dev)
				if err != nil {
					t.Fatal(err)
				}
				out, err := m.ForwardWithCache(x, cache)
				if err != nil {
					t.Fatal(err)
				}
				if row, err = kHost(out); err != nil {
					t.Fatal(err)
				}
			}
		})
		t.Run(dev.String()+"/decoder", func(t *testing.T) {
			d, err := LoadGLM4VoiceDecoder(dir+"decoder", dev)
			if err != nil {
				t.Fatal(err)
			}
			tokens := ints("dec_tokens")
			mel, frames, err := d.Flow.Mel(GLM4VoiceFlowInput{Tokens: tokens, Noise: f32("dec_noise")})
			if err != nil {
				t.Fatal(err)
			}
			if want := ref["dec_mel"].Dim(1); frames != want {
				t.Fatalf("%d mel frames, want %d", frames, want)
			}
			cmp(t, "mel", mel, f32("dec_mel"), 2e-4)
			k := meta.Chunk
			mel2, _, err := d.Flow.Mel(GLM4VoiceFlowInput{Tokens: tokens[k:], PromptTokens: tokens[:k],
				PromptMel: f32("dec2_prompt_mel"), Noise: f32("dec2_noise")})
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "mel chunk 2", mel2, f32("dec2_mel"), 2e-4)

			refMel := f32("dec_mel")
			x, err := tensor.New(refMel, []int{1, len(refMel) / frames, frames}, dev)
			if err != nil {
				t.Fatal(err)
			}
			f0, err := d.HiFT.F0(x)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "f0", f0, f32("dec_f0"), 2e-3) // Hz, around 200
			rnd := GLM4VoiceSourceNoise{Phase: f32("dec_phase"), Noise: f32("dec_sine_noise")}
			src, err := d.HiFT.Source(f32("dec_f0"), rnd)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "source", src, f32("dec_source"), 1e-4)
			wav, err := d.HiFT.vocode(refMel, frames, rnd, f32("dec_f0"))
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "wav (reference F0)", wav, f32("dec_wav"), 2e-4)
			// With its own F0 (within 2e-5 Hz of the reference's) the
			// accumulated sine phase stays at the F32 floor too: 7e-6 here.
			wav, err = d.HiFT.Vocode(refMel, frames, rnd)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "wav", wav, f32("dec_wav"), 1e-4)
		})
	}
}
