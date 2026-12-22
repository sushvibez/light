package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"slices"
	"strconv"
	"testing"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestKimiAudioDetokenizerMatchesReference runs Kimi-Audio's speech output
// with tiny random weights against its own code
// (scripts/verify/ref_kimi_audio.py, KimiAudio.detokenize_audio): the
// vocoder on one mel, then 105 codes in four streamed chunks (look-ahead,
// the DiT's KV cache trimmed to 200 frames, the vocoder cross-fades) with
// the reference's starting noise. CPU and WebGPU.
func TestKimiAudioDetokenizerMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/kimi-audio-tiny/")
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Detok struct {
			Chunks      int `json:"chunks"`
			MaxKVTokens int `json:"max_kv_tokens"`
			LookAhead   int `json:"look_ahead"`
			ODESteps    int `json:"ode_steps"`
			Upsample    int `json:"upsample"`
			Chunk       int `json:"chunk"`
		} `json:"detok"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f32 := func(x *tensor.Tensor) []float32 { return tensor.MustSlice[float32](x) }
	maxDiff := func(t *testing.T, name string, got, want []float32, tol float64) {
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
		t.Run(dev.String(), func(t *testing.T) {
			d, err := LoadKimiDetokenizer(KimiDetokFiles{Config: dir + "detok_config.yaml", Weights: dir + "detok.safetensors",
				VocoderConfig: dir + "vocoder_config.json", VocoderWeights: dir + "vocoder.safetensors"}, dev)
			if err != nil {
				t.Fatal(err)
			}
			if !d.Cfg.NormalizeMel || d.Cfg.HiddenSize != 64 || d.Cfg.SemanticVocab != 64 {
				t.Fatalf("config %+v", d.Cfg)
			}
			m := meta.Detok
			d.MaxKVTokens, d.LookAhead, d.ODESteps, d.Upsample = m.MaxKVTokens, m.LookAhead, m.ODESteps, m.Upsample
			d.FirstChunkTokens, d.ChunkTokens = m.Chunk, m.Chunk

			mel0 := ref["detok_mel0"]
			w0, err := d.vocode(f32(mel0), mel0.Dim(0))
			if err != nil {
				t.Fatal(err)
			}
			// The tiny vocoder's random SnakeBeta parameters (log scale,
			// N(0, 1)) make it ill-conditioned: Kimi-Audio's own BigVGAN in
			// torch F32 is 3.0e-4 from the same model in F64 on this mel
			// and up to 7.4e-4 on the detokenizer's chunk mels. Light is
			// 2.9e-4 (CPU) and 4.3e-4 (WebGPU) from F64, the same floor.
			maxDiff(t, "vocoder", w0, f32(ref["voc_wav0"]), 6e-4)

			next := 0
			d.Noise = func(n int) []float32 {
				x := ref["detok_noise"+strconv.Itoa(next)]
				next++
				if x == nil || x.NumElements() != n {
					t.Fatalf("noise %d: want %d values", next-1, n)
				}
				return f32(x)
			}
			chunk := 0
			d.onMel = func(mel []float32, frames int) {
				want := ref["detok_mel"+strconv.Itoa(chunk)]
				if want == nil || want.Dim(0) != frames {
					t.Fatalf("chunk %d: %d frames", chunk, frames)
				}
				maxDiff(t, "mel chunk "+strconv.Itoa(chunk), mel, f32(want), 1e-3)
				chunk++
			}
			wav, err := d.Detokenize(tensor.MustSlice[int64](ref["detok_codes"]))
			if err != nil {
				t.Fatal(err)
			}
			if chunk != m.Chunks {
				t.Errorf("%d chunks, want %d", chunk, m.Chunks)
			}
			maxDiff(t, "speech", wav, f32(ref["detok_wav"]), 1e-3) // the vocoder's F32 floor, above
		})
	}
}

// TestKimiAudioMatchesReference runs Kimi-Audio's audio-in path with tiny
// random weights against Kimi-Audio's own code
// (scripts/verify/ref_kimi_audio.py): the GLM-4-Voice tokenizer's mel and
// codes, the Whisper features, the two-stream prompts, the text and audio
// logits of a prefill and greedy generation (text only, and text + audio).
// CPU and WebGPU.
func TestKimiAudioMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/kimi-audio-tiny/")
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Delay      int    `json:"delay"`
		TextPrompt string `json:"text_prompt"`
		Cases      map[string]struct {
			Output     string  `json:"output"`
			Steps      int     `json:"steps"`
			AudioIDs   []int64 `json:"audio_ids"`
			TextIDs    []int64 `json:"text_ids"`
			Continuous []int   `json:"continuous"`
			GenAudio   []int64 `json:"gen_audio"`
			GenText    []int64 `json:"gen_text"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	samples, rate, err := audio.ReadWAV("../testdata/whisper/front_center_16k.wav")
	if err != nil || rate != 16000 {
		t.Fatalf("wav: %v (rate %d)", err, rate)
	}
	f32 := func(x *tensor.Tensor) []float32 {
		c, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	maxDiff := func(t *testing.T, name string, got, want []float32, tol float64) {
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
	ints := func(x *tensor.Tensor) []int64 { return tensor.MustSlice[int64](x) }

	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadKimiAudio(KimiAudioFiles{
				Config: dir + "lm_config.json", Weights: []string{dir + "lm.safetensors"},
				WhisperConfig: dir + "whisper_config.json", WhisperWeights: []string{dir + "whisper.safetensors"},
				VQConfig: dir + "vq_config.json", VQWeights: []string{dir + "vq.safetensors"},
			}, dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			if m.Cfg.AudioDelay != meta.Delay {
				t.Fatalf("delay %d, want %d", m.Cfg.AudioDelay, meta.Delay)
			}

			// Discrete tokens: the feature extractor's mel, then the codes from
			// the reference mel and end to end.
			vqMel, frames, err := m.VQ.VQMel(samples)
			if err != nil {
				t.Fatal(err)
			}
			wantMel := ref["vq_mel"]
			if frames != wantMel.Dim(1) {
				t.Fatalf("vq mel: %d frames, want %d", frames, wantMel.Dim(1))
			}
			maxDiff(t, "vq mel", vqMel, f32(wantMel), 2e-3)
			wantCodes := ints(ref["vq_codes"])
			codes, err := m.VQ.TokenizeMel(f32(wantMel), frames, len(samples))
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(codes, wantCodes) {
				t.Errorf("codes from the reference mel %v, want %v", codes, wantCodes)
			}
			if codes, err = m.VQ.Tokenize(samples); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(codes, wantCodes) {
				t.Errorf("codes %v, want %v", codes, wantCodes)
			}

			// Continuous features: Light's 30 s mel against the reference's
			// first 200 frames (the rest is the silence floor, equal to frame
			// 199), the encoder on the reference mel, then end to end.
			head := ref["whisper_mel_head"]
			nMel, hf := head.Dim(0), head.Dim(1)
			hv := f32(head)
			mel, err := audio.LogMel(samples, m.melFilters)
			if err != nil {
				t.Fatal(err)
			}
			got := make([]float32, 0, nMel*hf)
			full := make([]float32, nMel*audio.WhisperFrames)
			for b := range nMel {
				got = append(got, mel[b*audio.WhisperFrames:b*audio.WhisperFrames+hf]...)
				copy(full[b*audio.WhisperFrames:], hv[b*hf:(b+1)*hf])
				for f := hf; f < audio.WhisperFrames; f++ {
					full[b*audio.WhisperFrames+f] = hv[b*hf+hf-1]
				}
			}
			maxDiff(t, "whisper mel", got, hv, 2e-3)
			wantFeat := ref["whisper_feature"]
			feat, err := m.WhisperFeaturesMel(full, len(samples))
			if err != nil {
				t.Fatal(err)
			}
			maxDiff(t, "whisper feature", f32(feat), f32(wantFeat), 1e-4)
			featE2E, err := m.WhisperFeatures(samples)
			if err != nil {
				t.Fatal(err)
			}
			maxDiff(t, "whisper feature end to end", f32(featE2E), f32(wantFeat), 2e-2)

			// The decoder, on the reference's codes and features.
			wf, err := wantFeat.To(dev)
			if err != nil {
				t.Fatal(err)
			}
			clip := &KimiAudioClip{Codes: wantCodes, Feature: wf}
			var text []int64
			for _, c := range meta.TextPrompt {
				text = append(text, int64(c)%190+3)
			}
			msgs := map[string][]KimiAudioMessage{
				"asr_text": {{Role: "user", Text: text}, {Role: "user", Audio: clip}},
				"qa_both":  {{Role: "user", Audio: clip}},
			}
			for name, c := range meta.Cases {
				t.Run(name, func(t *testing.T) {
					p, err := m.Prompt(msgs[name], c.Output)
					if err != nil {
						t.Fatal(err)
					}
					cont := make([]int, len(p.Continuous))
					for i, b := range p.Continuous {
						if b {
							cont[i] = 1
						}
					}
					if !slices.Equal(p.AudioIDs, c.AudioIDs) || !slices.Equal(p.TextIDs, c.TextIDs) || !slices.Equal(cont, c.Continuous) {
						t.Fatalf("prompt\n audio %v\n text  %v\n cont  %v\nwant\n audio %v\n text  %v\n cont  %v",
							p.AudioIDs, p.TextIDs, cont, c.AudioIDs, c.TextIDs, c.Continuous)
					}
					tl, al, err := m.Step(p.AudioIDs, p.TextIDs, p.Continuous, p.Features, nil, false)
					if err != nil {
						t.Fatal(err)
					}
					maxDiff(t, "text logits", f32(tl), f32(ref[name+"_text_logits"]), 2e-4)
					maxDiff(t, "audio logits", f32(al), f32(ref[name+"_audio_logits"]), 2e-4)
					ga, gt, err := m.Generate(p, KimiAudioGenerateOptions{Output: c.Output, MaxNewTokens: c.Steps})
					if err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(gt, c.GenText) || !slices.Equal(ga, c.GenAudio) {
						t.Errorf("generated text %v audio %v, want text %v audio %v", gt, ga, c.GenText, c.GenAudio)
					}
				})
			}
		})
	}
}
