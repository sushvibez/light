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

// TestQwen3OmniMatchesTransformers runs a tiny random Qwen3-Omni against
// transformers' own classes (scripts/verify/ref_qwen3_omni.py, F32, CPU):
// the audio encoder on 230 mel frames (three chunks, two attention
// windows); the thinker on an audio prompt (prefill and 5 greedy steps);
// the vision tower on an image and a two-frame video, their MRoPE
// positions and the thinker on an image + video + audio prompt; code2wav
// on random codes; and the whole speech path (thinker, talker, code
// predictor, code2wav) greedy with the repetition penalty. CPU and WebGPU.
func TestQwen3OmniMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/qwen3-omni-tiny/")
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	type greedyCase struct {
		IDs    []int64 `json:"ids"`
		Greedy []int64 `json:"greedy"`
		Delta  int64   `json:"delta"`
	}
	var meta struct {
		Audio  greedyCase `json:"audio"`
		Vision struct {
			greedyCase
			Positions   [3][]int64 `json:"positions"`
			ImageGrid   [][3]int   `json:"image_grid"`
			VideoGrid   [][3]int   `json:"video_grid"`
			VideoSecs   []float64  `json:"video_seconds_per_grid"`
			AudioFrames int        `json:"audio_frames"`
			AudioTokens int        `json:"audio_tokens"`
		} `json:"vision"`
		Speech struct {
			IDs       []int64   `json:"ids"`
			Sequence  []int64   `json:"sequence"`
			Codes     [][]int64 `json:"codes"`
			MaxCodes  int       `json:"talker_max_new_tokens"`
			MaxTokens int       `json:"thinker_max_new_tokens"`
			Penalty   float64   `json:"repetition_penalty"`
		} `json:"speech"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	f32 := func(name string) []float32 {
		x, ok := ref[name]
		if !ok {
			t.Fatalf("ref has no %s", name)
		}
		return tensor.MustSlice[float32](x)
	}
	host := func(x *tensor.Tensor) []float32 {
		c, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	cmp := func(t *testing.T, name string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > tol || math.IsNaN(md) {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		m, err := LoadQwen3Omni(dir, dev, dtype.F32, Qwen3OmniOptions{Speech: true})
		if err != nil {
			t.Fatal(err)
		}
		tk := m.Cfg.Tokens
		encode := func(t *testing.T, name string) *tensor.Tensor {
			x, valid, err := m.PadMel(f32(name))
			if err != nil {
				t.Fatal(err)
			}
			a, err := m.EncodeAudio(x, valid)
			if err != nil {
				t.Fatal(err)
			}
			return a
		}
		greedy := func(t *testing.T, p Qwen3OmniPrompt, last string, steps string, want greedyCase) {
			st, row, err := m.Prefill(p)
			if err != nil {
				t.Fatal(err)
			}
			if st.Delta != want.Delta {
				t.Errorf("delta %d, want %d", st.Delta, want.Delta)
			}
			cmp(t, "prefill logits", row, f32(last), 1e-4)
			V := len(row)
			wantSteps := f32(steps)
			var gen []int64
			next := int64(argmax(row))
			for i := range want.Greedy {
				gen = append(gen, next)
				if row, err = m.Step(st, next); err != nil {
					t.Fatal(err)
				}
				cmp(t, "step logits", row, wantSteps[i*V:(i+1)*V], 1e-4)
				next = int64(argmax(row))
			}
			if !slices.Equal(gen, want.Greedy) {
				t.Errorf("greedy %v, want %v", gen, want.Greedy)
			}
		}

		t.Run(dev.String()+"/audio", func(t *testing.T) {
			a := encode(t, "mel_a")
			cmp(t, "audio encoder", host(a), f32("audio_a"), 1e-4)
			if n := m.AudioTokens(230); n != a.Dim(0) {
				t.Errorf("AudioTokens(230) = %d, encoder gave %d", n, a.Dim(0))
			}
			cmp(t, "audio encoder, 45 frames", host(encode(t, "mel_c")), f32("audio_c"), 1e-4)
			greedy(t, Qwen3OmniPrompt{IDs: meta.Audio.IDs, Audio: []*tensor.Tensor{a}}, "audio_last", "audio_steps", meta.Audio)
		})

		t.Run(dev.String()+"/vision", func(t *testing.T) {
			v := meta.Vision
			px := func(name string) *tensor.Tensor {
				x, err := ref[name].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			img, err := m.EncodeVision(px("pixels_image"), v.ImageGrid[0], 0)
			if err != nil {
				t.Fatal(err)
			}
			vid, err := m.EncodeVision(px("pixels_video"), v.VideoGrid[0], v.VideoSecs[0])
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				name string
				x    *Qwen3OmniVisual
			}{{"image", img}, {"video", vid}} {
				cmp(t, c.name+" merged", host(c.x.Merged), f32(c.name+"_merged"), 1e-4)
				var deep []float32
				for _, d := range c.x.Deep {
					deep = append(deep, host(d)...)
				}
				cmp(t, c.name+" deepstack", deep, f32(c.name+"_deep"), 1e-4)
			}
			images, videos := []*Qwen3OmniVisual{img}, []*Qwen3OmniVisual{vid}
			rt := Qwen3OmniRopeTokens{Image: tk.Image, Video: tk.Video, Audio: tk.Audio, VisionStart: tk.VisionStart, AudioStart: tk.AudioStart}
			pos, delta, err := Qwen3OmniRopeIndex(v.IDs, rt, images, videos, []int{v.AudioTokens}, m.Vision.Cfg.SpatialMergeSize, m.Cfg.PositionPerSecond, false)
			if err != nil {
				t.Fatal(err)
			}
			for s := range 3 {
				if !slices.Equal(pos[s], v.Positions[s]) {
					t.Fatalf("MRoPE stream %d: %v, want %v", s, pos[s], v.Positions[s])
				}
			}
			if delta != v.Delta {
				t.Errorf("delta %d, want %d", delta, v.Delta)
			}
			if n := m.AudioTokens(v.AudioFrames); n != v.AudioTokens {
				t.Errorf("AudioTokens(%d) = %d, want %d", v.AudioFrames, n, v.AudioTokens)
			}
			a := encode(t, "mel_b")
			greedy(t, Qwen3OmniPrompt{IDs: v.IDs, Audio: []*tensor.Tensor{a}, Images: images, Videos: videos},
				"vision_last", "vision_steps", v.greedyCase)
		})

		t.Run(dev.String()+"/code2wav", func(t *testing.T) {
			c := ref["c2w_codes"]
			cv := tensor.MustSlice[int32](c)
			codes := make([][]int64, c.Dim(0))
			for q := range codes {
				for _, x := range cv[q*c.Dim(1) : (q+1)*c.Dim(1)] {
					codes[q] = append(codes[q], int64(x))
				}
			}
			wav, err := m.Code2Wav.Decode(codes)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "code2wav", wav, f32("c2w_wav"), 1e-4)
		})

		t.Run(dev.String()+"/speech", func(t *testing.T) {
			s := meta.Speech
			a := encode(t, "mel_a")
			st, gen, err := m.GenerateText(Qwen3OmniPrompt{IDs: s.IDs, Audio: []*tensor.Tensor{a}},
				Qwen3OmniTextOptions{MaxTokens: s.MaxTokens, EOS: []int64{tk.IMEnd}})
			if err != nil {
				t.Fatal(err)
			}
			if want := s.Sequence[len(s.IDs):]; !slices.Equal(gen, want) {
				t.Fatalf("thinker %v, want %v", gen, want)
			}
			var logits []float32
			codes, wav, err := m.Speak(st, gen, Qwen3OmniSpeechOptions{Speaker: "ethan", MaxCodes: s.MaxCodes,
				RepetitionPenalty: s.Penalty, OnLogits: func(_ int, row []float32) { logits = append(logits, row...) }})
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "talker logits", logits, f32("speech_talker_logits"), 1e-4)
			if len(codes) != len(s.Codes) {
				t.Fatalf("%d code groups, want %d", len(codes), len(s.Codes))
			}
			for g := range codes {
				if !slices.Equal(codes[g], s.Codes[g]) {
					t.Errorf("code group %d: %v, want %v", g, codes[g], s.Codes[g])
				}
			}
			cmp(t, "speech wav", wav, f32("speech_wav"), 1e-4)

			// Teacher-forced on the reference codes, the talker and the
			// code predictor pick those same codes at every frame.
			steps := 0
			if _, _, err := m.Speak(st, gen, Qwen3OmniSpeechOptions{Speaker: "ethan", RepetitionPenalty: s.Penalty,
				Force: s.Codes, OnForced: func(step int, own []int64) {
					if step == len(s.Codes[0]) {
						return // past the last frame: the reference stopped at max_new_tokens
					}
					steps++
					for g, c := range own {
						if c != s.Codes[g][step] {
							t.Errorf("forced frame %d, group %d: picked %d, want %d", step, g, c, s.Codes[g][step])
						}
					}
				}}); err != nil {
				t.Fatal(err)
			}
			if steps != len(s.Codes[0]) {
				t.Errorf("%d forced frames, want %d", steps, len(s.Codes[0]))
			}
		})
	}
}
