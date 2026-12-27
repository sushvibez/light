package models

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestQwen3OmniVideoMatchesTransformers checks video input against
// scripts/verify/ref_qwen3_omni_video.py (transformers, F32, CPU) on the
// tiny random Qwen3-Omni: Qwen2VLVideoProcessor's frame sampling at 2 fps
// and its patches of five drawn frames; the processor's interleaved run for
// a video with its own sound; get_rope_index positions of a video prompt
// with and without that sound; the thinker's prefill logits and greedy
// steps on both; and the speech path (talker, code predictor, code2wav)
// from the prompt with sound. CPU and WebGPU.
func TestQwen3OmniVideoMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	const dir = "testdata/qwen3-omni-video/"
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	type promptCase struct {
		IDs       []int64    `json:"ids"`
		Positions [3][]int64 `json:"positions"`
		Greedy    []int64    `json:"greedy"`
		Delta     int64      `json:"delta"`
	}
	var meta struct {
		Samples []struct {
			Total   int     `json:"total"`
			FPS     float64 `json:"fps"`
			Indices []int   `json:"indices"`
		} `json:"samples"`
		VideoGrid   [3]int     `json:"video_grid"`
		SecsPerGrid float64    `json:"seconds_per_grid"`
		AudioFrames int        `json:"audio_frames"`
		AudioTokens int        `json:"audio_tokens"`
		Video       promptCase `json:"video"`
		AV          promptCase `json:"av"`
		AVSpeech    struct {
			Sequence  []int64   `json:"sequence"`
			Codes     [][]int64 `json:"codes"`
			MaxCodes  int       `json:"talker_max_new_tokens"`
			MaxTokens int       `json:"thinker_max_new_tokens"`
			Penalty   float64   `json:"repetition_penalty"`
		} `json:"av_speech"`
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

	t.Run("sampling", func(t *testing.T) {
		for _, s := range meta.Samples {
			got := QwenSampleFrames(s.Total, s.FPS, 2, 4, 768, 2)
			if !slices.Equal(got, s.Indices) {
				t.Errorf("%d frames at %g fps: %v, want %v", s.Total, s.FPS, got, s.Indices)
			}
		}
	})

	// The drawn frames as images, and the processor's patches of them.
	fr := ref["frames"]
	T, H, W := fr.Dim(0), fr.Dim(1), fr.Dim(2)
	fv := tensor.MustSlice[uint8](fr)
	var frames []image.Image
	for i := range T {
		img := image.NewRGBA(image.Rect(0, 0, W, H))
		for p := range H * W {
			copy(img.Pix[4*p:4*p+3], fv[(i*H*W+p)*3:(i*H*W+p)*3+3])
			img.Pix[4*p+3] = 255
		}
		frames = append(frames, img)
	}
	vcfg := Qwen35ImageConfig{PatchSize: 4, TemporalPatchSize: 2, MergeSize: 2, MinPixels: 256, MaxPixels: 768}
	px, grid, err := QwenVideoPatches(frames, vcfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Run("patches", func(t *testing.T) {
		if grid != meta.VideoGrid {
			t.Fatalf("grid %v, want %v", grid, meta.VideoGrid)
		}
		cmp(t, "video patches", px, f32("pixels_video"), 1e-6)
	})

	tk := Qwen3OmniTokens{IMStart: 500, IMEnd: 501, User: 503, Assistant: 504, AudioStart: 505, AudioEnd: 506,
		Audio: 507, Image: 508, Video: 509, VisionStart: 510, VisionEnd: 511}
	span := func(ids []int64) []int64 { return ids[4 : len(ids)-7] } // between <|vision_start|> and <|vision_end|>
	t.Run("placeholders", func(t *testing.T) {
		if got := Qwen3OmniVideoPlaceholders(tk, meta.VideoGrid, 2, meta.SecsPerGrid, 13, 0); !slices.Equal(got, span(meta.Video.IDs)) {
			t.Errorf("video run %v, want %v", got, span(meta.Video.IDs))
		}
		if got := Qwen3OmniVideoPlaceholders(tk, meta.VideoGrid, 2, meta.SecsPerGrid, 13, meta.AudioTokens); !slices.Equal(got, span(meta.AV.IDs)) {
			t.Errorf("video with sound run %v, want %v", got, span(meta.AV.IDs))
		}
	})

	vis := &Qwen3OmniVisual{Grid: meta.VideoGrid, SecondsPerGrid: meta.SecsPerGrid}
	rt := Qwen3OmniRopeTokens{Image: tk.Image, Video: tk.Video, Audio: tk.Audio, VisionStart: tk.VisionStart, AudioStart: tk.AudioStart}
	t.Run("positions", func(t *testing.T) {
		for _, c := range []struct {
			name string
			pc   promptCase
			lens []int
			av   bool
		}{{"video", meta.Video, nil, false}, {"video with sound", meta.AV, []int{meta.AudioTokens}, true}} {
			pos, delta, err := Qwen3OmniRopeIndex(c.pc.IDs, rt, nil, []*Qwen3OmniVisual{vis}, c.lens, 2, 13, c.av)
			if err != nil {
				t.Fatal(err)
			}
			for s := range 3 {
				if !slices.Equal(pos[s], c.pc.Positions[s]) {
					t.Errorf("%s: MRoPE stream %d: %v, want %v", c.name, s, pos[s], c.pc.Positions[s])
				}
			}
			if delta != c.pc.Delta {
				t.Errorf("%s: delta %d, want %d", c.name, delta, c.pc.Delta)
			}
		}
	})

	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		m, err := LoadQwen3Omni(testfix.Path("testdata/qwen3-omni-tiny/"), dev, dtype.F32, Qwen3OmniOptions{Speech: true})
		if err != nil {
			t.Fatal(err)
		}
		pd := 3 * vcfg.TemporalPatchSize * vcfg.PatchSize * vcfg.PatchSize
		pt, err := tensor.New(px, []int{len(px) / pd, pd}, dev)
		if err != nil {
			t.Fatal(err)
		}
		v, err := m.EncodeVision(pt, grid, meta.SecsPerGrid)
		if err != nil {
			t.Fatal(err)
		}
		mel, valid, err := m.PadMel(f32("mel"))
		if err != nil {
			t.Fatal(err)
		}
		a, err := m.EncodeAudio(mel, valid)
		if err != nil {
			t.Fatal(err)
		}
		if a.Dim(0) != meta.AudioTokens {
			t.Fatalf("%d audio tokens, want %d", a.Dim(0), meta.AudioTokens)
		}
		greedy := func(t *testing.T, p Qwen3OmniPrompt, want promptCase, last, steps string) {
			st, row, err := m.Prefill(p)
			if err != nil {
				t.Fatal(err)
			}
			if st.Delta != want.Delta {
				t.Errorf("delta %d, want %d", st.Delta, want.Delta)
			}
			cmp(t, "prefill logits", row, f32(last), 1e-4)
			V, ws := len(row), f32(steps)
			var gen []int64
			next := int64(argmax(row))
			for i := range want.Greedy {
				gen = append(gen, next)
				if row, err = m.Step(st, next); err != nil {
					t.Fatal(err)
				}
				cmp(t, "step logits", row, ws[i*V:(i+1)*V], 1e-4)
				next = int64(argmax(row))
			}
			if !slices.Equal(gen, want.Greedy) {
				t.Errorf("greedy %v, want %v", gen, want.Greedy)
			}
		}
		t.Run(dev.String()+"/video", func(t *testing.T) {
			greedy(t, Qwen3OmniPrompt{IDs: meta.Video.IDs, Videos: []*Qwen3OmniVisual{v}}, meta.Video, "video_last", "video_steps")
		})
		av := Qwen3OmniPrompt{IDs: meta.AV.IDs, Audio: []*tensor.Tensor{a}, Videos: []*Qwen3OmniVisual{v}, AudioInVideo: true}
		t.Run(dev.String()+"/video with sound", func(t *testing.T) {
			greedy(t, av, meta.AV, "av_last", "av_steps")
		})
		t.Run(dev.String()+"/speech", func(t *testing.T) {
			s := meta.AVSpeech
			st, gen, err := m.GenerateText(av, Qwen3OmniTextOptions{MaxTokens: s.MaxTokens, EOS: []int64{tk.IMEnd}})
			if err != nil {
				t.Fatal(err)
			}
			if want := s.Sequence[len(av.IDs):]; !slices.Equal(gen, want) {
				t.Fatalf("thinker %v, want %v", gen, want)
			}
			codes, wav, err := m.Speak(st, gen, Qwen3OmniSpeechOptions{Speaker: "ethan", MaxCodes: s.MaxCodes, RepetitionPenalty: s.Penalty})
			if err != nil {
				t.Fatal(err)
			}
			for g := range codes {
				if g >= len(s.Codes) || !slices.Equal(codes[g], s.Codes[g]) {
					t.Fatalf("code group %d: %v, want %v", g, codes[g], s.Codes)
				}
			}
			cmp(t, "speech wav", wav, f32("av_speech_wav"), 1e-4)
		})
	}
}
