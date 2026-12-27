package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestLTX25DFRRealMatchesDiffusers replays scripts/verify/ref_ltx25_dfr_real.py:
// LTX-2.5's DFR recipe on the real weights (BF16 on both sides): stage 1
// at half size with an image and a video condition and keyframe slots,
// stage 2 at full size from diffusers' upsampled latents and slots with
// the stage-1 reference, and one temporal refine round (ancestral Euler,
// diffusers' draws). Each step is teacher-forced: it starts from
// diffusers' packed sequence (and audio) before it, and its result is
// compared with diffusers' after it.
//
//	LIGHT_LTX25_DFR_REF=<out> LIGHT_LTX25_PIPE=<snapshot> \
//	  go test ./diffusion -run TestLTX25DFRRealMatchesDiffusers -v -timeout 60m
func TestLTX25DFRRealMatchesDiffusers(t *testing.T) {
	dir, pipe := os.Getenv("LIGHT_LTX25_DFR_REF"), os.Getenv("LIGHT_LTX25_PIPE")
	if dir == "" || pipe == "" {
		t.Skip("set LIGHT_LTX25_DFR_REF and LIGHT_LTX25_PIPE (scripts/verify/ref_ltx25_dfr_real.py)")
	}
	var meta struct {
		Prompt        string
		Width, Height int
		Frames, Seed  int
		SrcH          int `json:"src_height"`
		SrcW          int `json:"src_width"`
		Conditions    []struct {
			Index    int
			Strength float32
			Frames   int
		}
		S0Positions []int `json:"s0_positions"`
		S1Positions []int `json:"s1_positions"`
		RPositions  []int `json:"r_positions"`
		RTiles      int   `json:"r_tiles"`
		Canvas      int
		GenerateS   float64 `json:"generate_s"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	get := func(name string) []float32 {
		t.Helper()
		x := ref[name]
		if x == nil {
			t.Fatalf("reference has no %s", name)
		}
		return refF32(t, x)
	}
	tens := func(name string) *tensor.Tensor {
		t.Helper()
		x, err := tensor.New(get(name), ref[name].Shape().Dims(), device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	var conds []LTX2Keyframe
	for k, c := range meta.Conditions {
		var frames []image.Image
		for f := range c.Frames {
			img := image.NewRGBA(image.Rect(0, 0, meta.SrcW, meta.SrcH))
			for y := range meta.SrcH {
				for x := range meta.SrcW {
					for ch := range 3 {
						v := x*(7+ch) + y*(13-2*ch) + f*(11+5*ch) + ((x*y+3*k)%7)*9 + 40*k
						img.Pix[(y*meta.SrcW+x)*4+ch] = uint8(v % 256)
					}
					img.Pix[(y*meta.SrcW+x)*4+3] = 255
				}
			}
			frames = append(frames, img)
		}
		kf := LTX2Keyframe{Index: c.Index, Strength: c.Strength}
		if c.Frames == 1 {
			kf.Image = frames[0]
		} else {
			kf.Video = frames
		}
		conds = append(conds, kf)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := LoadLTX2(pipe, dev, LTX2LoadOptions{Storage16: true, Sequential: true,
		Upsampler: filepath.Join(pipe, "latent_upsampler"), TemporalUpsampler: filepath.Join(pipe, "temporal_latent_upsampler")})
	if err != nil {
		t.Fatal(err)
	}
	ids, err := p.tokenize(meta.Prompt, 1024)
	if err != nil {
		t.Fatal(err)
	}
	rel := func(got, want, prev []float32) (float64, float64) {
		var se, sw, sd float64
		for i, w := range want {
			e := float64(got[i] - w)
			se, sw = se+e*e, sw+float64(w)*float64(w)
			if prev != nil {
				d := float64(w - prev[i])
				sd += d * d
			}
		}
		return math.Sqrt(se / sw), math.Sqrt(se / max(sd, 1e-30))
	}
	worst := 0.0
	compare := func(label, name, prevName string, got []float32) {
		t.Helper()
		want := get(name)
		if len(want) != len(got) {
			t.Fatalf("%s: Light %d values, diffusers %d", label, len(got), len(want))
		}
		var prev []float32
		if prevName != "" {
			prev = get(prevName)
		}
		r, rs := rel(got, want, prev)
		worst = max(worst, r)
		if prev != nil {
			t.Logf("%s (teacher-forced): %.3g %% of the latents, %.3g %% of the step's change", label, 100*r, 100*rs)
		} else {
			t.Logf("%s: %.3g %% of the latents", label, 100*r)
		}
	}
	teach := func(k int) func(int, []float32, []float32) error {
		return func(i int, x, ax []float32) error {
			if i == 0 {
				return nil
			}
			v, a := get(fmt.Sprintf("s%d_step%d", k, i-1)), get(fmt.Sprintf("s%d_astep%d", k, i-1))
			if len(v) != len(x) || len(a) != len(ax) {
				return fmt.Errorf("reference step %d: %d / %d values, Light %d / %d", i-1, len(v), len(a), len(x), len(ax))
			}
			copy(x, v)
			copy(ax, a)
			return nil
		}
	}
	onStep := func(k int) func(int, []float32, []float32) {
		return func(i int, x, ax []float32) {
			prev := ""
			if i > 0 {
				prev = fmt.Sprintf("s%d_step%d", k, i-1)
			}
			compare(fmt.Sprintf("stage %d step %d", k+1, i), fmt.Sprintf("s%d_step%d", k, i), prev, x)
		}
	}
	o1 := LTX2DFROptions{PromptIDs: ids, Width: meta.Width / 2, Height: meta.Height / 2, Frames: meta.Frames,
		Conditions: conds, Noise: get("s0_noise"), AudioNoise: get("s0_anoise"), OnStep: onStep(0), teach: teach(0)}
	r1, err := p.GenerateDFR(o1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r1.SlotPositions, meta.S0Positions) {
		t.Errorf("stage 1 slots at %v, want %v", r1.SlotPositions, meta.S0Positions)
	}
	upv, err := p.Upsample(tens("s0_latents"), LTX2UpsampleOptions{})
	if err != nil {
		t.Fatal(err)
	}
	gu, err := hostF32(upv)
	if err != nil {
		t.Fatal(err)
	}
	ru, _ := rel(gu, get("upv"), nil)
	t.Logf("upsampler on diffusers' stage-1 latents: %.3g %%", 100*ru)
	o2 := LTX2DFROptions{PromptIDs: ids, Width: meta.Width, Height: meta.Height, Frames: meta.Frames,
		Conditions: conds, Sigmas: LTX2Stage2Sigmas, Latents: tens("upv"), AudioLatents: tens("s0_audio"),
		SlotLatents: tens("upk"), SlotPositions: meta.S0Positions, Reference: tens("s0_latents"),
		Noise: get("s1_noise"), AudioNoise: get("s1_anoise"), OnStep: onStep(1), teach: teach(1)}
	if _, err := p.GenerateDFR(o2); err != nil {
		t.Fatal(err)
	}
	r3, err := p.RefineDFRRound(LTX2DFRRoundOptions{PromptIDs: ids, Latents: tens("s1_latents"),
		Slots: tens("s1_keyframes"), SlotPositions: meta.S1Positions, AudioLatents: tens("s0_audio"),
		Conditions: conds, ConditionFrames: meta.Frames, SourceSeconds: float64(meta.Canvas) / 24,
		TileNoise: func(k, n int) []float32 { return get(fmt.Sprintf("r_t%d_noise", k)) },
		StepNoise: func(k, i, n int) []float32 { return get(fmt.Sprintf("r_t%d_n%d", k, i)) },
		teach: func(k, i int, x []float32) error {
			if i == 0 {
				return nil
			}
			v := get(fmt.Sprintf("r_t%d_step%d", k, i-1))
			if len(v) != len(x) {
				return fmt.Errorf("reference tile %d step %d: %d values, Light %d", k, i-1, len(v), len(x))
			}
			copy(x, v)
			return nil
		},
		OnStep: func(k, i int, x []float32) {
			prev := ""
			if i > 0 {
				prev = fmt.Sprintf("r_t%d_step%d", k, i-1)
			}
			compare(fmt.Sprintf("round tile %d step %d", k, i), fmt.Sprintf("r_t%d_step%d", k, i), prev, x)
		}})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r3.SlotPositions, meta.RPositions) {
		t.Errorf("round keyframes at %v, want %v", r3.SlotPositions, meta.RPositions)
	}
	t.Logf("worst teacher-forced step: %.3g %% of the latents (diffusers generated in %.1f s)", 100*worst, meta.GenerateS)
	if worst > 0.05 {
		t.Errorf("a teacher-forced step is %.3g %% from diffusers' (bar 5 %%)", 100*worst)
	}
}
