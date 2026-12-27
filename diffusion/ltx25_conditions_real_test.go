package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestLTX25ConditionsRealMatchesDiffusers replays
// scripts/verify/ref_ltx25_conditions_real.py: video conditions (a 9-frame
// video at latent frame 0, one at latent frame 3, an image at the last)
// through LTX-2.5's two-stage recipe on the real weights, BF16 on both
// sides. Each step is teacher-forced: it starts from diffusers' packed
// video (the appended condition tokens included) and audio latents
// before it, and its result is compared with diffusers' after it, so a
// step's error is not the free run's BF16 drift. Stage 2 starts from
// diffusers' upsampled latents; the upsampler is compared on its own.
//
//	LIGHT_LTX25_COND_REF=<out> LIGHT_LTX25_PIPE=<snapshot> \
//	  go test ./diffusion -run TestLTX25ConditionsRealMatchesDiffusers -v -timeout 60m
func TestLTX25ConditionsRealMatchesDiffusers(t *testing.T) {
	dir, pipe := os.Getenv("LIGHT_LTX25_COND_REF"), os.Getenv("LIGHT_LTX25_PIPE")
	if dir == "" || pipe == "" {
		t.Skip("set LIGHT_LTX25_COND_REF and LIGHT_LTX25_PIPE (scripts/verify/ref_ltx25_conditions_real.py)")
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
		GenerateS float64 `json:"generate_s"`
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
	var kfs []LTX2Keyframe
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
		kfs = append(kfs, kf)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := LoadLTX2(pipe, dev, LTX2LoadOptions{Storage16: true, Sequential: true, Upsampler: filepath.Join(pipe, "latent_upsampler")})
	if err != nil {
		t.Fatal(err)
	}
	ids, err := p.tokenize(meta.Prompt, 1024)
	if err != nil {
		t.Fatal(err)
	}
	C, F := 128, (meta.Frames-1)/8+1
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
	unpackNoise := func(name string, h, w int) (*tensor.Tensor, *tensor.Tensor) {
		v := get(name) // (1, F·h·w + K·h·w, C)
		S := F * h * w
		base, err := tensor.New(append([]float32(nil), v[:S*C]...), []int{1, F, h, w, C}, device.CPU())
		if err == nil {
			base, err = permuteVideo(base)
		}
		if err != nil {
			t.Fatal(err)
		}
		kn, err := tensor.New(append([]float32(nil), v[S*C:]...), []int{1, len(v)/C - S, C}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return base, kn
	}
	audioNoise := func(name string, L int) *tensor.Tensor { // packed (1, L, C·M) -> (1, 8, L, 16)
		v := get(name)
		a, err := tensor.New(v, []int{1, L, 8, 16}, device.CPU())
		if err == nil {
			a, err = a.Permute(0, 2, 1, 3)
		}
		if err == nil {
			a, err = a.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	worst := 0.0
	run := func(k int, o LTX2Options, sigmas []float32) *LTX2Result {
		t.Helper()
		h, w := o.Height/32, o.Width/32
		S := F * h * w
		L := ref[fmt.Sprintf("s%d_audio_noise", k)].Dim(1)
		o.Latents, o.KeyframeNoise = unpackNoise(fmt.Sprintf("s%d_noise", k), h, w)
		o.AudioLatents = audioNoise(fmt.Sprintf("s%d_audio_noise", k), L)
		o.PromptIDs, o.Frames, o.FPS, o.MaxSequenceLength, o.Keyframes = ids, meta.Frames, 24, 1024, kfs
		o.Sigmas, o.NoShift, o.Guidance, o.Modality, o.SkipVideoDecode = sigmas, true, 1, 1, true
		o.teach = &ltx2Teach{before: func(i int, x, ax []float32) error {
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
		}}
		o.OnStep = func(i int, v, a *tensor.Tensor) {
			gv, err := hostF32(v)
			if err != nil {
				t.Fatal(err)
			}
			want := get(fmt.Sprintf("s%d_step%d", k, i))[:S*C]
			var prev []float32
			if i > 0 {
				prev = get(fmt.Sprintf("s%d_step%d", k, i-1))[:S*C]
			}
			r, rs := rel(gv, want, prev)
			worst = max(worst, r)
			if prev != nil {
				t.Logf("stage %d step %d (teacher-forced): %.3g %% of the latents, %.3g %% of the step's change", k+1, i, 100*r, 100*rs)
			} else {
				t.Logf("stage %d step %d: %.3g %% of the latents", k+1, i, 100*r)
			}
		}
		res, err := p.Generate(o)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	o := LTX2Options{Width: meta.Width / 2, Height: meta.Height / 2, Seed: uint64(meta.Seed)}
	run(0, o, LTX2DistilledSigmas)
	s0, err := tensor.New(get("s0_latents"), ref["s0_latents"].Shape().Dims(), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	upl, err := p.Upsample(s0, LTX2UpsampleOptions{})
	if err != nil {
		t.Fatal(err)
	}
	gu, err := hostF32(upl)
	if err != nil {
		t.Fatal(err)
	}
	ru, _ := rel(gu, get("upsampled"), nil)
	t.Logf("upsampler on diffusers' stage-1 latents: %.3g %%", 100*ru)
	o2 := LTX2Options{Width: meta.Width, Height: meta.Height, Seed: uint64(meta.Seed) + 1, NoiseScale: LTX2Stage2Sigmas[0]}
	if o2.InitLatents, err = tensor.New(get("upsampled"), ref["upsampled"].Shape().Dims(), device.CPU()); err != nil {
		t.Fatal(err)
	}
	if o2.InitAudioLatents, err = tensor.New(get("s0_audio"), ref["s0_audio"].Shape().Dims(), device.CPU()); err != nil {
		t.Fatal(err)
	}
	run(1, o2, LTX2Stage2Sigmas)
	t.Logf("worst teacher-forced step: %.3g %% of the latents (diffusers generated in %.1f s)", 100*worst, meta.GenerateS)
	if worst > 0.05 {
		t.Errorf("a teacher-forced step is %.3g %% from diffusers' (bar 5 %%)", 100*worst)
	}
}
