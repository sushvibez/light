package diffusion

import (
	"encoding/json"
	"image"
	"os"
	"testing"

	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/tensor"
)

// The tiny LTX-2.5 pipeline with video conditions through the two-stage
// recipe (scripts/verify/ref_ltx25_conditions.py) against diffusers'
// LTX2ConditionPipeline → LTX2LatentUpsamplePipeline →
// LTX2ConditionPipeline(latents=..., noise_scale=...) with the noise it
// drew: a 5-frame video at latent frame 0 (strength 0.8), a 7-frame video
// at latent frame 2 (trimmed to 5, appended, strength 0.7) and an image at
// the last latent frame, all resized to cover each stage's size and
// centre-cropped; the first stage's latents (Generate at half size) and
// the refined ones (GenerateTwoStage), on the CPU and WebGPU.
func TestLTX25ConditionsTwoStageTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	const fix = "testdata/ltx25-conditions.json"
	raw, err := os.ReadFile(fix)
	if err != nil {
		t.Skip(fix + ": run scripts/verify/ref_ltx25_conditions.py")
	}
	var ref struct {
		IDs, Neg      []int64
		L, Steps      int
		Height, Width int
		FPS           float64
		MotionSpeed   float64 `json:"motion_speed"`
		Frames        int
		AudioFrames   int       `json:"audio_frames"`
		Stage2Sigmas  []float32 `json:"stage2_sigmas"`
		SrcH          int       `json:"src_height"`
		SrcW          int       `json:"src_width"`
		Conditions    []struct {
			Index    int
			Strength float32
			Frames   int
		}
		Noise1         []float32 `json:"noise1"`
		KeyframeNoise1 []float32 `json:"keyframe_noise1"`
		AudioNoise1    []float32 `json:"audio_noise1"`
		Noise2         []float32 `json:"noise2"`
		KeyframeNoise2 []float32 `json:"keyframe_noise2"`
		AudioNoise2    []float32 `json:"audio_noise2"`
		Stage1         ltx2Arr   `json:"stage1"`
		Stage1Audio    ltx2Arr   `json:"stage1_audio"`
		Latents        ltx2Arr   `json:"latents"`
		AudioLatents   ltx2Arr   `json:"audio_latents"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	var kfs []LTX2Keyframe
	for k, c := range ref.Conditions {
		var frames []image.Image
		for f := range c.Frames { // the reference's frames(): drawn patterns
			img := image.NewRGBA(image.Rect(0, 0, ref.SrcW, ref.SrcH))
			for y := range ref.SrcH {
				for x := range ref.SrcW {
					for ch := range 3 {
						v := x*(7+ch) + y*(13-2*ch) + f*(11+5*ch) + ((x*y+3*k)%7)*9 + 40*k
						img.Pix[(y*ref.SrcW+x)*4+ch] = uint8(v % 256)
					}
					img.Pix[(y*ref.SrcW+x)*4+3] = 255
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
	dir := ltx25Pipe(t)
	up := testfix.Path("testdata/ltx2-tiny-pipe/latent_upsampler")
	F := (ref.Frames-1)/4 + 1
	const KF = 3 // appended latent frames
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(dir, dev, LTX2LoadOptions{Upsampler: up})
			if err != nil {
				t.Fatal(err)
			}
			mk := func(v []float32, shape ...int) *tensor.Tensor {
				x, err := tensor.New(v, shape, dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			h1, w1 := ref.Height/16, ref.Width/16
			h2, w2 := ref.Height/8, ref.Width/8
			o := LTX2Options{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width, Height: ref.Height,
				Frames: ref.Frames, FPS: ref.FPS, MotionSpeed: ref.MotionSpeed, Steps: ref.Steps,
				MaxSequenceLength: ref.L, Keyframes: kfs, SkipVideoDecode: true, Guidance: 3, AudioGuidance: 7,
				STG: 1, AudioSTG: 1, STGBlocks: []int{1}, Modality: 3, AudioModality: 3, Rescale: 0.7, AudioRescale: 0.7,
				Latents:       mk(ref.Noise1, 1, 8, F, h1, w1),
				KeyframeNoise: mk(ref.KeyframeNoise1, 1, KF*h1*w1, 8),
				AudioLatents:  mk(ref.AudioNoise1, 1, 4, ref.AudioFrames, 4)}
			check := func(name string, got *tensor.Tensor, want ltx2Arr) {
				t.Helper()
				if got.Shape().NumElements() != len(want.Data) {
					t.Fatalf("%s: %v, want %v", name, got.Shape(), want.Shape)
				}
				if md := ltx2MaxDiff(t, got, want.Data); md > 1e-4 {
					t.Errorf("%s differ by %.3g", name, md)
				} else {
					t.Logf("%s: max diff %.3g", name, md)
				}
			}
			o1 := o
			o1.Width, o1.Height = ref.Width/2, ref.Height/2
			r1, err := p.Generate(o1)
			if err != nil {
				t.Fatal(err)
			}
			check("stage 1 latents", r1.Latents, ref.Stage1)
			check("stage 1 audio latents", r1.AudioLatents, ref.Stage1Audio)
			res, err := p.GenerateTwoStage(o, LTX2TwoStage{Sigmas: ref.Stage2Sigmas,
				Noise:         mk(ref.Noise2, 1, 8, F, h2, w2),
				KeyframeNoise: mk(ref.KeyframeNoise2, 1, KF*h2*w2, 8),
				AudioNoise:    mk(ref.AudioNoise2, 1, 4, ref.AudioFrames, 4)})
			if err != nil {
				t.Fatal(err)
			}
			check("refined latents", res.Latents, ref.Latents)
			check("refined audio latents", res.AudioLatents, ref.AudioLatents)
		})
	}
}
