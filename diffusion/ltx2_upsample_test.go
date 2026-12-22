package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

type ltx2Arr struct {
	Shape []int     `json:"shape"`
	Data  []float32 `json:"data"`
}

type ltx2Stage2Ref struct {
	Noise        ltx2Arr `json:"noise"`
	AudioNoise   ltx2Arr `json:"audio_noise"`
	Latents      ltx2Arr `json:"latents"`
	AudioLatents ltx2Arr `json:"audio_latents"`
	Video        ltx2Arr `json:"video"`
	Wav          ltx2Arr `json:"wav"`
}

type ltx2TwoStageRef struct {
	Stage1      ltx2Arr        `json:"stage1"`
	Stage1Audio ltx2Arr        `json:"stage1_audio"`
	Upsampled   ltx2Arr        `json:"upsampled"`
	Guided      *ltx2Stage2Ref `json:"guided"`
	Plain       *ltx2Stage2Ref `json:"plain"`
}

type ltx2UpsampleRef struct {
	IDs, Neg                        []int64
	L, Steps, Frames, Height, Width int
	FPS                             float64
	Noise                           []float32 `json:"noise"`
	AudioNoise                      []float32 `json:"audio_noise"`
	AudioFrames                     int       `json:"audio_frames"`
	UpIn                            ltx2Arr   `json:"up_in"`
	Up2                             ltx2Arr   `json:"up2"`
	Up15                            ltx2Arr   `json:"up15"`
	UpAdaIN                         ltx2Arr   `json:"up_adain"`
	T2V                             ltx2TwoStageRef
	I2V                             ltx2TwoStageRef
}

func (a ltx2Arr) tensor(t *testing.T, dev device.Device) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(append([]float32(nil), a.Data...), a.Shape, dev)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// LTX-2's latent upsampler and two-stage recipe against diffusers
// (scripts/verify/ref_ltx2_upsample.py on the tiny pipeline): the 2x and
// 1.5x LTX2LatentUpsamplerModel forwards, LTX2LatentUpsamplePipeline's
// AdaIN + tone mapping, then text-to-video at 32 x 32 → upsampled latents
// → a 3-step refinement at 64 x 64 (STAGE_2_DISTILLED_SIGMA_VALUES,
// unshifted, re-noised to the first sigma), with stage 1's guidance and
// without, and the same through image-to-video: every stage's latents,
// the video and the waveform, on the CPU and WebGPU.
func TestLTX2TwoStageTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/ltx2-tiny-upsample.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref ltx2UpsampleRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	check := func(t *testing.T, name string, got *tensor.Tensor, want ltx2Arr, tol float64) {
		t.Helper()
		if !slices.Equal(got.Shape().Dims(), want.Shape) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape)
		}
		if md := ltx2MaxDiff(t, got, want.Data); md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		} else {
			t.Logf("%s: max diff %.3g over %d values", name, md, len(want.Data))
		}
	}
	fimg, err := os.Open("testdata/ltx2-tiny-image.png")
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(fimg)
	fimg.Close()
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(testfix.Path("testdata/ltx2-tiny-pipe"), dev, LTX2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			// The modules.
			up, err := p.Upsample(ref.UpIn.tensor(t, dev), LTX2UpsampleOptions{})
			if err != nil {
				t.Fatal(err)
			}
			check(t, "upsampler x2", up, ref.Up2, 1e-5)
			u15, err := models.LoadLTX2LatentUpsampler(testfix.Path("testdata/ltx2-tiny-upsampler-x1.5"), dev)
			if err != nil {
				t.Fatal(err)
			}
			y15, err := u15.Forward(ref.UpIn.tensor(t, dev))
			if err != nil {
				t.Fatal(err)
			}
			check(t, "upsampler x1.5", y15, ref.Up15, 1e-5)
			ua, err := p.Upsample(ref.UpIn.tensor(t, dev), LTX2UpsampleOptions{AdaIN: 0.7, ToneMap: 0.4})
			if err != nil {
				t.Fatal(err)
			}
			check(t, "upsample + AdaIN + tone map", ua, ref.UpAdaIN, 1e-5)
			// Two stages.
			F := (ref.Frames-1)/4 + 1
			base := LTX2Options{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width, Height: ref.Height,
				Frames: ref.Frames, FPS: ref.FPS, Steps: ref.Steps, MaxSequenceLength: ref.L, DecodeAudio: true,
				Guidance: 3, AudioGuidance: 7, Modality: 3, Rescale: 0.7}
			noise := func() (*tensor.Tensor, *tensor.Tensor) {
				v, _ := tensor.New(append([]float32(nil), ref.Noise...), []int{1, 8, F, ref.Height / 16, ref.Width / 16}, dev)
				a, _ := tensor.New(append([]float32(nil), ref.AudioNoise...), []int{1, 4, ref.AudioFrames, 4}, dev)
				return v, a
			}
			run := func(name string, r ltx2TwoStageRef, s2 *ltx2Stage2Ref, guide bool, img image.Image) {
				t.Helper()
				o := base
				o.Latents, o.AudioLatents = noise()
				o.Image = img
				res, err := p.GenerateTwoStage(o, LTX2TwoStage{Guide: guide, Noise: s2.Noise.tensor(t, dev),
					AudioNoise: s2.AudioNoise.tensor(t, dev)})
				if err != nil {
					t.Fatal(err)
				}
				check(t, name+" latents", res.Latents, s2.Latents, 1e-4)
				check(t, name+" audio latents", res.AudioLatents, s2.AudioLatents, 1e-4)
				check(t, name+" video", res.Video, s2.Video, 1e-4)
				check(t, name+" waveform", res.Audio, s2.Wav, 1e-4)
			}
			// Stage 1 and the upsampled latents on their own.
			o := base
			o.Width, o.Height, o.SkipVideoDecode, o.DecodeAudio = ref.Width/2, ref.Height/2, true, false
			o.Latents, o.AudioLatents = noise()
			r1, err := p.Generate(o)
			if err != nil {
				t.Fatal(err)
			}
			check(t, "stage 1 latents", r1.Latents, ref.T2V.Stage1, 1e-4)
			check(t, "stage 1 audio latents", r1.AudioLatents, ref.T2V.Stage1Audio, 1e-4)
			u, err := p.Upsample(r1.Latents, LTX2UpsampleOptions{})
			if err != nil {
				t.Fatal(err)
			}
			check(t, "upsampled latents", u, ref.T2V.Upsampled, 1e-4)
			run("t2v guided", ref.T2V, ref.T2V.Guided, true, nil)
			run("t2v plain", ref.T2V, ref.T2V.Plain, false, nil)
			run("i2v plain", ref.I2V, ref.I2V.Plain, false, img)
		})
	}
}

type ltx2TemporalRef struct {
	Width, Height, Frames int
	FPS                   float64
	Noise                 ltx2Arr       `json:"noise"`
	AudioNoise            ltx2Arr       `json:"audio_noise"`
	UpOut                 ltx2Arr       `json:"up_out"`
	Stage1                ltx2Arr       `json:"stage1"`
	Stage1Audio           ltx2Arr       `json:"stage1_audio"`
	Upsampled             ltx2Arr       `json:"upsampled"`
	Plain                 ltx2Stage2Ref `json:"plain"`
}

// LTX-2's temporal latent upsampler and the temporal two-stage recipe
// against diffusers (scripts/verify/ref_ltx2_upsample.py's third
// argument): the temporal LTX2LatentUpsamplerModel's forward (F → 2F − 1
// latent frames), then text-to-video at 64 x 32, 5 frames, 12 fps (CFG,
// modality guidance) → the temporal upsampler → an unguided 3-step
// refinement at 9 frames, 24 fps: every stage's latents, the video and the
// waveform, on the CPU and WebGPU.
func TestLTX2TemporalTwoStageTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	var ref ltx2TemporalRef
	var base ltx2UpsampleRef
	for _, f := range []struct {
		path string
		dst  any
	}{{testfix.Path("testdata/ltx2-upsample-tiny/temporal.json"), &ref}, {testfix.Path("testdata/ltx2-tiny-upsample.json"), &base}} {
		raw, err := os.ReadFile(f.path)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, f.dst); err != nil {
			t.Fatal(err)
		}
	}
	check := func(t *testing.T, name string, got *tensor.Tensor, want ltx2Arr, tol float64) {
		t.Helper()
		if !slices.Equal(got.Shape().Dims(), want.Shape) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape)
		}
		if md := ltx2MaxDiff(t, got, want.Data); md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		} else {
			t.Logf("%s: max diff %.3g over %d values", name, md, len(want.Data))
		}
	}
	var upDir = testfix.Path("testdata/ltx2-upsample-tiny/temporal_upsampler")
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			u, err := models.LoadLTX2LatentUpsampler(upDir, dev)
			if err != nil {
				t.Fatal(err)
			}
			if !u.Temporal() {
				t.Fatal("not a temporal upsampler")
			}
			y, err := u.Forward(base.UpIn.tensor(t, dev))
			if err != nil {
				t.Fatal(err)
			}
			check(t, "temporal upsampler", y, ref.UpOut, 1e-5)
			p, err := LoadLTX2(testfix.Path("testdata/ltx2-tiny-pipe"), dev, LTX2LoadOptions{TemporalUpsampler: upDir})
			if err != nil {
				t.Fatal(err)
			}
			o := LTX2Options{PromptIDs: base.IDs, NegativeIDs: base.Neg, Width: ref.Width, Height: ref.Height,
				Frames: ref.Frames, FPS: ref.FPS, Steps: base.Steps, MaxSequenceLength: base.L, DecodeAudio: true,
				Guidance: 3, AudioGuidance: 7, Modality: 3, Rescale: 0.7}
			// Stage 1 and the upsampled latents on their own.
			o1 := o
			o1.Frames, o1.FPS, o1.SkipVideoDecode, o1.DecodeAudio = (ref.Frames-1)/2+1, ref.FPS/2, true, false
			o1.Latents, o1.AudioLatents = ref.Noise.tensor(t, dev), ref.AudioNoise.tensor(t, dev)
			r1, err := p.Generate(o1)
			if err != nil {
				t.Fatal(err)
			}
			check(t, "stage 1 latents", r1.Latents, ref.Stage1, 1e-4)
			check(t, "stage 1 audio latents", r1.AudioLatents, ref.Stage1Audio, 1e-4)
			up, err := p.UpsampleTemporal(r1.Latents, LTX2UpsampleOptions{})
			if err != nil {
				t.Fatal(err)
			}
			check(t, "upsampled latents", up, ref.Upsampled, 1e-4)
			// The whole recipe.
			o.Latents, o.AudioLatents = ref.Noise.tensor(t, dev), ref.AudioNoise.tensor(t, dev)
			res, err := p.GenerateTwoStage(o, LTX2TwoStage{Temporal: true, Noise: ref.Plain.Noise.tensor(t, dev),
				AudioNoise: ref.Plain.AudioNoise.tensor(t, dev)})
			if err != nil {
				t.Fatal(err)
			}
			check(t, "stage 2 latents", res.Latents, ref.Plain.Latents, 1e-4)
			check(t, "stage 2 audio latents", res.AudioLatents, ref.Plain.AudioLatents, 1e-4)
			check(t, "video", res.Video, ref.Plain.Video, 1e-4)
			check(t, "waveform", res.Audio, ref.Plain.Wav, 1e-4)
		})
	}
}
