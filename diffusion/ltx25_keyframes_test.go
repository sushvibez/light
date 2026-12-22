package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"os"
	"testing"

	"github.com/sushvibez/light/tensor"
)

// The tiny LTX-2.5 pipeline with keyframes (scripts/verify/
// ref_ltx25_keyframes.py) against diffusers' LTX2ConditionPipeline with
// the noise it drew: a keyframe at the last latent frame (strength 1) and
// one at latent frame 2 (strength 0.6), appended as extra tokens with
// their own positions and per-token timesteps, x0 blended by strength,
// motion_speed 0.5, CFG / STG / modality guidance with rescaling; the
// denoised latents on the CPU and WebGPU.
func TestLTX25KeyframesTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/ltx25-keyframes.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs, Neg      []int64
		L, Steps      int
		Height, Width int
		FPS           float64
		MotionSpeed   float64 `json:"motion_speed"`
		Frames        int
		AudioFrames   int `json:"audio_frames"`
		Keyframes     []struct {
			Index    int
			Strength float32
			RGB      []int `json:"rgb"` // (H, W, 3); []uint8 would want base64
		}
		Noise         []float32 `json:"noise"`
		KeyframeNoise []float32 `json:"keyframe_noise"`
		AudioNoise    []float32 `json:"audio_noise"`
		Latents       ltx2Arr   `json:"latents"`
		AudioLatents  ltx2Arr   `json:"audio_latents"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	var kfs []LTX2Keyframe
	for _, k := range ref.Keyframes {
		img := image.NewRGBA(image.Rect(0, 0, ref.Width, ref.Height))
		for i := range ref.Width * ref.Height {
			for c := range 3 {
				img.Pix[i*4+c] = uint8(k.RGB[i*3+c])
			}
			img.Pix[i*4+3] = 255
		}
		kfs = append(kfs, LTX2Keyframe{Image: img, Index: k.Index, Strength: k.Strength})
	}
	dir := ltx25Pipe(t)
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadLTX2(dir, dev, LTX2LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			F, h, w := (ref.Frames-1)/4+1, ref.Height/8, ref.Width/8
			lat, err := tensor.New(ref.Noise, []int{1, 8, F, h, w}, dev)
			if err != nil {
				t.Fatal(err)
			}
			kn, err := tensor.New(ref.KeyframeNoise, []int{1, len(kfs) * h * w, 8}, dev)
			if err != nil {
				t.Fatal(err)
			}
			alat, err := tensor.New(ref.AudioNoise, []int{1, 4, ref.AudioFrames, 4}, dev)
			if err != nil {
				t.Fatal(err)
			}
			res, err := p.Generate(LTX2Options{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width,
				Height: ref.Height, Frames: ref.Frames, FPS: ref.FPS, MotionSpeed: ref.MotionSpeed, Steps: ref.Steps,
				MaxSequenceLength: ref.L, Latents: lat, AudioLatents: alat, Keyframes: kfs, KeyframeNoise: kn,
				SkipVideoDecode: true, Guidance: 3, AudioGuidance: 7, STG: 1, AudioSTG: 1, STGBlocks: []int{1},
				Modality: 3, AudioModality: 3, Rescale: 0.7, AudioRescale: 0.7})
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				name string
				got  *tensor.Tensor
				want ltx2Arr
			}{{"latents", res.Latents, ref.Latents}, {"audio latents", res.AudioLatents, ref.AudioLatents}} {
				if c.got.Shape().NumElements() != len(c.want.Data) {
					t.Fatalf("%s: %v, want %v", c.name, c.got.Shape(), c.want.Shape)
				}
				if md := ltx2MaxDiff(t, c.got, c.want.Data); md > 1e-4 {
					t.Errorf("%s differ by %.3g", c.name, md)
				} else {
					t.Logf("%s: max diff %.3g", c.name, md)
				}
			}
		})
	}
}
