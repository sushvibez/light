package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/tensor"
)

// A tiny WanPipeline (scripts/verify/ref_wan_pipe.py: tiny UMT5, Wan DiT
// and Wan2.1 VAE, flow UniPC at shift 3) against diffusers: 4 steps of
// guidance-5 text-to-video at 64 x 64 x 9 frames from fixed prompt ids;
// the denoised latents and the decoded video, on the CPU and WebGPU; the
// clip also goes through the video writer.
func TestWanPipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/wan-tiny-pipe.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs, Neg                        []int64
		L, Steps, Frames, Height, Width int
		Guidance                        float32
		Init, Latents, Video            []float32
		VideoShape                      []int `json:"video_shape"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	maxDiff := func(got *tensor.Tensor, want []float32) float64 {
		c, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		g := tensor.MustSlice[float32](c)
		if len(g) != len(want) {
			t.Fatalf("%d values, want %d", len(g), len(want))
		}
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(g[i]-want[i])))
		}
		return md
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadWan(testfix.Path("testdata/wan-tiny-pipe"), dev, WanLoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			init, _ := tensor.New(ref.Init, []int{1, 4, 3, 8, 8}, dev)
			res, err := p.Generate(WanOptions{PromptIDs: ref.IDs, NegativeIDs: ref.Neg, Width: ref.Width, Height: ref.Height,
				Frames: ref.Frames, Steps: ref.Steps, Guidance: ref.Guidance, MaxSequenceLength: ref.L, Latents: init})
			if err != nil {
				t.Fatal(err)
			}
			if md := maxDiff(res.Latents, ref.Latents); md > 1e-4 {
				t.Errorf("latents differ by %.3g", md)
			} else {
				t.Logf("latents: max diff %.3g over %d values", md, len(ref.Latents))
			}
			if !slices.Equal(res.Video.Shape().Dims(), ref.VideoShape) {
				t.Fatalf("video %v, want %v", res.Video.Shape(), ref.VideoShape)
			}
			if md := maxDiff(res.Video, ref.Video); md > 1e-4 {
				t.Errorf("video differs by %.3g", md)
			} else {
				t.Logf("video: max diff %.3g over %d values", md, len(ref.Video))
			}
			out := filepath.Join(testtmp.Dir(t), "wan.gif")
			if err := SaveWanVideo(out, res.Video, 16); err != nil {
				t.Fatal(err)
			}
			if st, err := os.Stat(out); err != nil || st.Size() == 0 {
				t.Fatalf("video file: %v", err)
			}
		})
	}
}
