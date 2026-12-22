package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// loopmapClose reports the largest difference between got and want
// relative to max(1, max |want|) and fails above tol.
func loopmapClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: %d values, want %d", name, len(got), len(want))
		return
	}
	md, mw := 0.0, 1.0
	for i := range got {
		md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		mw = math.Max(mw, math.Abs(float64(want[i])))
	}
	t.Logf("%s: max diff %.3g (scale %.3g)", name, md, mw)
	if md/mw > tol || math.IsNaN(md) {
		t.Errorf("%s differs by %.3g (scale %.3g)", name, md, mw)
	}
}

func loopmapHost(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](h)
}

// TestLoopMapTinyMatchesReference runs a tiny random LoopMap against
// LoopMap's own classes (scripts/verify/ref_loopmap.py) on CPU and WebGPU:
// x_0 from the encoder, then three refinement passes (latent state,
// stopping signal, pose encodings and depth of each), the loop with a
// cutoff that never fires and with one that stops at pass 2, and the
// cameras and world points decoded from the last pass.
func TestLoopMapTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/loopmap-tiny/")
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Frames, Height, Width, Passes int
		Signals                       []float64
		EarlyCutoff                   float64 `json:"early_cutoff"`
		EarlyStop                     int     `json:"early_stop"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	want := func(name string) []float32 { return tensor.MustSlice[float32](ref[name]) }
	H, W := meta.Height, meta.Width

	t.Run("geometry", func(t *testing.T) {
		c2w, K := LoopMapCameras(want("pose3"), H, W, true)
		var gc, gk []float32
		for f := range c2w {
			for _, v := range c2w[f] {
				gc = append(gc, float32(v))
			}
			for _, v := range K[f] {
				gk = append(gk, float32(v))
			}
		}
		loopmapClose(t, "camera_to_world", gc, want("camera_to_world"), 1e-5)
		loopmapClose(t, "intrinsics", gk, want("intrinsics"), 1e-5)
		loopmapClose(t, "points", LoopMapPoints(c2w, K, want("depth3"), H, W), want("points"), 1e-5)
	})

	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadLoopMap(dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			images, err := ref["images"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			x0, err := m.Encode(images)
			if err != nil {
				t.Fatal(err)
			}
			loopmapClose(t, "x0", loopmapHost(t, x0), want("x0"), 1e-4)
			P := m.Cfg.PatchSize
			var latent *tensor.Tensor
			for k := 1; k <= meta.Passes; k++ {
				cached, next, err := m.Refine(x0, latent, H/P, W/P)
				if err != nil {
					t.Fatal(err)
				}
				loopmapClose(t, fmt.Sprintf("latent%d", k), loopmapHost(t, next), want(fmt.Sprintf("latent%d", k)), 1e-4)
				if latent != nil {
					s, err := loopmapSignal(latent, next, 1+m.Cfg.NumRegisterTokens)
					if err != nil {
						t.Fatal(err)
					}
					w := meta.Signals[k-2]
					t.Logf("signal %d: %.6g, want %.6g", k, s, w)
					if math.Abs(s-w) > 1e-4*math.Abs(w) {
						t.Errorf("signal %d: %.6g, want %.6g", k, s, w)
					}
				}
				pose, depth, err := m.Decode(cached, H, W)
				if err != nil {
					t.Fatal(err)
				}
				loopmapClose(t, fmt.Sprintf("pose%d", k), pose, want(fmt.Sprintf("pose%d", k)), 1e-4)
				loopmapClose(t, fmt.Sprintf("depth%d", k), loopmapHost(t, depth), want(fmt.Sprintf("depth%d", k)), 1e-4)
				latent = next
			}

			// The loop: every pass, then a cutoff that fires at pass 2.
			steps := 0
			full, err := m.Run(images, LoopMapOptions{MaxSteps: meta.Passes, Decode: []int{1, 2, 3},
				OnStep: func(int, float64) { steps++ }})
			if err != nil {
				t.Fatal(err)
			}
			if full.Steps != meta.Passes || steps != meta.Passes || full.Stopped || full.StopStep != meta.Passes || len(full.Signals) != meta.Passes-1 {
				t.Errorf("full loop: steps %d (%d seen), stopped %v at %d, %d signals", full.Steps, steps, full.Stopped, full.StopStep, len(full.Signals))
			}
			if len(full.Decoded) != 3 {
				t.Errorf("full loop: %d decoded passes", len(full.Decoded))
			}
			loopmapClose(t, "loop pose", full.Pose, want("pose3"), 1e-4)
			loopmapClose(t, "loop depth", full.Depth, want("depth3"), 1e-4)
			loopmapClose(t, "loop pass 1 pose", full.Decoded[1].Pose, want("pose1"), 1e-4)
			early, err := m.Run(images, LoopMapOptions{MaxSteps: meta.Passes, Cutoff: meta.EarlyCutoff})
			if err != nil {
				t.Fatal(err)
			}
			if !early.Stopped || early.StopStep != meta.EarlyStop || early.Steps != meta.EarlyStop {
				t.Errorf("early loop: stopped %v at %d after %d passes, want pass %d", early.Stopped, early.StopStep, early.Steps, meta.EarlyStop)
			}
			loopmapClose(t, "early pose", early.Pose, want("pose2"), 1e-4)
			loopmapClose(t, "early depth", early.Depth, want("depth2"), 1e-4)
		})
	}
}

func TestLoopMapInferenceSize(t *testing.T) {
	for _, c := range []struct{ h, w, wh, ww int }{
		{1080, 1920, 288, 512}, {3000, 4000, 384, 512}, {512, 512, 512, 512}, {100, 2000, 32, 512},
	} {
		if h, w := LoopMapInferenceSize(c.h, c.w, 512, 16); h != c.wh || w != c.ww {
			t.Errorf("%dx%d: %dx%d, want %dx%d", c.h, c.w, h, w, c.wh, c.ww)
		}
	}
}
