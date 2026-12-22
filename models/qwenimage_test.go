package models

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// TestQwenImageTinyMatchesReference checks the Qwen-Image transformer (FLUX
// blocks under renamed weights, Qwen's RoPE positions and text norm, and
// zero_cond_t) against diffusers on a two-image call
// (scripts/verify/ref_qwenimage_tiny.py).
func TestQwenImageTinyMatchesReference(t *testing.T) {
	var ref struct {
		Shapes [][3]int  `json:"shapes"`
		ImageF []float32 `json:"image"`
		TextF  []float32 `json:"text"`
		L      int       `json:"text_len"`
		T      float32   `json:"timestep"`
		VF     []float32 `json:"v"`
		VZeroF []float32 `json:"v_zero_cond"`
	}
	b, err := os.ReadFile("testdata/qwenimage-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &ref); err != nil {
		t.Fatal(err)
	}
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			q, err := LoadQwenImageTransformer("testdata/qwenimage-tiny", dev, FluxTransformerLoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			S := len(ref.ImageF) / 16
			x, err := tensor.New(ref.ImageF, []int{1, S, 16}, dev)
			if err != nil {
				t.Fatal(err)
			}
			txt, err := tensor.New(ref.TextF, []int{1, ref.L, 24}, dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, zero := range []bool{false, true} {
				q.Cfg.ZeroCondT = zero
				v, err := q.Forward(QwenImageInputs{Image: x, Shapes: ref.Shapes, Text: txt, Timestep: ref.T})
				if err != nil {
					t.Fatal(err)
				}
				cpu, err := v.To(device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				got := tensor.MustSlice[float32](cpu)
				want := ref.VF
				if zero {
					want = ref.VZeroF
				}
				if len(got) != len(want) {
					t.Fatalf("zero_cond_t %v: %d values, want %d", zero, len(got), len(want))
				}
				worst, scale := 0.0, 0.0
				for i := range got {
					worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
					scale = math.Max(scale, math.Abs(float64(want[i])))
				}
				t.Logf("zero_cond_t %v: max |diff| %.2g of values up to %.3g", zero, worst, scale)
				if worst > 1e-5*scale { // F32 through two blocks of random weights
					t.Errorf("zero_cond_t %v: max |diff| %g, values up to %g", zero, worst, scale)
				}
			}
		})
	}
}
