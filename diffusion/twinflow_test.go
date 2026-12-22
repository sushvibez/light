package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestTwinFlowTinyMatchesReference replays scripts/verify/ref_twinflow_tiny.py
// (TwinFlow's own QwenImage wrapper and UnifiedSampler, F32 on the CPU): the
// prompt ids and states, the schedule, the first step's x̂ and the final
// image, at the repo's 2-step and 4-step configs.
func TestTwinFlowTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/twinflow-tiny")
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]struct {
		Prompt string    `json:"prompt"`
		Width  int       `json:"width"`
		Height int       `json:"height"`
		Steps  int       `json:"steps"`
		Gap    []float64 `json:"gap"`
		IDs    []int64   `json:"ids"`
		Times  []float64 `json:"times"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(dir + "/ref.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.Load(f, device.CPU())
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("Qwen/Qwen-Image-Edit-2509", "main", "processor/tokenizer.json")
	if err != nil {
		t.Skipf("tokenizer: %v", err)
	}
	slice := func(x *tensor.Tensor) []float32 {
		x, _ = x.To(device.CPU())
		if x.DType() != dtype.F32 {
			x, _ = ops.Cast(x, dtype.F32)
		}
		c, _ := x.Contiguous()
		return tensor.MustSlice[float32](c)
	}
	near := func(t *testing.T, what string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
		}
		var worst, top float64
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
			top = math.Max(top, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max |diff| %.2g of values up to %.3g", what, worst, top)
		if worst > tol {
			t.Errorf("%s: max |diff| %g over %g", what, worst, tol)
		}
	}
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadTwinFlowQwenImage(dir+"/model", dev, TwinFlowLoadOptions{TokenizerJSON: tj})
			if err != nil {
				t.Fatal(err)
			}
			for name, c := range cases {
				t.Run(name, func(t *testing.T) {
					if ids := p.PromptIDs(c.Prompt); !slices.Equal(ids, c.IDs) {
						t.Fatalf("ids:\n got %v\nwant %v", ids, c.IDs)
					}
					times := TwinFlowTimes(c.Steps, [2]float64{c.Gap[0], c.Gap[1]})
					for i, want := range c.Times {
						if math.Abs(float64(float32(times[i]))-want) > 1e-6 {
							t.Fatalf("time %d: %v, want %v", i, times[i], want)
						}
					}
					pack := func(k string) *tensor.Tensor {
						x, ok := ref[k]
						if !ok {
							t.Fatalf("no %s", k)
						}
						if x, err = x.To(dev); err != nil {
							t.Fatal(err)
						}
						if x, err = packLatents(x); err != nil {
							t.Fatal(err)
						}
						return x
					}
					noise := pack(name + ".noise")
					var xhat0 []float32
					res, err := p.Generate(TwinFlowOptions{Prompt: c.Prompt, Width: c.Width, Height: c.Height, Steps: c.Steps,
						Gap: [2]float64{c.Gap[0], c.Gap[1]}, Latents: noise,
						Draws: func(i int) (*tensor.Tensor, error) { return pack(fmt.Sprintf("%s.draw%d", name, i)), nil },
						OnStep: func(i int, _ float32, xhat *tensor.Tensor) {
							if i == 0 {
								xhat0 = slice(xhat)
							}
						}})
					if err != nil {
						t.Fatal(err)
					}
					near(t, "prompt states", slice(res.Embeds), slice(ref[name+".embeds"]), 1e-5)
					// x̂ at step 0 from the reference's model output: noise − t·F.
					out0 := pack(name + ".out0")
					want, err := twinFlowMix(noise, 1, out0, -float64(float32(c.Times[0])))
					if err != nil {
						t.Fatal(err)
					}
					near(t, "step 0 x-hat", xhat0, slice(want), 1e-4)
					near(t, "image", slice(res.Image), slice(ref[name+".image"]), 2e-4)
				})
			}
		})
	}
}
