package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestTwinFlowRealMatchesReference replays scripts/colab/twinflow_check.py
// (TwinFlow's own code on the real checkpoint, BF16 weights widened to F32)
// with Light on CUDA (BF16 storage, F32 arithmetic): LIGHT_TWINFLOW_MODEL is
// the pipeline folder, LIGHT_TWINFLOW_REF the script's output folder.
func TestTwinFlowRealMatchesReference(t *testing.T) {
	modelDir, refDir := os.Getenv("LIGHT_TWINFLOW_MODEL"), os.Getenv("LIGHT_TWINFLOW_REF")
	if modelDir == "" || refDir == "" {
		t.Skip("set LIGHT_TWINFLOW_MODEL and LIGHT_TWINFLOW_REF")
	}
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Prompt string    `json:"prompt"`
		Width  int       `json:"width"`
		Height int       `json:"height"`
		Steps  int       `json:"steps"`
		Gap    []float64 `json:"gap"`
		IDs    []int64   `json:"ids"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(refDir, "ref.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.Load(f, device.CPU())
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	p, err := LoadTwinFlowQwenImage(modelDir, dev, TwinFlowLoadOptions{Storage16: true})
	if err != nil {
		t.Fatal(err)
	}
	if ids := p.PromptIDs(c.Prompt); !slices.Equal(ids, c.IDs) {
		t.Fatalf("ids:\n got %v\nwant %v", ids, c.IDs)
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
	slice := func(x *tensor.Tensor) []float32 {
		x, _ = x.To(device.CPU())
		if x.DType() != dtype.F32 {
			x, _ = ops.Cast(x, dtype.F32)
		}
		x, _ = x.Contiguous()
		return tensor.MustSlice[float32](x)
	}
	noise := pack("noise")
	var xhat0 []float32
	res, err := p.Generate(TwinFlowOptions{Prompt: c.Prompt, Width: c.Width, Height: c.Height, Steps: c.Steps,
		Gap: [2]float64{c.Gap[0], c.Gap[1]}, Latents: noise,
		Draws: func(i int) (*tensor.Tensor, error) { return pack(fmt.Sprintf("draw%d", i)), nil },
		OnStep: func(i int, _ float32, xhat *tensor.Tensor) {
			if i == 0 {
				xhat0 = slice(xhat)
			}
		}})
	if err != nil {
		t.Fatal(err)
	}
	want0, err := twinFlowMix(noise, 1, pack("out0"), -float64(float32(1-c.Gap[0])))
	if err != nil {
		t.Fatal(err)
	}
	for _, cmp := range []struct {
		what      string
		got, want []float32
		tol       float64
	}{
		{"prompt states", slice(res.Embeds), slice(ref["embeds"]), 2e-3},
		{"step 0 x-hat", xhat0, slice(want0), 5e-3},
		{"image", slice(res.Image), slice(ref["image"]), 1e-2},
	} {
		if len(cmp.got) != len(cmp.want) {
			t.Fatalf("%s: %d values, want %d", cmp.what, len(cmp.got), len(cmp.want))
		}
		var d2, w2, worst float64
		for i := range cmp.want {
			d := float64(cmp.got[i] - cmp.want[i])
			d2 += d * d
			w2 += float64(cmp.want[i]) * float64(cmp.want[i])
			worst = math.Max(worst, math.Abs(d))
		}
		rel := math.Sqrt(d2 / w2)
		t.Logf("%s: relative RMS error %.2g, max |diff| %.2g", cmp.what, rel, worst)
		if rel > cmp.tol {
			t.Errorf("%s: relative RMS error %g over %g", cmp.what, rel, cmp.tol)
		}
	}
}
