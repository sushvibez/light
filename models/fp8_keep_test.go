package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// fp8MaxDiff is max |a − b| of two tensors (copied to the host) and max |b|.
func fp8MaxDiff(t *testing.T, a, b *tensor.Tensor) (float64, float64) {
	t.Helper()
	ac, err := a.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	bc, err := b.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	av, bv := tensor.MustSlice[float32](ac), tensor.MustSlice[float32](bc)
	if len(av) != len(bv) {
		t.Fatalf("%d values vs %d", len(av), len(bv))
	}
	md, mx := 0.0, 0.0
	for i := range av {
		md = math.Max(md, math.Abs(float64(av[i]-bv[i])))
		mx = math.Max(mx, math.Abs(float64(bv[i])))
	}
	return md, mx
}

func fp8TestDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// checkFP8Linear fails unless l kept its FP8 weight with a scale.
func checkFP8Linear(t *testing.T, l *nn.Linear, scaled bool) {
	t.Helper()
	if l.W.DType() != dtype.F8E4M3 || !l.F8WeightOnly {
		t.Errorf("weight stored as %v (F8WeightOnly %v)", l.W.DType(), l.F8WeightOnly)
	}
	if scaled && l.WScale == 0 {
		t.Errorf("no per-tensor scale")
	}
}

// The tiny Flux3 transformer cast to FP8 with per-tensor scales
// (scripts/verify/make_flux3_fp8_real.py) and kept at 8 bits, widened in
// each matmul, against the same checkpoint dequantized to F32 at load:
// equal to F32 rounding, on the CPU, WebGPU and CUDA; and against diffusers
// on the dequantized weights (scripts/verify/ref_fp8_tiny.py).
func TestFlux3TransformerKeepFP8MatchesDequantized(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/flux3-tiny/ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Img, Txt, Cond   []float32
		ImgIDs           []float32 `json:"img_ids"`
		TxtIDs           []float32 `json:"txt_ids"`
		CondIDs          []float32 `json:"cond_ids"`
		Timestep, Target float32
		Si, St, Sc       int
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	var want struct{ T2I, Edit []float32 }
	if raw, err = os.ReadFile("testdata/flux3-tiny-fp8/ref.json"); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	for _, dev := range fp8TestDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			kept, err := LoadFlux3TransformerOpts("testdata/flux3-tiny-fp8", dev, Flux3TransformerLoadOptions{KeepFP8: true})
			if err != nil {
				t.Fatal(err)
			}
			checkFP8Linear(t, kept.Single[0].FFIn, true)
			checkFP8Linear(t, kept.TimeL1, true)
			deq, err := LoadFlux3Transformer("testdata/flux3-tiny-fp8", dev)
			if err != nil {
				t.Fatal(err)
			}
			if w := deq.Single[0].FFIn.W.DType(); w != dtype.F32 {
				t.Errorf("dequantized weight is %v", w)
			}
			img, _ := tensor.New(ref.Img, []int{1, ref.Si, 8}, dev)
			txt, _ := tensor.New(ref.Txt, []int{1, ref.St, 24}, dev)
			cond, _ := tensor.New(ref.Cond, []int{1, ref.Sc, 8}, dev)
			in := Flux3Inputs{Image: img, Text: txt, Cond: cond, Timestep: []float32{ref.Timestep},
				TargetTimestep: []float32{ref.Target}, ImgIDs: ref.ImgIDs, TxtIDs: ref.TxtIDs, CondIDs: ref.CondIDs}
			a, err := kept.Forward(in)
			if err != nil {
				t.Fatal(err)
			}
			b, err := deq.Forward(in)
			if err != nil {
				t.Fatal(err)
			}
			md, mx := fp8MaxDiff(t, a, b)
			t.Logf("edit: fp8 kept vs dequantized at load: max diff %.3g (max |y| %.3g)", md, mx)
			if md > 1e-5*math.Max(mx, 1) {
				t.Errorf("differ by %.3g", md)
			}
			wt, _ := tensor.New(want.Edit, a.Shape().Dims(), device.CPU())
			md, _ = fp8MaxDiff(t, a, wt)
			t.Logf("edit: fp8 kept vs diffusers on the dequantized weights: max diff %.3g", md)
			if md > 1e-4 {
				t.Errorf("edit: differs from diffusers by %.3g", md)
			}
			in.Cond, in.CondIDs = nil, nil
			if a, err = kept.Forward(in); err != nil {
				t.Fatal(err)
			}
			wt, _ = tensor.New(want.T2I, a.Shape().Dims(), device.CPU())
			md, _ = fp8MaxDiff(t, a, wt)
			t.Logf("text-to-image: fp8 kept vs diffusers on the dequantized weights: max diff %.3g", md)
			if md > 1e-4 {
				t.Errorf("text-to-image: differs from diffusers by %.3g", md)
			}
		})
	}
}

// The tiny Z-Image transformer, FP8 with per-tensor scales, kept at 8 bits
// against dequantized at load (CPU, WebGPU, CUDA), and kept under 16-bit
// weight storage (biases and norms F32, FP8 untouched), and against
// diffusers on the dequantized weights (scripts/verify/ref_fp8_tiny.py).
func TestZImageTransformerKeepFP8MatchesDequantized(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/refs/zimage-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Latents []float32 `json:"latents"`
		LShape  []int     `json:"latents_shape"`
		Caption []float32 `json:"caption"`
		CShape  []int     `json:"caption_shape"`
		T       float32   `json:"t"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	var want struct{ Out []float32 }
	if raw, err = os.ReadFile("testdata/refs/zimage-tiny-fp8.json"); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	for _, dev := range fp8TestDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			kept, err := LoadZImageTransformerOpts(testfix.Path("testdata/zimage-tiny-fp8"), dev, ZImageTransformerLoadOptions{KeepFP8: true})
			if err != nil {
				t.Fatal(err)
			}
			checkFP8Linear(t, kept.Layers[0].W2, true)
			checkFP8Linear(t, kept.Layers[0].Mod, true)
			if kept.Layers[0].Mod.B.DType() != dtype.F32 {
				t.Errorf("bias %v", kept.Layers[0].Mod.B.DType())
			}
			deq, err := LoadZImageTransformer(testfix.Path("testdata/zimage-tiny-fp8"), dev)
			if err != nil {
				t.Fatal(err)
			}
			var k16 *ZImageTransformer
			if err := nn.WithWeightStorage16Mixed(dtype.BF16, func() (err error) {
				k16, err = LoadZImageTransformerOpts(testfix.Path("testdata/zimage-tiny-fp8"), dev, ZImageTransformerLoadOptions{KeepFP8: true})
				return
			}); err != nil {
				t.Fatal(err)
			}
			checkFP8Linear(t, k16.Layers[0].W1, true)
			lat, _ := tensor.New(ref.Latents, ref.LShape, dev)
			cp, _ := tensor.New(ref.Caption, ref.CShape, dev)
			a, err := kept.Forward(lat, cp, ref.T)
			if err != nil {
				t.Fatal(err)
			}
			b, err := deq.Forward(lat, cp, ref.T)
			if err != nil {
				t.Fatal(err)
			}
			md, mx := fp8MaxDiff(t, a, b)
			t.Logf("fp8 kept vs dequantized at load: max diff %.3g (max |y| %.3g)", md, mx)
			if md > 1e-5*math.Max(mx, 1) {
				t.Errorf("differ by %.3g", md)
			}
			c, err := k16.Forward(lat, cp, ref.T)
			if err != nil {
				t.Fatal(err)
			}
			tol := 1e-5
			if device.IsCUDA(dev) {
				tol = 2e-2 // BF16 GEMMs (Mixed16)
			}
			md, mx = fp8MaxDiff(t, c, b)
			t.Logf("fp8 kept under 16-bit storage vs dequantized: max diff %.3g", md)
			if md > tol*math.Max(mx, 1) {
				t.Errorf("16-bit storage: differ by %.3g", md)
			}
			wt, _ := tensor.New(want.Out, a.Shape().Dims(), device.CPU())
			md, _ = fp8MaxDiff(t, a, wt)
			t.Logf("fp8 kept vs diffusers on the dequantized weights: max diff %.3g", md)
			if md > 1e-4 {
				t.Errorf("differs from diffusers by %.3g", md)
			}
		})
	}
}
