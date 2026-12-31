package models

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// tecoUnit is ref_temporal_upscale.py's unit(): n values in [-0.5, 0.5)
// from an integer hash, so the tiny FRNet's 1.75M weights need not be
// stored.
func tecoUnit(n, seed int) []float32 {
	out := make([]float32, n)
	for i := range n {
		h := (uint64(i)*2654435761 + uint64(seed)*40503 + 12345) % (1 << 32)
		h = (h ^ (h >> 15)) * 2246822519 % (1 << 32)
		out[i] = float32(float64(h)/float64(1<<32) - 0.5)
	}
	return out
}

// tecoTinyWeights rebuilds a state dict from weights.json.
func tecoTinyWeights(t *testing.T, model string) map[string]*tensor.Tensor {
	t.Helper()
	raw, err := os.ReadFile("testdata/temporal-sr-tiny/weights.json")
	if err != nil {
		t.Fatal(err)
	}
	var all map[string][]struct {
		Name  string  `json:"name"`
		Shape []int   `json:"shape"`
		Seed  int     `json:"seed"`
		Gain  float32 `json:"gain"`
	}
	if err := json.Unmarshal(raw, &all); err != nil {
		t.Fatal(err)
	}
	sd := map[string]*tensor.Tensor{}
	for _, p := range all[model] {
		n := 1
		for _, d := range p.Shape {
			n *= d
		}
		v := tecoUnit(n, p.Seed)
		for i := range v {
			v[i] *= p.Gain
		}
		x, err := tensor.New(v, p.Shape, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		sd[p.Name] = x
	}
	return sd
}

// TestTemporalUpscalerMatchesReference runs TecoGAN-PyTorch's FRNet (4x
// BD and 2x BI, 8 features, 2 blocks) against its own class on a 3-frame
// sequence (scripts/verify/ref_temporal_upscale.py): FNet's motion, every
// output frame of the recurrence, the uint8 frames of infer_sequence, and
// ops.WarpBilinear against backward_warp. CPU, CUDA and WebGPU.
func TestTemporalUpscalerMatchesReference(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/temporal-sr-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	lr := ref["lr"]
	T, H, W := lr.Dim(0), lr.Dim(2), lr.Dim(3)
	devs := realtimeDevices()
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			to := func(x *tensor.Tensor) *tensor.Tensor {
				y, err := x.To(dev)
				if err != nil {
					t.Fatal(err)
				}
				return y
			}
			w, err := ops.WarpBilinear(to(ref["warp_x"]), to(ref["warp_flow"]))
			if err != nil {
				t.Fatal(err)
			}
			relCompare(t, "warp", w, ref["warp_out"], 1e-5)

			for _, c := range []struct{ key, name string }{{"bd4", "tecogan-bd"}, {"bi2", "frvsr-bi"}} {
				u, err := newTemporalUpscaler(c.name, tecoTinyWeights(t, c.key), dev)
				if err != nil {
					t.Fatal(err)
				}
				frame := func(i int) *tensor.Tensor {
					f, err := lr.Narrow(0, i, 1)
					if err != nil {
						t.Fatal(err)
					}
					if f, err = f.Contiguous(); err != nil {
						t.Fatal(err)
					}
					return to(f)
				}
				fl, err := u.Flow(frame(1), frame(0))
				if err != nil {
					t.Fatal(err)
				}
				relCompare(t, c.key+" flow", fl, ref[c.key+"_flow"], 1e-5)
				u.Reset()
				var outs []*tensor.Tensor
				for i := range T {
					hr, err := u.Next(frame(i))
					if err != nil {
						t.Fatal(err)
					}
					outs = append(outs, hr)
				}
				all, err := ops.Concat(outs, 0)
				if err != nil {
					t.Fatal(err)
				}
				relCompare(t, c.key+" frames", all, ref[c.key+"_hr"], 1e-5)

				// infer_sequence's uint8 frames (t, h, w, c).
				want := tensor.MustSlice[uint8](ref[c.key+"_u8"])
				Hs, Ws := H*u.Scale, W*u.Scale
				bad := 0
				for i, hr := range outs {
					o := &iop{}
					v := o.toHost(hr)
					if o.err != nil {
						t.Fatal(o.err)
					}
					for p := range Hs * Ws {
						for ch := range 3 {
							if tecoU8(v[ch*Hs*Ws+p]) != want[(i*Hs*Ws+p)*3+ch] {
								bad++
							}
						}
					}
				}
				// Values within 1e-5 of a rounding boundary may land on
				// either side.
				if n := T * H * W * u.Scale * u.Scale * 3; bad > n/1000 {
					t.Errorf("%s: %d of %d uint8 values differ", c.key, bad, n)
				}
			}
		})
	}
}

// TestTemporalReflectPad: TecoGAN-PyTorch's pad_sequence order.
func TestTemporalReflectPad(t *testing.T) {
	order, warm := TemporalReflectPad(5, 8)
	want := []int{5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7}
	if warm != 5 || fmt.Sprint(order) != fmt.Sprint(want) {
		t.Errorf("got %v (warm %d), want %v (warm 5)", order, warm, want)
	}
	if order, warm = TemporalReflectPad(5, 3); warm != 2 || fmt.Sprint(order) != "[2 1 0 1 2]" {
		t.Errorf("3 frames: %v (warm %d)", order, warm)
	}
	if order, warm = TemporalReflectPad(0, 2); warm != 0 || fmt.Sprint(order) != "[0 1]" {
		t.Errorf("no warm-up: %v (warm %d)", order, warm)
	}
}
