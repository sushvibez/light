package models

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Real Wan2.2 A14B weights, sliced (scripts/colab/wan22_a14b_slice.py):
// each expert of Wan-AI/Wan2.2-T2V-A14B-Diffusers and
// Wan-AI/Wan2.2-I2V-A14B-Diffusers cut to its embeddings, output head and
// first two blocks (width 5120, I2V in_channels 36), against diffusers' F32
// forward on the CPU at 832 x 480 x 5 frames (3120 tokens) at t = 900
// (high-noise experts) / 500 (low-noise): Light F32, Light with BF16
// weights, and the FP8 cast (make_wan_fp8_real.py) kept at 8 bits against
// diffusers on the dequantized weights and against the BF16 reference.
//
//	LIGHT_WAN_A14B_SLICE=<dir> go test ./models -run TestWanA14BSliceReal -v
func TestWanA14BSliceReal(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN_A14B_SLICE")
	if dir == "" {
		t.Skip("LIGHT_WAN_A14B_SLICE not set")
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "slice.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g) // F32: the fused block kernels at width 5120
	}
	if os.Getenv("LIGHT_WAN_A14B_SLICE_DEVICE") == "cuda" {
		devs = devs[1:]
	}
	diff := func(got, want *tensor.Tensor) (mean, max, rel float64) {
		c, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if c, err = c.Contiguous(); err != nil {
			t.Fatal(err)
		}
		g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		var ss float64
		for i := range w {
			d := math.Abs(float64(g[i] - w[i]))
			mean, max = mean+d, math.Max(max, d)
			ss += float64(w[i]) * float64(w[i])
		}
		n := float64(len(w))
		return mean / n, max, (mean / n) / math.Sqrt(ss/n)
	}
	for _, dev := range devs {
		for _, name := range []string{"t2v_transformer", "t2v_transformer_2", "i2v_transformer", "i2v_transformer_2"} {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				x, ok := ref[name+"_latents"]
				if !ok {
					t.Skip("not in the reference")
				}
				ts := tensor.MustSlice[float32](ref[name+"_t"])
				text := ref["text"]
				want := ref[name+"_out"]
				run := func(label string, load func() (*WanTransformer, error), against *tensor.Tensor, tol float64) {
					m, err := load()
					if err != nil {
						t.Fatal(err)
					}
					xd, err := x.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					td, err := text.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					out, err := m.Forward(xd, ts, td)
					if err != nil {
						t.Fatal(err)
					}
					mean, max, rel := diff(out, against)
					t.Logf("%s: mean %.3g max %.3g (relative %.3g)", label, mean, max, rel)
					if rel > tol {
						t.Errorf("%s: relative error %.3g > %.3g", label, rel, tol)
					}
					if against != want {
						mean, max, rel = diff(out, want)
						t.Logf("%s vs the F32 reference: mean %.3g max %.3g (relative %.3g)", label, mean, max, rel)
					}
				}
				folder := filepath.Join(dir, name)
				run("F32", func() (*WanTransformer, error) { return LoadWanTransformer(folder, dev) }, want, 1e-5)
				run("BF16 weights", func() (m *WanTransformer, err error) {
					err = nn.WithWeightStorage16(dtype.BF16, func() error {
						m, err = LoadWanTransformer(folder, dev)
						return err
					})
					return
				}, want, 2e-2)
				if fw, ok := ref[name+"_fp8_out"]; ok {
					run("FP8 kept", func() (*WanTransformer, error) {
						return LoadWanTransformerOpts(filepath.Join(dir, name+"_fp8"), dev, WanTransformerLoadOptions{KeepFP8: true})
					}, fw, 1e-5)
					run("FP8 streamed (1 resident)", func() (*WanTransformer, error) {
						return LoadWanTransformerOpts(filepath.Join(dir, name+"_fp8"), dev, WanTransformerLoadOptions{KeepFP8: true, Stream: true, Resident: 1})
					}, fw, 1e-5)
				}
			})
		}
	}
}
