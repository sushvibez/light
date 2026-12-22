package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

func loadLTX25DecoderRef(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	ts, _, err := safetensors.LoadFiles([]string{testfix.Path("testdata/ltx25-decoder.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ts
}

func refF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	c, err := ops.Cast(x, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	if c, err = c.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](c)
}

// ops.NeighborhoodAttention3D against NATTEN's window rule
// (scripts/verify/ref_ltx25_decoder.py: a dense mask from NATTEN's
// get_window_start / causal window, checked against diffusers' na3d
// FlexAttention mask): the decoder's case (kernel 3x5x5), dilation 2 on two
// axes, a causal axis with dilation 2 beside dilation 3, and an even causal
// kernel, on the CPU and WebGPU.
func TestNeighborhoodAttentionMatchesNATTEN(t *testing.T) {
	testfix.Need(t)
	ref := loadLTX25DecoderRef(t)
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			for c := 0; ; c++ {
				p := fmt.Sprintf("na%d.", c)
				if ref[p+"q"] == nil {
					if c == 0 {
						t.Fatal("no cases")
					}
					break
				}
				ov := tensor.MustSlice[int32](ref[p+"opts"]) // kernel, dilation, causal per axis
				var o ops.NAOptions
				for a := range 3 {
					o.Kernel[a], o.Dilation[a], o.Causal[a] = int(ov[a]), int(ov[3+a]), ov[6+a] != 0
				}
				in := make([]*tensor.Tensor, 3)
				var err error
				for i, n := range []string{"q", "k", "v"} {
					if in[i], err = ref[p+n].To(dev); err != nil {
						t.Fatal(err)
					}
				}
				out, err := ops.NeighborhoodAttention3D(in[0], in[1], in[2], o)
				if err != nil {
					t.Fatalf("case %d %+v: %v", c, o, err)
				}
				if md := ltx2MaxDiff(t, out, refF32(t, ref[p+"out"])); md > 1e-5 {
					t.Errorf("case %d %+v differs by %.3g", c, o, md)
				} else {
					t.Logf("case %d %+v: max diff %.3g", c, o, md)
				}
			}
		})
	}
}

// The tiny LTX-2.5 diffusion decoder (ref_ltx25_decoder.py: widths 64 32
// 32 32 | 16, head 16, the shipped upsample strides, a 3x5x5 stage-5
// window, patch 2) against diffusers' LTX2VideoDiffusionDecoderModel with
// recorded noise: the context volume (trailing frames padded and cropped),
// one x0 step (how LTX-2.5 ships) and three reverse-Euler steps, on the CPU
// and WebGPU.
func TestLTX25DiffusionDecoderTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := loadLTX25DecoderRef(t)
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			d, err := models.LoadLTX2DiffusionDecoder(testfix.Path("testdata/ltx25-tiny-pipe/diffusion_decoder"), dev)
			if err != nil {
				t.Fatal(err)
			}
			ctx, grid, err := d.Context(ref["z"])
			if err != nil {
				t.Fatal(err)
			}
			want := ref["context"]
			if g := [3]int{want.Dim(1), want.Dim(2), want.Dim(3)}; g != grid {
				t.Fatalf("context grid %v, want %v", grid, g)
			}
			if md := ltx2MaxDiff(t, ctx, refF32(t, want)); md > 1e-4 {
				t.Errorf("context differs by %.3g", md)
			} else {
				t.Logf("context: max diff %.3g", md)
			}
			for _, c := range []struct {
				steps int
				name  string
			}{{1, "decode1"}, {3, "decode3"}} {
				out, err := d.Denoise(ctx, grid, ref["noise"], c.steps)
				if err != nil {
					t.Fatal(err)
				}
				if !out.Shape().Equal(ref[c.name].Shape()) {
					t.Fatalf("%d steps: %v, want %v", c.steps, out.Shape(), ref[c.name].Shape())
				}
				if md := ltx2MaxDiff(t, out, refF32(t, ref[c.name])); md > 1e-4 {
					t.Errorf("%d steps differ by %.3g", c.steps, md)
				} else {
					t.Logf("%d steps: max diff %.3g", c.steps, md)
				}
			}
		})
	}
}
