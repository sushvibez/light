package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// transformer_layers_per_block 0 (diffusers/controlnet-depth-sdxl-1.0-small):
// DownBlock2D levels and a mid block whose Transformer2DModel has norm,
// proj_in and proj_out but no transformer blocks. The residuals match
// diffusers' (scripts/verify/gen_controlnet_noattn_fixture.py).
func TestSDControlNetNoTransformerLayers(t *testing.T) {
	testfix.Need(t)
	var repo = testfix.Path("testdata/controlnet-noattn-tiny")
	ref, _, err := safetensors.LoadFiles([]string{repo + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range realtimeDevices() {
		for _, wdt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16} {
			if wdt != dtype.F32 && !device.IsCUDA(dev) {
				continue
			}
			t.Run(dev.String()+"/"+wdt.String(), func(t *testing.T) {
				c, err := LoadSDControlNet(repo, wdt, dev)
				if err != nil {
					t.Fatal(err)
				}
				if n := len(c.base.Mid.Attn.Blocks); n != 0 {
					t.Fatalf("mid block: %d transformer blocks, want 0", n)
				}
				var in []*tensor.Tensor
				for _, k := range []string{"latent", "temb_in", "ctx", "add_in", "cond"} {
					x, err := ref[k].To(dev)
					if err != nil {
						t.Fatal(err)
					}
					if x, err = castNil(x, c.DType()); err != nil {
						t.Fatal(err)
					}
					in = append(in, x)
				}
				down, mid, err := c.Forward(in[0], in[1], in[2], in[3], in[4], 0.7)
				if err != nil {
					t.Fatal(err)
				}
				tol := 1e-4
				if wdt != dtype.F32 {
					tol = 2e-2
				}
				if len(down) != 4 {
					t.Fatalf("%d down residuals, want 4", len(down))
				}
				for i, d := range down {
					if d, err = castNil(d, dtype.F32); err != nil {
						t.Fatal(err)
					}
					relCompare(t, "down."+strconv.Itoa(i), d, ref["down."+strconv.Itoa(i)], tol)
				}
				if mid, err = castNil(mid, dtype.F32); err != nil {
					t.Fatal(err)
				}
				relCompare(t, "mid", mid, ref["mid"], tol)
			})
		}
	}
}
