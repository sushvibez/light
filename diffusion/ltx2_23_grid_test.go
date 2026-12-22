package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// TestLTX23GridTinyMatchesDiffusers runs a tiny LTX-2.3 transformer on the
// real check's token grid (scripts/verify/ref_ltx2_23_grid.py: 7 x 16 x 24
// video tokens through VAE scale factors (8, 32, 32) at 24 fps, 51 audio
// tokens, the real layout's RoPE padding, large modulation tables and
// gates, outlier input tokens and text states) at the distilled schedule's
// timesteps 1000, 987.5 and 909.375, against diffusers in F32: the tiny
// pipeline tests' 3 x 4 x 8 grid leaves the RoPE positions, the frame
// times and attention over thousands of tokens of the real run untested.
func TestLTX23GridTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref, err := npy.ReadNpz("testdata/ltx2.3-grid.npz", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	host := func(k string) []float32 {
		v, ok := ref[k]
		if !ok {
			t.Fatalf("no %s in the reference", k)
		}
		h, err := hostF32(v)
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	ts := host("timesteps")
	const F, H, W, A, L = 7, 16, 24, 51, 32
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			tr, err := models.LoadLTX2Transformer(testfix.Path("testdata/ltx2.3-grid-transformer"), dev)
			if err != nil {
				t.Fatal(err)
			}
			up := func(k string, shape ...int) *tensor.Tensor {
				x, err := tensor.New(host(k), shape, dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			in := models.LTX2Inputs{Video: up("video_in", 1, F*H*W, 8), Audio: up("audio_in", 1, A, 16),
				Text: up("text", 1, L, 64), AText: up("atext", 1, L, 32), F: F, H: H, W: W, FPS: 24}
			for i, tv := range ts {
				in.Timesteps, in.Sigma = []float32{tv}, []float32{tv}
				vo, ao, err := tr.Forward(in)
				if err != nil {
					t.Fatal(err)
				}
				for _, c := range []struct {
					what string
					got  *tensor.Tensor
					key  string
				}{{"video", vo, fmt.Sprintf("video_out%d", i)}, {"audio", ao, fmt.Sprintf("audio_out%d", i)}} {
					g, err := hostF32(c.got)
					if err != nil {
						t.Fatal(err)
					}
					w := host(c.key)
					if len(g) != len(w) {
						t.Fatalf("t %g %s: %d values, want %d", tv, c.what, len(g), len(w))
					}
					rel, mx, _ := relRMS(g, w)
					if rel > 1e-4 {
						t.Errorf("t %g %s: relative RMS %.3g, max |diff| %.3g", tv, c.what, rel, mx)
					} else {
						t.Logf("t %g %s: relative RMS %.3g, max |diff| %.3g", tv, c.what, rel, mx)
					}
				}
			}
		})
	}
}
