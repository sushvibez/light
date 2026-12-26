package models

import (
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

func cogNpy(t *testing.T, name string) *tensor.Tensor {
	t.Helper()
	x, err := npy.ReadFile(testfix.Path("testdata/cogvideox-tiny/")+name+".npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func cogCompare(t *testing.T, what string, got, want *tensor.Tensor) {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: shape %v, want %v", what, got.Shape(), want.Shape())
	}
	rel, mx := relErr(tensor.MustSlice[float32](got), tensor.MustSlice[float32](want))
	t.Logf("%s relative L2 %.2e, max %.2e", what, rel, mx)
	if rel > 1e-5 {
		t.Fatalf("%s off by %.2e (relative L2)", what, rel)
	}
}

// TestCogVideoXTransformerTinyMatchesDiffusers checks one forward of a tiny
// random CogVideoXTransformer3DModel with RoPE (as the 5B) against
// diffusers' own class with the pipeline's RoPE tables
// (scripts/verify/ref_cogvideox.py). The tiny training grid (4 x 4 patches)
// makes the 2 x 3 grid's positions fractional, testing the crop region.
func TestCogVideoXTransformerTinyMatchesDiffusers(t *testing.T) {
	m, err := LoadCogVideoXTransformer(testfix.Path("testdata/cogvideox-tiny/transformer"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Forward(cogNpy(t, "x"), 637, cogNpy(t, "ctx"))
	if err != nil {
		t.Fatal(err)
	}
	cogCompare(t, "prediction", got, cogNpy(t, "out"))
}

// TestCogVideoXVAEDecodeTinyMatchesDiffusers decodes 5 latent frames with a
// tiny random AutoencoderKLCogVideoX: two frame batches (3, then 2) with the
// causal conv caches carried over, the spatial norms' first-frame split and
// the time-compressing upsamplers.
func TestCogVideoXVAEDecodeTinyMatchesDiffusers(t *testing.T) {
	v, err := LoadCogVideoXVAE(testfix.Path("testdata/cogvideox-tiny/vae"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	got, err := v.Decode(cogNpy(t, "z"))
	if err != nil {
		t.Fatal(err)
	}
	cogCompare(t, "video", got, cogNpy(t, "video"))
}

func cogI2VNpy(t *testing.T, name string) *tensor.Tensor {
	t.Helper()
	x, err := npy.ReadFile(testfix.Path("testdata/cogvideox-i2v-tiny/")+name+".npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestCogVideoXPositionTablesTinyMatchDiffusers checks the position tables
// against diffusers (scripts/verify/ref_cogvideox_i2v.py) on tiny random
// transformers: CogVideoX-5B-I2V's layout (image latents on doubled input
// channels, RoPE plus the learned table, randomised) at the training frame
// count and at another (diffusers' sin-cos fallback), and the 2B's sin-cos
// table without RoPE at the training size and at another.
func TestCogVideoXPositionTablesTinyMatchDiffusers(t *testing.T) {
	ctx := cogI2VNpy(t, "ctx")
	for _, k := range []struct{ model, name string }{{"i2v", "i2v"}, {"i2v", "i2v5"}, {"sincos", "sc"}, {"sincos", "sc2"}} {
		m, err := LoadCogVideoXTransformer(testfix.Path("testdata/cogvideox-i2v-tiny/"+k.model), device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		got, err := m.Forward(cogI2VNpy(t, "x_"+k.name), 637, ctx)
		if err != nil {
			t.Fatal(err)
		}
		cogCompare(t, k.name+" prediction", got, cogI2VNpy(t, "out_"+k.name))
	}
}

// TestCogVideoXVAEEncodeTinyMatchesDiffusers encodes one frame and a
// 17-frame clip (frame batches of 9 and 8, the conv caches carried over,
// the time-compressing downsamplers) with the tiny AutoencoderKLCogVideoX:
// the posterior's mean and log-variance.
func TestCogVideoXVAEEncodeTinyMatchesDiffusers(t *testing.T) {
	e, err := LoadCogVideoXVAEEncoder(testfix.Path("testdata/cogvideox-tiny/vae"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"img", "clip"} {
		got, err := e.Encode(cogI2VNpy(t, k))
		if err != nil {
			t.Fatal(err)
		}
		cogCompare(t, k+" moments", got, cogI2VNpy(t, "mom_"+k))
	}
}

// TestCogVideoX15TinyMatchesDiffusers checks CogVideoX 1.5's transformer
// against diffusers (scripts/verify/ref_cogvideox15.py) on tiny random
// weights: temporal patches of 2 frames through the Linear patch embedding
// and the unpatchify, RoPE on the integer positions of a 2 x 3 patch grid
// sliced from the 4 x 6 training grid, and, as the 1.5-I2V, the ofs
// embedding added to the timestep embedding.
func TestCogVideoX15TinyMatchesDiffusers(t *testing.T) {
	dir := testfix.Path("testdata/cogvideox15-tiny/")
	ld := func(name string) *tensor.Tensor {
		t.Helper()
		x, err := npy.ReadFile(dir+name+".npy", device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	for _, name := range []string{"t2v", "i2v"} {
		m, err := LoadCogVideoXTransformer(dir+name, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if m.Cfg.PatchT() != 2 || (name == "i2v") != (m.OfsL1 != nil) {
			t.Fatalf("%s: temporal patch %d, ofs %v", name, m.Cfg.PatchT(), m.OfsL1 != nil)
		}
		got, err := m.Forward(ld("x_"+name), 637, ld("ctx"))
		if err != nil {
			t.Fatal(err)
		}
		cogCompare(t, name+" prediction", got, ld("out_"+name))
	}
}
