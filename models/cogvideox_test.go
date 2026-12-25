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
