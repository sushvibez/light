package models

import (
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

func pan2Npy(t *testing.T, name string) *tensor.Tensor {
	t.Helper()
	x, err := npy.ReadFile(testfix.Path("testdata/pan2-tiny/")+name+".npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// TestPAN2TransformerTinyMatchesDiffusers checks one forward of a tiny
// random PAN2Transformer3DModel against diffusers' own class
// (scripts/verify/ref_pan2.py): the token refiner, the joint blocks with
// RoPE on the video tokens only, and the output norm and unpatchify.
func TestPAN2TransformerTinyMatchesDiffusers(t *testing.T) {
	m, err := LoadPAN2Transformer(testfix.Path("testdata/pan2-tiny/transformer"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Forward(pan2Npy(t, "x"), 637.5, pan2Npy(t, "ctx"))
	if err != nil {
		t.Fatal(err)
	}
	want := pan2Npy(t, "out")
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("shape %v, want %v", got.Shape(), want.Shape())
	}
	rel, mx := relErr(tensor.MustSlice[float32](got), tensor.MustSlice[float32](want))
	t.Logf("velocity relative L2 %.2e, max %.2e", rel, mx)
	if rel > 1e-5 {
		t.Fatalf("velocity off by %.2e (relative L2)", rel)
	}
}

// TestQwen35HiddenAfterHeadless loads a bare Qwen3_5TextModel (no prefix,
// no LM head, as PAN 2 ships its text encoder) and checks HiddenAfter
// against transformers' hidden_states[-3].
func TestQwen35HiddenAfterHeadless(t *testing.T) {
	m, err := LoadQwen35FromHF(testfix.Path("testdata/pan2-tiny/text_encoder"), device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	if m.LMHead != nil {
		t.Fatal("a bare text model got an LM head")
	}
	f := tensor.MustSlice[float32](pan2Npy(t, "ids"))
	ids := make([]int64, len(f))
	for i, v := range f {
		ids[i] = int64(v)
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.ForwardWithCache(x, nil); err == nil {
		t.Fatal("logits from a model without an LM head")
	}
	const crop = 7
	h, err := m.HiddenAfter(x, m.NumLayers()-2)
	if err != nil {
		t.Fatal(err)
	}
	if h, err = narrowContig(h, 1, crop, len(ids)-crop); err != nil {
		t.Fatal(err)
	}
	rel, mx := relErr(tensor.MustSlice[float32](h), tensor.MustSlice[float32](pan2Npy(t, "hidden")))
	t.Logf("hidden_states[-3] relative L2 %.2e, max %.2e", rel, mx)
	if rel > 1e-5 {
		t.Fatalf("hidden states off by %.2e (relative L2)", rel)
	}
}
