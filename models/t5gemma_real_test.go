package models

import (
	"fmt"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestT5GemmaRealLayers runs T5Gemma 9B's encoder (real weights, no
// attention softcap, as Vidu S3 runs it) on the caption of
// scripts/verify/ref_t5gemma_real.py and compares every layer's output with
// Vidu's T5GemmaTextEncoder at F32 and at BF16. LIGHT_T5GEMMA_DT=bf16 loads
// the weights at BF16 (Vidu's setting); the default is F32, which must
// match the F32 reference to 1e-3 (relative RMS of the final states): what
// is left between BF16 runs is then rounding, not code. CUDA when there is
// one, else CPU.
//
//	LIGHT_T5GEMMA_REF=<out.safetensors> LIGHT_T5GEMMA_DIR=<T5Gemma folder> [LIGHT_T5GEMMA_DT=bf16] \
//	  go test ./models -run TestT5GemmaRealLayers -v -timeout 60m
func TestT5GemmaRealLayers(t *testing.T) {
	refPath, dir := os.Getenv("LIGHT_T5GEMMA_REF"), os.Getenv("LIGHT_T5GEMMA_DIR")
	if refPath == "" || dir == "" {
		t.Skip("set LIGHT_T5GEMMA_REF (scripts/verify/ref_t5gemma_real.py) and LIGHT_T5GEMMA_DIR")
	}
	wdt := dtype.F32
	if os.Getenv("LIGHT_T5GEMMA_DT") == "bf16" {
		wdt = dtype.BF16
	}
	ref, _, err := safetensors.LoadFiles([]string{refPath}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if device.CUDAAvailable() {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	m, err := LoadT5GemmaEncoderOpts(dir, dev, wdt, T5GemmaOptions{NoAttnSoftcap: true})
	if err != nil {
		t.Fatal(err)
	}
	ids, err := ref["ids"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	hs, err := m.HiddenStates(ids)
	if err != nil {
		t.Fatal(err)
	}
	host := func(x *tensor.Tensor) []float32 {
		if x.DType() != dtype.F32 {
			if x, err = ops.Cast(x, dtype.F32); err != nil {
				t.Fatal(err)
			}
		}
		if x, err = x.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		if x, err = x.Contiguous(); err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](x)
	}
	L := len(hs) - 1
	last := 0.0
	for i, h := range hs {
		name := fmt.Sprintf("_h%d", i)
		if i == L {
			name = "_last"
		}
		got := host(h)
		line := fmt.Sprintf("%s %v: Light %v", name[1:], h.Shape(), wdt)
		for _, tag := range []string{"f32", "bf16"} {
			want := ref[tag+name]
			if want == nil {
				continue
			}
			w := tensor.MustSlice[float32](want)
			if len(w) != len(got) {
				t.Fatalf("%s: %d values, reference %s has %d", name, len(got), tag, len(w))
			}
			d := relRMS(got, w)
			line += fmt.Sprintf(", vs %s %.3g", tag, d)
			if i == L && tag == "f32" {
				last = d
			}
		}
		t.Log(line)
	}
	if wdt == dtype.F32 && !(last <= 1e-3) {
		t.Errorf("final states at F32: relative RMS %.3g from the F32 reference (bar 1e-3)", last)
	}
}
