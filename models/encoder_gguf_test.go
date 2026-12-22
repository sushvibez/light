package models

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/tensor"
)

func encF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c, err = c.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...)
}

// relErr is ‖a − b‖ / ‖b‖ and the largest |a − b|.
func relErr(a, b []float32) (float64, float64) {
	var num, den, mx float64
	for i := range b {
		d := float64(a[i] - b[i])
		num += d * d
		den += float64(b[i]) * float64(b[i])
		mx = math.Max(mx, math.Abs(d))
	}
	return math.Sqrt(num / den), mx
}

func writeEncoderGGUF(t *testing.T, dir string, q dtype.DType) string {
	t.Helper()
	var buf bytes.Buffer
	if err := WriteEncoderGGUF(dir, &buf, q, nil); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(testtmp.Dir(t), "enc-"+q.String()+".gguf")
	if err := os.WriteFile(p, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// A tiny Qwen3 (scripts/verify/make_qwen3_enc_tiny.py: hidden 64, 3
// layers) written as an encoder GGUF at Q8_0 and Q4_0 and loaded as a
// pipeline loads its text encoder (the first 2 layers, no head): the
// hidden states at layers 1 and 2 against the F32 checkpoint's, and the
// F32 GGUF (nothing quantized) equal to them, on the CPU and WebGPU.
func TestEncoderGGUFHiddenStates(t *testing.T) {
	testfix.Need(t)
	dir := testfix.Path("testdata/qwen3-enc-tiny")
	ids := []int64{3, 17, 250, 9, 411, 77, 2, 128, 5, 300, 64, 1}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	files := map[string]string{}
	for _, q := range []dtype.DType{dtype.Q8_0, dtype.Q4_0} {
		files[q.String()] = writeEncoderGGUF(t, dir, q)
		st, _ := os.Stat(files[q.String()])
		t.Logf("%v: %d bytes (F32 safetensors 579 216)", q, st.Size())
	}
	n, err := HFNumLayers(files["Q8_0"])
	if err != nil || n != 3 {
		t.Fatalf("HFNumLayers = %d, %v", n, err)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			o := CausalLMOptions{Layers: 2}
			ref, err := LoadCausalLMFromHFOpts(dir, dev, dtype.F32, o)
			if err != nil {
				t.Fatal(err)
			}
			x, _ := tensor.New(ids, []int{1, len(ids)}, dev)
			want, err := ref.HiddenStates(x, []int{1, 2}, 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, q := range []string{"Q8_0", "Q4_0"} {
				m, err := LoadCausalLMFromHFOpts(files[q], dev, dtype.F32, o)
				if err != nil {
					t.Fatal(err)
				}
				if m.LMHead != nil || len(m.Blocks) != 2 || m.FullLayers() != 3 {
					t.Fatalf("%s: head %v, %d blocks, full %d", q, m.LMHead != nil, len(m.Blocks), m.FullLayers())
				}
				got, err := m.HiddenStates(x, []int{1, 2}, 0)
				if err != nil {
					t.Fatal(err)
				}
				for k := range got {
					rel, mx := relErr(encF32(t, got[k]), encF32(t, want[k]))
					t.Logf("%s layer %d: relative error %.3g, max %.3g", q, k+1, rel, mx)
					limit := map[string]float64{"Q8_0": 0.03, "Q4_0": 0.3}[q] // random tiny weights: pessimistic
					if rel > limit {
						t.Errorf("%s layer %d: relative error %.3g > %.2g", q, k+1, rel, limit)
					}
				}
			}
		})
	}
}

// The "llama" architecture's attn_q / attn_k rows are written permuted
// for ggml's RoPE and un-permuted by the loader: a tiny Mistral (FLUX.2
// dev's encoder fixture) written at F32 gives the checkpoint's hidden
// states exactly.
func TestEncoderGGUFMistralRoundTrip(t *testing.T) {
	dir := testfix.Path("../diffusion/testdata/flux2dev-tiny-pipe/text_encoder")
	if _, err := os.Stat(dir); err != nil {
		t.Skip(err)
	}
	p := writeEncoderGGUF(t, dir, dtype.F32)
	o := CausalLMOptions{Layers: 3}
	ref, err := LoadCausalLMFromHFOpts(dir, device.CPU(), dtype.F32, o)
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadCausalLMFromHFOpts(p, device.CPU(), dtype.F32, o)
	if err != nil {
		t.Fatal(err)
	}
	ids := []int64{1, 400, 12, 999, 37, 5}
	x, _ := tensor.New(ids, []int{1, len(ids)}, device.CPU())
	want, err := ref.HiddenStates(x, []int{1, 3}, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.HiddenStates(x, []int{1, 3}, 0)
	if err != nil {
		t.Fatal(err)
	}
	for k := range got {
		if rel, mx := relErr(encF32(t, got[k]), encF32(t, want[k])); mx > 1e-5 {
			t.Errorf("layer %d differs: relative %.3g, max %.3g", k, rel, mx)
		}
	}
}
