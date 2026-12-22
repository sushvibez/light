package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

func jevFixture(t testing.TB, name string, dev device.Device, half bool) JeverationWeights {
	t.Helper()
	f, err := os.Open(testfix.Path(filepath.Join("testdata", "jeveration", name+".safetensors")))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ws, _, err := safetensors.Load(f, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out := JeverationWeights{}
	for n, v := range ws {
		if half && v.Rank() == 2 && strings.HasSuffix(n, "weight") {
			v, err = ops.Cast(v, dtype.F16)
			if err != nil {
				t.Fatal(err)
			}
		}
		v, err = v.To(dev)
		if err != nil {
			t.Fatal(err)
		}
		n = strings.ReplaceAll(n, ".in_proj_weight", ".in_proj.weight")
		n = strings.ReplaceAll(n, ".in_proj_bias", ".in_proj.bias")
		out[n] = v
	}
	return out
}
func jevCompare(t testing.TB, got, want *tensor.Tensor, tol float64) {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("shape %v != %v", got.Shape(), want.Shape())
	}
	host, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref, err := want.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range tensor.MustSlice[float32](host) {
		w := tensor.MustSlice[float32](ref)[i]
		if math.IsNaN(float64(v)) || math.Abs(float64(v-w)) > tol {
			t.Fatalf("element %d: got %g want %g (tol %g)", i, v, w, tol)
		}
	}
}

// jevTinyDecoder is the fixture's decoder: width 8, 2 layers, 2 heads, 4 px.
var jevTinyDecoder = JeverationDecoderConfig{Depth: 2, Heads: 2, Grid: 2, Patch: 2}

// jevTol: F16 weight storage gets a loose absolute bound; F32 must match
// to ~1e-5 of the reference's largest magnitude.
func jevTol(want *tensor.Tensor, half bool) float64 {
	if half {
		return .003
	}
	m := 0.0
	host, err := want.To(device.CPU())
	if err != nil {
		panic(err)
	}
	for _, v := range tensor.MustSlice[float32](host) {
		m = max(m, math.Abs(float64(v)))
	}
	return 1e-5 * max(m, 1)
}

func TestJeverationReference(t *testing.T) {
	for _, half := range []bool{false, true} {
		t.Run(map[bool]string{false: "f32", true: "f16"}[half], func(t *testing.T) { jevReference(t, device.CPU(), half) })
	}
}

func TestJeverationCheckpointLoad(t *testing.T) {
	dev := device.CPU()
	w, err := LoadJeverationWeights(testfix.Path(filepath.Join("testdata", "jeveration", "head.pt")), "ema", dev, true)
	if err != nil {
		t.Fatal(err)
	}
	r := jevFixture(t, "head", dev, false)
	out, err := JeverationHead(w, r["h"], r["state"], r["cond"], 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	jevCompare(t, out, r["expected"], jevTol(r["expected"], true))
	w, err = LoadJeverationWeights(testfix.Path(filepath.Join("testdata", "jeveration", "decoder.pt")), "ema_plain", dev, true)
	if err != nil {
		t.Fatal(err)
	}
	r = jevFixture(t, "decoder", dev, false)
	out, err = JeverationDecoder(w, r["z"], r["text"], jevTinyDecoder)
	if err != nil {
		t.Fatal(err)
	}
	jevCompare(t, out, r["expected"], jevTol(r["expected"], true))
}
func jevReference(t *testing.T, dev device.Device, half bool) {
	w := jevFixture(t, "head", dev, half)
	out, err := JeverationHead(w, w["h"], w["state"], w["cond"], 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	jevCompare(t, out, w["expected"], jevTol(w["expected"], half))
	w = jevFixture(t, "decoder", dev, half)
	out, err = JeverationDecoder(w, w["z"], w["text"], jevTinyDecoder)
	if err != nil {
		t.Fatal(err)
	}
	jevCompare(t, out, w["expected"], jevTol(w["expected"], half))
}
func TestJeverationWebGPU(t *testing.T) {
	if os.Getenv("LIGHT_JEVERATION_WEBGPU") != "1" {
		t.Skip("set LIGHT_JEVERATION_WEBGPU=1 to validate real adapter")
	}
	dev, err := device.WebGPU(0)
	if err != nil {
		t.Fatal(err)
	}
	jevReference(t, dev, false)
	jevReference(t, dev, true)
	m, err := LoadQwen35FromHF(qwen35TinyDir, dev, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	ref := jevFixture(t, "backbone", dev, false)
	out, err := m.JeverationHidden(ref["input"], 2)
	if err != nil {
		t.Fatal(err)
	}
	jevCompare(t, out, ref["expected"], .002)
}
func TestJeverationDecoderConfig(t *testing.T) {
	raw := []byte(`{"model":{"vq_model":{"codebook_size":8192,"token_size":64,"vit_dec_model_size":"large","vit_dec_patch_size":16,"num_latent_tokens":128,"is_legacy":false}},"dataset":{"preprocessing":{"crop_size":256}}}`)
	c, err := ParseTiTokDecoderConfig(raw, 512)
	if err != nil {
		t.Fatal(err)
	}
	if c != (JeverationDecoderConfig{Depth: 24, Heads: 16, Grid: 32, Patch: 16}) {
		t.Fatalf("got %+v", c)
	}
	if c, _ = ParseTiTokDecoderConfig(raw, 0); c.Grid != 16 {
		t.Fatalf("crop_size default: %+v", c)
	}
	if _, err = ParseTiTokDecoderConfig([]byte(`{"model":{"vq_model":{"vit_dec_model_size":"large","vit_dec_patch_size":16}}}`), 512); err == nil {
		t.Fatal("accepted a legacy (default) decoder")
	}
}

func TestJeverationRandomState(t *testing.T) {
	cb := make([]float32, 7*4)
	mask := []float32{1, 2, 3, 4}
	a, ta, err := JeverationRandomState(cb, mask, 128, 4, 17)
	if err != nil {
		t.Fatal(err)
	}
	b, tb, _ := JeverationRandomState(cb, mask, 128, 4, 17)
	if ta != tb || ta <= 0 || ta >= 1 {
		t.Fatal("mask share", ta, tb)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("nondeterministic")
		}
	}
	if _, _, err = JeverationRandomState(nil, mask, 128, 4, 0); err == nil {
		t.Fatal("accepted empty codebook")
	}
	if _, err = JeverationHead(nil, nil, nil, nil, 2, 3); err == nil {
		t.Fatal("accepted nil inputs")
	}
}
func TestJeverationBackboneMask(t *testing.T) {
	testfix.Need(t)
	m, err := LoadQwen35FromHF(qwen35TinyDir, device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tensor.New([]int64{1, 2, 3, 4}, []int{1, 4}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	x, err := m.TokenEmb.Forward(ids)
	if err != nil {
		t.Fatal(err)
	}
	a, err := m.JeverationHidden(x, 2)
	if err != nil {
		t.Fatal(err)
	}
	ref := jevFixture(t, "backbone", device.CPU(), false)
	jevCompare(t, a, ref["expected"], .0005)
	data := append([]float32(nil), tensor.MustSlice[float32](x)...)
	for i := 3 * m.Cfg.HiddenSize; i < len(data); i++ {
		data[i] += .7 * float32(math.Sin(float64(i)))
	}
	y, err := tensor.New(data, x.Shape().Dims(), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	b, err := m.JeverationHidden(y, 2)
	if err != nil {
		t.Fatal(err)
	}
	av, bv := tensor.MustSlice[float32](a), tensor.MustSlice[float32](b)
	delta := float64(0)
	for i := range av {
		d := math.Abs(float64(av[i] - bv[i]))
		if i < 2*m.Cfg.HiddenSize && d > 1e-5 {
			t.Fatal("prefix attended future decision")
		}
		if i >= 2*m.Cfg.HiddenSize && i < 3*m.Cfg.HiddenSize {
			delta += d
		}
	}
	if delta < 1e-5 {
		t.Fatal("first decision did not attend final decision")
	}
}
func BenchmarkJeverationHead(b *testing.B) {
	dev := device.CPU()
	if os.Getenv("LIGHT_JEVERATION_WEBGPU") == "1" {
		var err error
		dev, err = device.WebGPU(0)
		if err != nil {
			b.Fatal(err)
		}
	}
	w := jevFixture(b, "head", dev, false)
	b.ResetTimer()
	for range b.N {
		out, err := JeverationHead(w, w["h"], w["state"], w["cond"], 2, 3)
		if err != nil {
			b.Fatal(err)
		}
		if _, err = out.To(device.CPU()); err != nil {
			b.Fatal(err)
		}
	}
}
