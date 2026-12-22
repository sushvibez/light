package convert

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// nvfp4Source is a component folder of class with one block of (64, 64), one
// whose rows NVFP4 cannot take, and a layer outside the blocks.
func nvfp4Source(t *testing.T, class string) (dir string, w map[string][]float32) {
	t.Helper()
	dir, w = filepath.Join(testtmp.Dir(t), "src"), map[string][]float32{}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	out := map[string]*tensor.Tensor{}
	for name, s := range map[string][2]int{"blocks.0.a.weight": {64, 64}, "blocks.0.b.weight": {64, 48}, "proj.weight": {32, 64}} {
		v := make([]float32, s[0]*s[1])
		for i := range v {
			v[i] = float32(0.02 * rng.NormFloat64())
			switch {
			case i/16%9 == 4:
				v[i] = 0
			case i%97 == 0:
				v[i] *= 12
			}
		}
		x, err := tensor.New(v, []int{s[0], s[1]}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		out[name], w[name] = x, v
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"_class_name":"`+class+`"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "diffusion_pytorch_model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := safetensors.Write(f, out, nil); err != nil {
		t.Fatal(err)
	}
	return dir, w
}

// The folder holds Model Optimizer's three tensors a weight; widened they are
// nearer to the weights than the plain max / 6 scale gets, and the folder is
// told apart from an FP8 one.
func TestNVFP4Convert(t *testing.T) {
	src, w := nvfp4Source(t, "WanTransformer3DModel")
	root := testtmp.Dir(t)
	out, out8 := filepath.Join(root, "four"), filepath.Join(root, "eight")
	if _, err := FP8(Options{Source: src, Out: out, Format: FormatNVFP4}); err != nil {
		t.Fatal(err)
	}
	if _, err := FP8(Options{Source: src, Out: out8}); err != nil {
		t.Fatal(err)
	}
	hf := loadDir(t, out)
	for _, n := range []string{"blocks.0.b.weight", "proj.weight"} {
		if hf[n].DType() != dtype.F8E4M3 || hf[n+"_scale_2"] != nil {
			t.Errorf("%s is %v, want FP8", n, hf[n].DType())
		}
	}
	const n = "blocks.0.a.weight"
	g := tensor.MustSlice[float32](hf[n+"_scale_2"])[0]
	m := &ops.NVFP4Matrix{Codes: hf[n], Scales: hf[n+"_scale"], Global: g}
	x, err := tensor.Zeros(dtype.F32, []int{64, 64}, device.CPU())
	if err == nil {
		err = ops.DequantizeNVFP4Into(x, m)
	}
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](x)
	var e, plain, ww float64
	for b := 0; b < len(got); b += 16 {
		v := w[n][b : b+16]
		mx := float32(0)
		for _, a := range v {
			mx = max(mx, float32(math.Abs(float64(a))))
		}
		s := dtype.F8FromF32(mx/6/g).ToF32() * g
		for i, a := range v {
			best := math.Inf(1)
			for _, c := range ops.E2M1 {
				best = min(best, math.Abs(float64(c*s-a)))
			}
			plain += best * best
			e += math.Pow(float64(got[b+i]-a), 2)
			ww += float64(a) * float64(a)
		}
	}
	t.Logf("relative error %.4f, %.4f with the plain scales", math.Sqrt(e/ww), math.Sqrt(plain/ww))
	if e > plain || math.Sqrt(e/ww) > 0.1 {
		t.Errorf("relative error %.4f, plain scales' %.4f", math.Sqrt(e/ww), math.Sqrt(plain/ww))
	}

	f4, ok4 := Inspect(out)
	f8, ok8 := Inspect(out8)
	if !ok4 || !ok8 || f4.Format != FormatNVFP4 || f8.Format != FormatFP8 {
		t.Fatalf("formats %q (%v), %q (%v)", f4.Format, ok4, f8.Format, ok8)
	}
	// Without the note the tensors tell.
	notes, _ := filepath.Glob(filepath.Join(out, "light*.json"))
	for _, p := range notes {
		if err := os.Remove(p); err != nil {
			t.Fatal(err)
		}
	}
	if f, ok := Inspect(out); !ok || f.Format != FormatNVFP4 {
		t.Errorf("without its note: %q %v", f.Format, ok)
	}
	found := []Found{f4, f8}
	if f, _, ok := Match(src, Transformer, found); !ok || f.Path != f8.Path {
		t.Errorf("-fp8 picks %q", f.Path)
	}
	if f, _, ok := MatchFormat(src, Transformer, FormatNVFP4, found); !ok || f.Path != f4.Path {
		t.Errorf("-nvfp4 picks %q", f.Path)
	}
}

func TestNVFP4Refusals(t *testing.T) {
	src, _ := nvfp4Source(t, "FluxTransformer2DModel")
	out := filepath.Join(testtmp.Dir(t), "out")
	for want, o := range map[string]Options{
		"not FluxTransformer2DModel": {Format: FormatNVFP4},
		"text encoders":              {Format: FormatNVFP4, Component: TextEncoder},
		`format "int4"`:              {Format: "int4"},
	} {
		o.Source, o.Out = src, out
		if _, err := FP8(o); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%v, want %q", err, want)
		}
	}
	if !strings.HasSuffix(DefaultOutFormat("a/b", Transformer, FormatNVFP4), "-nvfp4") || !strings.HasSuffix(DefaultOut("a/b", Transformer), "-fp8") {
		t.Error("folder names")
	}
}
