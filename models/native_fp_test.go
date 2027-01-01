package models

import (
	"encoding/json"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// nvfp4Dir converts the transformer folder src, whose class it sets.
func nvfp4Dir(t *testing.T, src, class string) string {
	t.Helper()
	out := filepath.Join(testtmp.Dir(t), "nvfp4")
	// The converter picks the layers by the config's class.
	cfg := filepath.Join(src, "config.json")
	raw, err := os.ReadFile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	m["_class_name"] = class
	if raw, err = json.Marshal(m); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cfg, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	r, err := convert.FP8(convert.Options{Source: src, Out: out, Format: convert.FormatNVFP4})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("nvfp4: %d of %d parameters, %d -> %d bytes, relative weight error %.3g", r.ParamsFP8, r.Params, r.InBytes, r.OutBytes, r.RelErr)
	if r.RelErr <= 0 || r.RelErr > 0.12 {
		t.Errorf("relative weight error %.3g", r.RelErr)
	}
	return out
}

// MiniMax-H3 with NVFP4 and FP8 weights on the fused path (reference kernels
// on the CPU): the 4-bit weights widened stay close to the 16-bit model,
// streamed blocks equal resident ones, the feed-forward in slices equals it
// whole, and native compute rounds the activations and nothing more.
func TestMiniMaxH3NativeFP(t *testing.T) {
	if !h3WithCPUKernels(t) {
		return
	}
	defer nn.SetNativeFP(false)
	src := h3WideDir(t, false)
	base := h3RunWide(t, h3LoadWide(t, src, MiniMaxH3TransformerLoadOptions{}))
	for _, c := range []struct {
		name            string
		dir             string
		widened, native float64 // relative L2 bounds from the 16-bit model
	}{{"fp8", h3WideDir(t, true), 0.05, 0.08}, {"nvfp4", nvfp4Dir(t, src, "MiniMaxH3Transformer3DModel"), 0.2, 0.3}} {
		nn.SetNativeFP(false)
		o := MiniMaxH3TransformerLoadOptions{KeepFP8: true}
		m := h3LoadWide(t, c.dir, o)
		x, err := tensor.Zeros(dtype.F32, []int{300, m.Cfg.Hidden}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if !m.fusedOK(x) {
			t.Fatalf("%s: the fused path does not run", c.name)
		}
		if n := m.Blocks[0].FF.Gate.WFP4 != nil; n != (c.name == "nvfp4") {
			t.Fatalf("%s: gate weight NVFP4 %v", c.name, n)
		}
		m.FFRows = -1
		wide := h3RunWide(t, m)
		m.FFRows = 64
		if r := h3RelL2(h3RunWide(t, m), wide); r != 0 {
			t.Errorf("%s: feed-forward slices differ from the whole by %.3g", c.name, r)
		}
		so := o
		so.Stream, so.Resident = true, 1
		st := h3LoadWide(t, c.dir, so)
		st.FFRows = -1
		if r := h3RelL2(h3RunWide(t, st), wide); r != 0 {
			t.Errorf("%s: streamed blocks differ from resident ones by %.3g", c.name, r)
		}
		rw := h3RelL2(wide, base)

		nn.SetNativeFP(true)
		m.scratch, m.FFRows = nil, -1
		nat := h3RunWide(t, m)
		if m.scratch == nil || m.scratch.acts[0] == nil && m.scratch.acts[1] == nil {
			t.Fatalf("%s: native compute did not run", c.name)
		}
		if r := h3RelL2(h3RunWide(t, st), nat); r != 0 {
			t.Errorf("%s native: streamed blocks differ from resident ones by %.3g", c.name, r)
		}
		rn, d := h3RelL2(nat, base), h3RelL2(nat, wide)
		t.Logf("%s vs the 16-bit model: widened %.3g, native %.3g; native vs widened %.3g", c.name, rw, rn, d)
		if rw > c.widened || rn > c.native {
			t.Errorf("%s: widened %.3g (at most %g), native %.3g (at most %g)", c.name, rw, c.widened, rn, c.native)
		}
		if d == 0 {
			t.Errorf("%s: native equals widened: the activations were not rounded", c.name)
		}

		// The unfused path goes through nn.Linear.
		t.Setenv("LIGHT_H3_UNFUSED", "1")
		un := h3RunWide(t, m)
		t.Setenv("LIGHT_H3_UNFUSED", "")
		if r := h3RelL2(un, nat); r > c.native {
			t.Errorf("%s native: unfused differs from fused by %.3g", c.name, r)
		}
	}
}

// KeepWide layers and short inputs never round their activations.
func TestNativeFPStaysOff(t *testing.T) {
	defer nn.SetNativeFP(false)
	w, err := tensor.Zeros(dtype.F8E4M3, []int{64, 64}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	l, err := nn.NewLinearPlaceholder(64, 64, false, device.CPU())
	if err == nil {
		err = l.SetWeight(w)
	}
	if err != nil {
		t.Fatal(err)
	}
	l.F8WeightOnly = true
	on := func(m int) bool { _, ok := l.NativeFormat(m); return ok }
	if on(64) {
		t.Error("on by default")
	}
	nn.SetNativeFP(true)
	if !on(64) || on(4) {
		t.Errorf("64 rows %v, 4 rows %v", on(64), on(4))
	}
	l.KeepWide = true
	if on(64) {
		t.Error("a KeepWide layer runs natively")
	}
}

// nfWideWan writes wan-tiny's transformer with random weights at sizes NVFP4
// takes: 2 heads of 64, a feed-forward of 256.
func nfWideWan(t *testing.T) string {
	t.Helper()
	const src = "testdata/wan-tiny/transformer"
	files, err := filepath.Glob(src + "/*.safetensors")
	if err != nil || len(files) == 0 {
		t.Fatal("no wan-tiny weights", err)
	}
	hf, _, err := safetensors.LoadFiles(files, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(src + "/config.json")
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	D, F := int(cfg["num_attention_heads"].(float64)*cfg["attention_head_dim"].(float64)), int(cfg["ffn_dim"].(float64))
	cfg["num_attention_heads"], cfg["attention_head_dim"], cfg["ffn_dim"] = 2, 64, 256
	rng := rand.New(rand.NewPCG(21, 22))
	out := map[string]*tensor.Tensor{}
	for _, k := range slices.Sorted(maps.Keys(hf)) {
		x := hf[k]
		shape, n := x.Shape().Dims(), 1
		for i, d := range shape {
			switch d {
			case D:
				shape[i] = 128
			case F:
				shape[i] = 256
			case 6 * D:
				shape[i] = 6 * 128
			}
			n *= shape[i]
		}
		v := make([]float32, n)
		for i := range v {
			switch {
			case strings.Contains(k, "norm") && strings.HasSuffix(k, ".weight"):
				v[i] = float32(1 + 0.1*rng.NormFloat64())
			case len(shape) == 2:
				v[i] = float32(0.6 / math.Sqrt(float64(shape[1])) * rng.NormFloat64())
			default:
				v[i] = float32(0.1 * rng.NormFloat64())
			}
		}
		if out[k], err = tensor.New(v, shape, device.CPU()); err != nil {
			t.Fatal(err)
		}
	}
	dir := testtmp.Dir(t)
	if raw, err = json.Marshal(cfg); err == nil {
		err = os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644)
	}
	if err != nil {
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
	return dir
}

// Wan with an NVFP4 transformer: near the 16-bit model widened and native,
// streamed blocks equal to resident ones; on CUDA the fused path too.
func TestWanNVFP4(t *testing.T) {
	defer nn.SetNativeFP(false)
	src := nfWideWan(t)
	dir4 := nvfp4Dir(t, src, "WanTransformer3DModel")
	cfg, err := ReadWanConfig(src)
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	x0, err := tensor.Rand(dtype.F32, []int{1, cfg.InChannels, 3, 8, 12}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	txt0, err := tensor.Rand(dtype.F32, []int{1, 16, cfg.TextDim}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, dev := range devs {
		run := func(dir string, o WanTransformerLoadOptions) []float32 {
			t.Helper()
			var m *WanTransformer
			if err := nn.WithWeightStorage16Mixed(dtype.BF16, func() (err error) {
				m, err = LoadWanTransformerOpts(dir, dev, o)
				return
			}); err != nil {
				t.Fatal(err)
			}
			if dir == dir4 && len(m.Blocks) > 0 && m.Blocks[0].FF1.WFP4 == nil {
				t.Fatal("the feed-forward weight is not NVFP4")
			}
			x, err := x0.To(dev)
			if err != nil {
				t.Fatal(err)
			}
			txt, err := txt0.To(dev)
			if err != nil {
				t.Fatal(err)
			}
			y, err := m.Forward(x, []float32{900}, txt)
			if err != nil {
				t.Fatal(err)
			}
			if device.IsCUDA(dev) && dir == dir4 {
				h, err := tensor.Zeros(dtype.F32, []int{1, 72, cfg.inner()}, dev)
				if err != nil {
					t.Fatal(err)
				}
				if dt, ok := m.fusedDType(h); !ok || dt != dtype.BF16 {
					t.Errorf("the fused path does not run (%v %v)", dt, ok)
				}
			}
			return h3F32(t, y)
		}
		base := run(src, WanTransformerLoadOptions{})
		keep := WanTransformerLoadOptions{KeepFP8: true}
		var wide []float32
		for _, native := range []bool{false, true} {
			nn.SetNativeFP(native)
			got := run(dir4, keep)
			r := h3RelL2(got, base)
			t.Logf("%v, native %v: relative L2 %.3g from the 16-bit model", dev, native, r)
			if r == 0 || r > 0.2 {
				t.Errorf("%v, native %v: relative L2 %.3g from the 16-bit model", dev, native, r)
			}
			st := run(dir4, WanTransformerLoadOptions{KeepFP8: true, Stream: true, Resident: 1})
			if r := h3RelL2(st, got); r > 1e-6 {
				t.Errorf("%v, native %v: streamed blocks differ by %.3g", dev, native, r)
			}
			if !native {
				wide = got
			} else if h3RelL2(got, wide) == 0 && ops.NativeFPOK(dev, true, 64, 64, 64) {
				// Without NVFP4 tensor cores (CUDA below 10.0) native is widened.
				t.Errorf("%v: native equals widened", dev)
			}
		}
		nn.SetNativeFP(false)
	}
}
