package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestPixelGenRealMatchesReference runs the released PixelGen weights
// (BiliSakura/PixelGen-diffusers: PixelGen-XL-16-256 class to image,
// PixelGen-XXL-16-512-t2i text to image) against PixelGen's own code from
// scripts/verify/ref_pixelgen_real.py (LIGHT_PIXELGEN_REF=<its out dir>), in
// F32 on CUDA when present (else the CPU): one transformer forward at two
// timesteps with and without the condition, the Qwen3 text features (xxl),
// and a whole sampler run from the same noise. Bars (relative RMS): 1e-3
// for the forward and the text features, 1e-2 for the sample.
func TestPixelGenRealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_PIXELGEN_REF")
	if dir == "" {
		t.Skip("LIGHT_PIXELGEN_REF not set (scripts/verify/ref_pixelgen_real.py)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]struct {
		Dir       string
		Kind      string
		Steps     int
		Guidance  float64
		Interval  []float64
		Label     int
		Solver    string
		Timeshift float64
		Pad       int64
		Valid     int
		Seconds   float64
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if device.CUDAAvailable() {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	rel := func(t *testing.T, name string, got, want *tensor.Tensor, bar float64) {
		t.Helper()
		g, err := got.To(device.CPU())
		if err == nil {
			g, err = g.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		if g.NumElements() != want.NumElements() {
			t.Fatalf("%s: shape %v, want %v", name, g.Shape(), want.Shape())
		}
		gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
		var d, w, md float64
		for i := range gv {
			e := float64(gv[i] - wv[i])
			d += e * e
			w += float64(wv[i]) * float64(wv[i])
			md = math.Max(md, math.Abs(e))
		}
		r := math.Sqrt(d / math.Max(w, 1e-30))
		t.Logf("REAL pixelgen %s on %v: rel RMS %.3g, max diff %.3g", name, dev, r, md)
		if r > bar {
			t.Errorf("%s: relative RMS %.3g above %.0e", name, r, bar)
		}
	}
	floats := func(name string) []float32 { return tensor.MustSlice[float32](ref[name]) }
	for _, name := range []string{"xl", "xxl"} {
		c, ok := cases[name]
		if !ok {
			continue
		}
		t.Run(name, func(t *testing.T) {
			p, err := LoadPixelGen(c.Dir, dev, PixelGenLoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			x, err := ref[name+".fwd.x"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			opts := PixelGenOptions{Steps: c.Steps, Guidance: c.Guidance, GuidanceMin: c.Interval[0],
				GuidanceMax: c.Interval[1], Timeshift: c.Timeshift, Solver: c.Solver, Noise: ref[name+".noise"]}
			if c.Kind == "c2i" {
				var labels []int
				for _, v := range floats(name + ".fwd.y") {
					labels = append(labels, int(v))
				}
				out, err := p.Transformer.ForwardClass(x, floats(name+".fwd.t"), labels)
				if err != nil {
					t.Fatal(err)
				}
				rel(t, name+" forward", out, ref[name+".fwd.out"], 1e-3)
				opts.Class = c.Label
			} else {
				p.PadID = c.Pad
				var ids []int64
				for _, v := range floats(name + ".ids")[:c.Valid] {
					ids = append(ids, int64(v))
				}
				yc, err := p.EncodeIDs(ids)
				if err != nil {
					t.Fatal(err)
				}
				rel(t, name+" text features", yc, ref[name+".cond"], 1e-3)
				yu, err := p.EncodeIDs(nil)
				if err != nil {
					t.Fatal(err)
				}
				rel(t, name+" empty prompt features", yu, ref[name+".uncond"], 1e-3)
				cu := append(append([]float32(nil), floats(name+".cond")...), floats(name+".uncond")...)
				y, err := tensor.New(cu, []int{2, ref[name+".cond"].Dim(1), ref[name+".cond"].Dim(2)}, dev)
				if err != nil {
					t.Fatal(err)
				}
				out, err := p.Transformer.ForwardText(x, floats(name+".fwd.t"), y)
				if err != nil {
					t.Fatal(err)
				}
				rel(t, name+" forward", out, ref[name+".fwd.out"], 1e-3)
				opts.PromptIDs, opts.NegativeIDs = ids, []int64{}
			}
			t0 := time.Now()
			s, err := p.Sample(opts)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: %d %s steps in %.2f s (reference %.2f s)", name, c.Steps, c.Solver, time.Since(t0).Seconds(), c.Seconds)
			rel(t, name+" sample", s, ref[name+".sample"], 1e-2)
		})
	}
}
