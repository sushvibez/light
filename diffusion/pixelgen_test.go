package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestPixelGenMatchesReference runs PixelGen's tiny random pipelines
// (scripts/verify/ref_pixelgen.py: PixelGen's own JiT and JiT_T2I, a tiny
// Qwen3Model, PixelGen's own samplers) on CPU and WebGPU: the transformer
// forwards, the text features (with and without real tokens), and whole
// runs with the Heun, Euler and Adams solvers under guidance intervals.
func TestPixelGenMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/pixelgen-tiny/")
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]struct {
		Steps     int
		Guidance  float64
		Interval  []float64
		Label     int
		Solver    string
		Timeshift float64
		Pad       int64
		Valid     int
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cmp := func(t *testing.T, name string, got, want *tensor.Tensor, tol float64) {
		t.Helper()
		g, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if g.NumElements() != want.NumElements() {
			t.Fatalf("%s: shape %v, want %v", name, g.Shape(), want.Shape())
		}
		gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
		md := 0.0
		for i := range gv {
			md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	floats := func(name string) []float32 { return tensor.MustSlice[float32](ref[name]) }
	for _, dev := range devs {
		for _, name := range []string{"c2i", "c2i-b"} {
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				p, err := LoadPixelGen(dir+name, dev, PixelGenLoadOptions{})
				if err != nil {
					t.Fatal(err)
				}
				x, err := ref[name+".fwd.x"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				var labels []int
				for _, v := range floats(name + ".fwd.y") {
					labels = append(labels, int(v))
				}
				out, err := p.Transformer.ForwardClass(x, floats(name+".fwd.t"), labels)
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "forward", out, ref[name+".fwd.out"], 1e-4)
				c := cases[name]
				if p.Scheduler.Solver != c.Solver {
					t.Fatalf("solver %q, want %q", p.Scheduler.Solver, c.Solver)
				}
				s, err := p.Sample(PixelGenOptions{Class: c.Label, Steps: c.Steps, Guidance: c.Guidance,
					GuidanceMin: c.Interval[0], GuidanceMax: c.Interval[1], Timeshift: c.Timeshift, Noise: ref[name+".noise"]})
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "sample", s, ref[name+".sample"], 2e-4)
			})
		}
		t.Run(dev.String()+"/t2i", func(t *testing.T) {
			p, err := LoadPixelGen(dir+"t2i", dev, PixelGenLoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			c := cases["t2i"]
			p.PadID = c.Pad
			var ids []int64
			for _, v := range floats("t2i.ids")[:c.Valid] {
				ids = append(ids, int64(v))
			}
			yc, err := p.EncodeIDs(ids)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "text features", yc, ref["t2i.cond"], 1e-4)
			yu, err := p.EncodeIDs(nil)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "empty prompt features", yu, ref["t2i.uncond"], 1e-4)
			x, err := ref["t2i.fwd.x"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			y, err := tensor.New(append(append([]float32(nil), floats("t2i.cond")...), floats("t2i.uncond")...),
				[]int{2, ref["t2i.cond"].Dim(1), ref["t2i.cond"].Dim(2)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			out, err := p.Transformer.ForwardText(x, floats("t2i.fwd.t"), y)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "forward", out, ref["t2i.fwd.out"], 1e-4)
			s, err := p.Sample(PixelGenOptions{PromptIDs: ids, NegativeIDs: []int64{}, Steps: c.Steps, Guidance: c.Guidance,
				GuidanceMin: c.Interval[0], GuidanceMax: c.Interval[1], Timeshift: c.Timeshift, Noise: ref["t2i.noise"]})
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "sample", s, ref["t2i.sample"], 2e-4)
		})
	}
}
