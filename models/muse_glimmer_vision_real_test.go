package models

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Stage-by-stage comparison of the Muse Glimmer 1.5 image tower (F32) with
// the reference's F32 run (ref_muse_glimmer_15_image_real.py writes
// stages.safetensors). LIGHT_MUSE15_REF names the folder;
// LIGHT_MUSE15_DEVICE=cuda runs on the GPU, otherwise the CPU.
func TestMuseGlimmer15RealVisionStages(t *testing.T) {
	dir := os.Getenv("LIGHT_MUSE15_REF")
	if dir == "" {
		t.Skip("LIGHT_MUSE15_REF not set")
	}
	var ref struct {
		Repo string
		Grid [3]int
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if os.Getenv("LIGHT_MUSE15_DEVICE") == "cuda" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	v, err := LoadMuseGlimmerVisionFromHF(ref.Repo, dev)
	if err != nil {
		t.Fatal(err)
	}
	stages, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "stages.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	v.Trace = func(name string, x *tensor.Tensor) {
		want, ok := stages[name]
		if !ok {
			return
		}
		c, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		g, w := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		museReportRows(t, name, g, w, x.Dim(x.Rank()-1))
	}
	b, err := os.ReadFile(filepath.Join(dir, "pixels.f32"))
	if err != nil {
		t.Fatal(err)
	}
	px := make([]float32, len(b)/4)
	for i := range px {
		px[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	pt, err := tensor.New(px, []int{len(px) / v.Cfg.PatchDim(), v.Cfg.PatchDim()}, dev)
	if err != nil {
		t.Fatal(err)
	}
	f, err := v.Forward(pt, [][3]int{ref.Grid})
	if err != nil {
		t.Fatal(err)
	}
	c, err := f.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	b, err = os.ReadFile(filepath.Join(dir, "features.f32"))
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, len(b)/4)
	for i := range want {
		want[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	museReportRows(t, "features", tensor.MustSlice[float32](c), want, c.Dim(1))
}

// museReportRows logs the overall relative error and the per-row spread.
func museReportRows(t *testing.T, name string, got, want []float32, D int) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: %d values, reference %d", name, len(got), len(want))
		return
	}
	var num, den float64
	var rows []float64
	for r := 0; r*D < len(got); r++ {
		var n, d float64
		for j := r * D; j < (r+1)*D; j++ {
			e := float64(got[j]) - float64(want[j])
			n += e * e
			d += float64(want[j]) * float64(want[j])
		}
		num, den = num+n, den+d
		rows = append(rows, math.Sqrt(n/max(d, 1e-30)))
	}
	worst := 0
	for i, r := range rows {
		if r > rows[worst] {
			worst = i
		}
	}
	s := append([]float64(nil), rows...)
	sort.Float64s(s)
	t.Logf("%-9s rel %.2e | rows: median %.2e p90 %.2e max %.2e (row %d of %d)", name, math.Sqrt(num/max(den, 1e-30)),
		s[len(s)/2], s[len(s)*9/10], s[len(s)-1], worst, len(rows))
}
