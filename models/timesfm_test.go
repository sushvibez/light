package models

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

// TestTimesFMMatchesReference forecasts with tiny random TimesFM 2.5 and
// 2.0 models against google-research/timesfm's own 2.5 module and
// transformers' TimesFmModelForPrediction (scripts/verify/ref_timesfm.py):
// point and quantile forecasts with horizons past one output patch
// (autoregressive decoding), padding, truncation, missing values and every
// 2.5 forecasting flag. The 2.5 weights load under the official and the
// transformers names. CPU and WebGPU.
func TestTimesFMMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/timesfm-tiny/")
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta map[string]map[string]any
	if err := json.Unmarshal(raw, &meta); err != nil {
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
	flag := func(c map[string]any, k string) bool { b, _ := c[k].(bool); return b }
	num := func(c map[string]any, k string) int { f, _ := c[k].(float64); return int(f) }
	cmp := func(t *testing.T, what string, got []float32, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
		}
		md, scale := 0.0, 1.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
			scale = math.Max(scale, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max diff %.3g (scale %.3g)", what, md, scale)
		if md > 5e-5*scale {
			t.Errorf("%s differs by %.3g (scale %.3g)", what, md, scale)
		}
	}
	for _, dev := range devs {
		models := map[string]*TimesFM{}
		for k, f := range map[string]string{"v25": "v25.safetensors", "v25_hf": "v25_hf.safetensors", "v20": "v20.safetensors"} {
			m, err := LoadTimesFM(dir+f, dev)
			if err != nil {
				t.Fatal(err)
			}
			models[k] = m
		}
		if m := models["v25"]; m.Version != 25 || m.Patch != 8 || m.OutPatch != 16 || m.QuantileLen != 48 {
			t.Fatalf("v25: version %d, patch %d, output patch %d, quantile length %d", m.Version, m.Patch, m.OutPatch, m.QuantileLen)
		}
		if m := models["v20"]; m.Version != 20 || m.Patch != 8 || m.OutPatch != 16 || m.Context != 64 {
			t.Fatalf("v20: version %d, patch %d, output patch %d, context %d", m.Version, m.Patch, m.OutPatch, m.Context)
		}
		for name, c := range meta {
			kinds := []string{c["model"].(string)}
			if kinds[0] == "v25" {
				kinds = append(kinds, "v25_hf")
			}
			for _, kind := range kinds {
				t.Run(dev.String()+"/"+kind+"/"+name, func(t *testing.T) {
					m := models[kind]
					in := tensor.MustSlice[float32](ref[name+".input"])
					series := make([]float64, len(in))
					for i, v := range in {
						series[i] = float64(v)
					}
					o := TimesFMOptions{Horizon: num(c, "horizon"), Context: num(c, "context"), Freq: num(c, "freq"),
						NormalizeInputs: flag(c, "normalize"), FlipInvariance: flag(c, "flip"), InferPositive: flag(c, "positive"),
						ContinuousQuantiles: flag(c, "continuous"), FixQuantileCrossing: flag(c, "fix_crossing")}
					out, err := m.Forecast([][]float64{series}, o)
					if err != nil {
						t.Fatal(err)
					}
					f := out[0]
					cmp(t, "point", f.Point, tensor.MustSlice[float32](ref[name+".point"]))
					var q []float32
					for _, r := range f.Quantiles {
						q = append(q, r...)
					}
					cmp(t, "quantiles", q, tensor.MustSlice[float32](ref[name+".quantiles"]))
				})
			}
		}
	}
}
