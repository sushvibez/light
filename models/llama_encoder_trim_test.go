package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// A text encoder trimmed as make_flux2_encoder_fp8_real.py trims it (the
// first 2 of 3 decoder layers kept, config.json still saying 3, plus
// light_kept_layers) gives the untrimmed model's hidden states 0..2 (no
// final norm on layer 2: it is not the checkpoint's last), and asking it
// for layer 3 is a clear error instead of a missing tensor.
func TestEncoderTrimmedCheckpoint(t *testing.T) {
	testfix.Need(t)
	src := testfix.Path("../diffusion/testdata/zimage-tiny-pipe/text_encoder")
	cpu := device.CPU()
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(src, "model.safetensors")}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]*tensor.Tensor{}
	for k, v := range hf {
		if m := decoderLayerKey.FindStringSubmatch(k); (m != nil && m[1] == "2") || strings.HasPrefix(k, "lm_head.") {
			continue
		}
		out[k] = v
	}
	dir := testtmp.Dir(t)
	f, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, out, map[string]string{"format": "pt"}); err != nil {
		t.Fatal(err)
	}
	f.Close()
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg["num_hidden_layers"].(float64) != 3 {
		t.Fatalf("fixture has %v layers, want 3", cfg["num_hidden_layers"])
	}
	cfg["light_kept_layers"] = 2
	if raw, err = json.Marshal(cfg); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	ids, err := tensor.New([]int64{3, 17, 42, 7, 99}, []int{1, 5}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	states := func(repo string, layers int) []*tensor.Tensor {
		t.Helper()
		m, err := LoadCausalLMFromHFOpts(repo, cpu, dtype.F32, CausalLMOptions{Layers: layers})
		if err != nil {
			t.Fatal(err)
		}
		if m.FullLayers() != 3 {
			t.Errorf("%s: full layers %d, want 3", repo, m.FullLayers())
		}
		hs, err := m.HiddenStates(ids, []int{0, 1, 2}, 0)
		if err != nil {
			t.Fatal(err)
		}
		return hs
	}
	full := states(src, 3)
	for _, got := range [][]*tensor.Tensor{states(src, 2), states(dir, 2)} {
		for k := range full {
			a, b := tensor.MustSlice[float32](full[k]), tensor.MustSlice[float32](got[k])
			md := 0.0
			for i := range a {
				md = math.Max(md, math.Abs(float64(a[i]-b[i])))
			}
			if md != 0 {
				t.Errorf("hidden state %d differs by %.3g", k, md)
			}
		}
	}
	_, err = LoadCausalLMFromHFOpts(dir, cpu, dtype.F32, CausalLMOptions{Layers: 3})
	if err == nil || !strings.Contains(err.Error(), "first 2 of 3") {
		t.Errorf("layer 3 of a 2-layer trim: %v", err)
	}
}
