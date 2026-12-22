package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var mingDir = testfix.Path("../diffusion/testdata/ming-image-tiny")

func mingRef(t *testing.T) map[string]*tensor.Tensor {
	t.Helper()
	r, _, err := safetensors.LoadFiles([]string{filepath.Join(mingDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// mingDrift is how far the reference itself moves at BF16, by output.
func mingDrift(t *testing.T) map[string]float64 {
	t.Helper()
	var r struct {
		Drift map[string]float64 `json:"bf16_drift"`
	}
	b, err := os.ReadFile(filepath.Join(mingDir, "ref.json"))
	if err == nil {
		err = json.Unmarshal(b, &r)
	}
	if err != nil {
		t.Fatal(err)
	}
	return r.Drift
}

func mingDiff(t *testing.T, what string, got, want *tensor.Tensor, tol float64) {
	t.Helper()
	g, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	a, b := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
	if len(a) != len(b) {
		t.Fatalf("%s: %v, want %v", what, got.Shape(), want.Shape())
	}
	d, top := 0.0, 0.0
	for i := range a {
		d, top = math.Max(d, math.Abs(float64(a[i]-b[i]))), math.Max(top, math.Abs(float64(b[i])))
	}
	t.Logf("%s: max diff %.3g of %.3g", what, d, top)
	if !(d <= tol) {
		t.Errorf("%s differs from the reference by %.3g (tolerance %.3g)", what, d, tol)
	}
}

func mingDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// The language model's hidden states (two routers, learnable tokens, video
// RoPE), the connector and the projections of a tiny Ming-Image checkpoint
// against the reference, streamed and resident, at F32 and BF16 storage.
func TestMingConditionsMatchReference(t *testing.T) {
	testfix.Need(t)
	r, drift := mingRef(t), mingDrift(t)
	repo := filepath.Join(mingDir, "repo")
	for _, dev := range mingDevices() {
		for _, c := range []struct {
			name     string
			bf16     bool
			resident bool
			slots    int
		}{{"f32", false, false, 0}, {"resident", false, true, 0}, {"one expert at a time", false, false, 1}, {"bf16", true, false, 0}} {
			t.Run(fmt.Sprintf("%v/%s", dev, c.name), func(t *testing.T) {
				var enc *MingEncoder
				var proj *MingProjector
				var conn *Llama
				load := func() (err error) {
					if enc, err = LoadMingEncoder(filepath.Join(repo, "mllm"), dev, MingEncoderOptions{Resident: c.resident, ExpertSlots: c.slots}); err != nil {
						return err
					}
					if conn, err = LoadCausalLMFromHFOpts(filepath.Join(repo, "connector"), dev, dtype.F32, CausalLMOptions{Layers: 1 << 20}); err != nil {
						return err
					}
					proj, err = LoadMingProjector(filepath.Join(repo, "mlp"), enc.Cfg.HiddenSize, conn.Cfg.HiddenSize, dev)
					return err
				}
				run, want := load, ""
				tol := func(string) float64 { return 2e-5 }
				if c.bf16 { // the F32 connector and projections are rounded
					run, want = func() error { return nn.WithWeightStorage16Mixed(dtype.BF16, load) }, "bf16."
					if device.IsCUDA(dev) { // BF16 compute, as the reference's
						tol = func(n string) float64 { return 2 * drift[n] }
					}
				}
				if err := run(); err != nil {
					t.Fatal(err)
				}
				states, query, e := enc.HiddenStates(tensor.MustSlice[int64](r["ids"]), proj.Query, proj.Cfg.Layers)
				if e != nil {
					t.Fatal(e)
				}
				for i, s := range states { // the reference has them side by side
					w, err := r["states"].Narrow(1, i*enc.Cfg.HiddenSize, enc.Cfg.HiddenSize)
					if err == nil {
						w, err = w.Contiguous()
					}
					if err != nil {
						t.Fatal(err)
					}
					mingDiff(t, fmt.Sprintf("hidden state %d", proj.Cfg.Layers[i]), s, w, tol("states"))
				}
				mingDiff(t, "learnable tokens", query, r["query"], tol("query"))
				c1, c2, e := proj.Conditions(conn, states, query)
				if e != nil {
					t.Fatal(e)
				}
				mingDiff(t, "connector condition", c1, r[want+"cond1"], tol("cond1"))
				mingDiff(t, "prompt condition", c2, r[want+"cond2"], tol("cond2"))
				loads := enc.Loads
				if _, _, e = enc.HiddenStates(tensor.MustSlice[int64](r["ids"]), proj.Query, []int{0}); e != nil {
					t.Fatal(e)
				}
				if c.resident != (enc.Loads == loads) {
					t.Errorf("a second prompt read %d experts after %d (resident %v)", enc.Loads-loads, loads, c.resident)
				}
			})
		}
	}
}

// One call of the transformer (masked padding, projected prompt states
// behind the embedded ones) against the reference.
func TestMingTransformerMatchesReference(t *testing.T) {
	testfix.Need(t)
	r := mingRef(t)
	for _, dev := range mingDevices() {
		m, err := LoadZImageTransformer(filepath.Join(mingDir, "repo", "transformer"), dev)
		if err != nil {
			t.Fatal(err)
		}
		to := func(n string) *tensor.Tensor {
			x, err := r[n].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return x
		}
		out, err := m.ForwardWith(to("dit.x"), to("cond1"), to("cond2"), 0.3)
		if err != nil {
			t.Fatal(err)
		}
		mingDiff(t, fmt.Sprintf("%v: transformer", dev), out, r["dit.out"], 2e-5)
	}
}

// A layer-decomposition checkpoint and other language models are refused.
func TestMingRefusesOtherCheckpoints(t *testing.T) {
	testfix.Need(t)
	edit := func(sub, from, to string) string {
		dir := testtmp.Dir(t)
		if err := os.CopyFS(dir, os.DirFS(filepath.Join(mingDir, "repo", sub))); err != nil {
			t.Fatal(err)
		}
		f := filepath.Join(dir, "config.json")
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		s := strings.Replace(string(b), from, to, 1)
		if s == string(b) || !json.Valid([]byte(s)) {
			t.Fatalf("%s: no %s", sub, from)
		}
		if err := os.WriteFile(f, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	_, e1 := LoadZImageTransformer(edit("transformer", `"multi_frame_output": false`, `"multi_frame_output": true`), device.CPU())
	_, e2 := LoadMingEncoder(edit("mllm", `"MultiRouter"`, `"topN"`), device.CPU(), MingEncoderOptions{})
	_, e3 := LoadMingEncoder(edit("mllm", `bailingmm_moe_v2_lite`, `qwen3`), device.CPU(), MingEncoderOptions{})
	_, e4 := ReadMingProjectorConfig(edit("mlp", `"connector_norm": false`, `"connector_norm": true`))
	if errs := []error{e1, e2, e3, e4}; slices.Contains(errs, nil) {
		t.Errorf("accepted: %v", errs)
	}
}
