package models

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestFLiToFMTinyMatchesRelease checks the flow-matching generator and its
// samplers against scripts/verify/ref_flito_fm.py: the release's
// dit.DiffusionTransformer on seeded tiny weights, one forward with and
// without the image tokens, 3 Heun steps with CFG 3 and 2 Euler steps
// without, through the release's odelibs.ode_solvers.
func TestFLiToFMTinyMatchesRelease(t *testing.T) {
	const dir = "testdata/flito-tiny"
	var c struct {
		NumLatent int     `json:"num_latent"`
		DimLatent int     `json:"dim_latent"`
		DimHidden int     `json:"dim_hidden"`
		NumHeads  int     `json:"num_heads"`
		Blocks    int     `json:"blocks"`
		TEps      float32 `json:"t_eps"`
		Mean      float32 `json:"latent_mean"`
		Std       float32 `json:"latent_std"`
	}
	raw, err := os.ReadFile(dir + "/fm_case.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	cpu := device.CPU()
	w, _, err := safetensors.LoadFiles([]string{dir + "/fm.safetensors"}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "/fm_case.safetensors"}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	cfg := FLiToFMConfig{NumLatent: c.NumLatent, DimLatent: c.DimLatent, DimHidden: c.DimHidden, NumHeads: c.NumHeads,
		TEps: c.TEps, LatentMean: c.Mean, LatentStd: c.Std}
	g, err := loadFLiToFMGenerator(cfg, func(n string) (*tensor.Tensor, error) {
		t, ok := w[n]
		if !ok {
			return nil, os.ErrNotExist
		}
		return t, nil
	}, "velocity_estimator_ema.module.", c.Blocks, cpu)
	if err != nil {
		t.Fatal(err)
	}
	check := func(name string, got *tensor.Tensor, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		h, err := flitoHost(got)
		if err != nil {
			t.Fatal(err)
		}
		want := tensor.MustSlice[float32](ref[name])
		if len(h) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(h), len(want))
		}
		rel, mx := relErr(h, want)
		t.Logf("%s: rel %.2e, max %.2e", name, rel, mx)
		if rel > 1e-5 {
			t.Errorf("%s: rel %.3g > 1e-5", name, rel)
		}
	}
	yc, err := g.EmbedCond(ref["cond"], false)
	if err != nil {
		t.Fatal(err)
	}
	yu, err := g.EmbedCond(ref["cond"], true)
	if err != nil {
		t.Fatal(err)
	}
	v, err := g.Velocity(ref["x"], 0.3, yc)
	check("call", v, err)
	v, err = g.Velocity(ref["x"], 0.3, yu)
	check("call_uncond", v, err)
	s, err := g.Sample(ref["x"], ref["cond"], FLiToSampler{Method: "heun", Steps: 3, CFGScale: 3})
	check("heun3_cfg3", s, err)
	s, err = g.Sample(ref["x"], ref["cond"], FLiToSampler{Method: "euler", Steps: 2, CFGScale: 1})
	check("euler2", s, err)
}
