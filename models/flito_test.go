package models

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestFLiToTinyMatchesRelease checks the encoder and generator against
// scripts/verify/ref_flito.py, which runs the release's own
// MultiHeadFullSelfDiffusionTransformer on seeded tiny weights.
func TestFLiToTinyMatchesRelease(t *testing.T) {
	const dir = "testdata/flito-tiny"
	var c struct {
		NumLatent  int     `json:"num_latent"`
		DimLatent  int     `json:"dim_latent"`
		DimHidden  int     `json:"dim_hidden"`
		NumHeads   int     `json:"num_heads"`
		Blocks     int     `json:"blocks"`
		TimeTokens int     `json:"time_tokens"`
		DimCond    int     `json:"dim_cond"`
		Mean       float32 `json:"latent_mean"`
		Std        float32 `json:"latent_std"`
		VBlocks    int     `json:"voxel_blocks"`
		VSelf      int     `json:"voxel_self"`
		VHeads     int     `json:"voxel_heads"`
	}
	raw, err := os.ReadFile(dir + "/case.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	cpu := device.CPU()
	w, _, err := safetensors.LoadFiles([]string{dir + "/flito.safetensors"}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "/case.safetensors"}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	dino, err := LoadDINOv2(dir+"/dino", cpu)
	if err != nil {
		t.Fatal(err)
	}
	cfg := FLiToGenConfig{NumLatent: c.NumLatent, DimLatent: c.DimLatent, DimHidden: c.DimHidden, NumHeads: c.NumHeads,
		DimCond: c.DimCond, TimeTokens: [3]int{c.TimeTokens, c.TimeTokens, c.TimeTokens}, LatentMean: c.Mean, LatentStd: c.Std}
	enc, gen, err := LoadFLiToFromTensors(w, dino, cfg, "velocity_estimator_ema.module.", c.Blocks, cpu)
	if err != nil {
		t.Fatal(err)
	}
	check := func(name string, got *tensor.Tensor, bar float64) {
		t.Helper()
		g, err := got.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		want := tensor.MustSlice[float32](ref[name])
		gv := tensor.MustSlice[float32](g)
		if len(gv) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(gv), len(want))
		}
		rel, mx := relErr(gv, want)
		t.Logf("%s: rel %.2e, max %.2e", name, rel, mx)
		if rel > bar {
			t.Errorf("%s: rel %.3g > %.3g", name, rel, bar)
		}
	}
	cond, err := enc.Encode(ref["rgb"], ref["alpha"])
	if err != nil {
		t.Fatal(err)
	}
	check("cond", cond, 1e-4)
	u, err := gen.Forward(ref["x"], 0, 1, ref["cond"])
	if err != nil {
		t.Fatal(err)
	}
	check("call", u, 1e-5)
	s, err := gen.Sample(ref["x"], ref["cond"], 2)
	if err != nil {
		t.Fatal(err)
	}
	check("sample2", s, 1e-5)
	vox, err := loadFLiToVoxelDecoder(func(n string) (*tensor.Tensor, error) {
		t, ok := w[n]
		if !ok {
			return nil, os.ErrNotExist
		}
		return t, nil
	}, "pretrained_tokenizer.voxel_decoder.", c.VBlocks, c.VSelf, c.VHeads, cpu)
	if err != nil {
		t.Fatal(err)
	}
	ss, err := vox.Forward(ref["sample2"])
	if err != nil {
		t.Fatal(err)
	}
	check("ss_latent", ss, 1e-5)
}
