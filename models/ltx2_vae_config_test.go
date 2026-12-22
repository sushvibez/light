package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
)

// Lightricks/LTX-2's vae/config.json has no upsample_type /
// downsample_type: the loader takes diffusers' defaults instead of indexing
// an empty list (it panicked on the real checkpoint).
func TestLTX2VAEConfigDefaults(t *testing.T) {
	src := testfix.Path("../diffusion/testdata/ltx2-tiny-pipe/vae")
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Skip(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	delete(m, "upsample_type")
	delete(m, "downsample_type")
	dir := testtmp.Dir(t)
	out, _ := json.Marshal(m)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), out, 0o644); err != nil {
		t.Fatal(err)
	}
	w, err := os.ReadFile(filepath.Join(src, "diffusion_pytorch_model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "diffusion_pytorch_model.safetensors"), w, 0o644); err != nil {
		t.Fatal(err)
	}
	v, err := LoadLTX2VAE(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(v.Cfg.UpsampleType, []string{"spatiotemporal", "spatiotemporal", "spatiotemporal"}) ||
		v.Cfg.DownsampleType[0] != "spatial" {
		t.Errorf("defaults: up %v, down %v", v.Cfg.UpsampleType, v.Cfg.DownsampleType)
	}
}
