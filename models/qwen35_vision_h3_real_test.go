package models

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestQwen3VLVisionH3RealMatchesTransformers runs MiniMax-H3's Qwen3-VL-32B
// vision tower on its real weights against transformers
// (scripts/verify/ref_qwen3vl_vision_h3.py): the merged image features and
// the three deepstack features for the same pixel patches. LIGHT_H3_VISION_DIR
// is the folder with config.json and the vision shard, LIGHT_H3_VISION_REF
// the reference file. CUDA when present, else the CPU.
func TestQwen3VLVisionH3RealMatchesTransformers(t *testing.T) {
	dir, refPath := os.Getenv("LIGHT_H3_VISION_DIR"), os.Getenv("LIGHT_H3_VISION_REF")
	if dir == "" || refPath == "" {
		t.Skip("LIGHT_H3_VISION_DIR or LIGHT_H3_VISION_REF not set")
	}
	ref, _, err := safetensors.LoadFiles([]string{refPath}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		dev = device.CPU()
	}
	v, err := LoadQwen35VisionFromHF(filepath.Clean(dir), dev)
	if err != nil {
		t.Fatal(err)
	}
	g := tensor.MustSlice[int64](ref["grid"])
	grid := [3]int{int(g[0]), int(g[1]), int(g[2])}
	px, err := ref["pixel_values"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	f, deep, err := v.ForwardDeepstack(px, [][3]int{grid})
	if err != nil {
		t.Fatal(err)
	}
	cmp := func(name string, got, want *tensor.Tensor) {
		c, err := got.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		gv, wv := tensor.MustSlice[float32](c), tensor.MustSlice[float32](want)
		if len(gv) != len(wv) {
			t.Fatalf("%s: %v, want %v", name, got.Shape(), want.Shape())
		}
		var d2, w2, md float64
		for i := range gv {
			d := float64(gv[i] - wv[i])
			d2, w2, md = d2+d*d, w2+float64(wv[i])*float64(wv[i]), math.Max(md, math.Abs(d))
		}
		rel := math.Sqrt(d2 / w2)
		t.Logf("%s %v: relative RMS %.3g, max |diff| %.3g", name, got.Shape(), rel, md)
		if rel > 1e-3 {
			t.Errorf("%s: relative RMS %.3g", name, rel)
		}
	}
	cmp("features", f, ref["features"])
	for i, d := range deep {
		want, ok := ref["deep"+string(rune('0'+i))]
		if !ok {
			t.Fatalf("reference has no deep%d", i)
		}
		cmp("deep"+string(rune('0'+i)), d, want)
	}
}
