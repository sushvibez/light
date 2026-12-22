package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var tvDetTinyDir = testfix.Path("testdata/tv-det-tiny")

// tvDetManifest lists the reduced models of
// scripts/verify/ref_torchvision_det.py with their kind.
func tvDetManifest(t *testing.T, kind string) []string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(tvDetTinyDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var names, out []string
	if err := json.Unmarshal(raw, &names); err != nil {
		t.Fatal(err)
	}
	for _, n := range names {
		var ref struct{ Kind string }
		raw, err := os.ReadFile(filepath.Join(tvDetTinyDir, n+".json"))
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &ref); err != nil {
			t.Fatal(err)
		}
		if ref.Kind == kind {
			out = append(out, n)
		}
	}
	return out
}

// tvDetRefTensors reads <name>.ref.safetensors (torchvision's outputs) as
// host F32 slices.
func tvDetRefTensors(t *testing.T, name string) map[string][]float32 {
	t.Helper()
	ts, _, err := safetensors.LoadFiles([]string{filepath.Join(tvDetTinyDir, name+".ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out := map[string][]float32{}
	for k, v := range ts {
		c, err := v.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		out[k] = tensor.MustSlice[float32](c)
	}
	return out
}

// Every reduced segmentation model (FCN, DeepLab v3 on dilated ResNets and
// MobileNet v3, LRASPP; auxiliary heads present in the weights) against
// torchvision's result["out"], on CPU and WebGPU.
func TestTorchvisionSegmentationTinyMatchesTorchvision(t *testing.T) {
	testfix.Need(t)
	for _, name := range tvDetManifest(t, "segmentation") {
		t.Run(name, func(t *testing.T) {
			var ref struct {
				Arch       string
				InputShape []int `json:"input_shape"`
				Classes    int
			}
			raw, err := os.ReadFile(filepath.Join(tvDetTinyDir, name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			want := tvDetRefTensors(t, name)["out"]
			for _, dev := range tvDevices() {
				t.Run(fmt.Sprint(dev), func(t *testing.T) {
					s, err := LoadTorchvisionSegmentation(ref.Arch, filepath.Join(tvDetTinyDir, name+".safetensors"), dev)
					if err != nil {
						t.Fatal(err)
					}
					if s.Classes != ref.Classes {
						t.Fatalf("%d classes, want %d", s.Classes, ref.Classes)
					}
					x, err := tensor.New(tvTinyInput(ref.InputShape), ref.InputShape, dev)
					if err != nil {
						t.Fatal(err)
					}
					t0 := time.Now()
					y, err := s.Forward(x)
					if err != nil {
						t.Fatal(err)
					}
					if y, err = y.To(device.CPU()); err == nil {
						y, err = y.Contiguous()
					}
					if err != nil {
						t.Fatal(err)
					}
					got := tensor.MustSlice[float32](y)
					if len(got) != len(want) {
						t.Fatalf("%d logits (%v), want %d", len(got), y.Shape(), len(want))
					}
					d := tvLogitsDiff(got, want)
					t.Logf("%s: max diff %.3g (relative to max(1, |logit|)) in %v", ref.Arch, d, time.Since(t0).Round(time.Millisecond))
					if d > 1e-4 {
						t.Errorf("logits differ by %.3g", d)
					}
				})
			}
		})
	}
}
