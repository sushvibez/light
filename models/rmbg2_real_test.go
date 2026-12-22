package models

import (
	"encoding/json"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestRMBG2RealMatchesReference replays scripts/verify/ref_rmbg2_real.py
// (briaai/RMBG-2.0's model card with its own birefnet.py, F32) with
// Light's BiRefNet on the CPU and, when present, CUDA: the sigmoid map of
// the reference's normalised 1024 x 1024 input, then the card's whole
// pipeline (RemoveBackground with RMBG set) on each photo against its
// alpha PNG. LIGHT_RMBG2_REPO overrides the checkpoint (a folder or file
// whose path names RMBG); LIGHT_RMBG2_CPU=0 skips the CPU run.
//
//	LIGHT_RMBG2_REF=<out>/rmbg2 go test ./models -run TestRMBG2RealMatchesReference -v -timeout 60m
//
// Bars (as for idol's BiRefNet on real weights): the map within 1e-2 max
// and 1e-4 mean |diff|; the 8-bit alpha within 3 levels everywhere.
func TestRMBG2RealMatchesReference(t *testing.T) {
	dir := os.Getenv("LIGHT_RMBG2_REF")
	if dir == "" {
		t.Skip("set LIGHT_RMBG2_REF to the folder of scripts/verify/ref_rmbg2_real.py")
	}
	var meta struct {
		Repo   string `json:"repo"`
		Images []struct {
			Name     string  `json:"name"`
			ForwardS float64 `json:"forward_s"`
		} `json:"images"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	path := os.Getenv("LIGHT_RMBG2_REPO")
	if path == "" {
		if path, err = repoFile(meta.Repo, "model.safetensors"); err != nil {
			t.Fatal(err)
		}
	}
	if !IsRMBG(path) {
		t.Fatalf("%s does not name RMBG: Light would run BiRefNet's patch order", path)
	}
	var devs []device.Device
	if os.Getenv("LIGHT_RMBG2_CPU") != "0" {
		devs = append(devs, device.CPU())
	}
	if device.CUDAAvailable() {
		if d, err := device.CUDA(0); err == nil {
			devs = append(devs, d)
		}
	}
	report := map[string]any{}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			t0 := time.Now()
			m, err := LoadBiRefNet(path, dev)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("loaded in %.1f s", time.Since(t0).Seconds())
			for _, im := range meta.Images {
				x, err := ref[im.Name+".input"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				t0 := time.Now()
				y, err := m.Forward(x)
				if err != nil {
					t.Fatal(err)
				}
				if y, err = y.To(device.CPU()); err != nil {
					t.Fatal(err)
				}
				fwd := time.Since(t0)
				got, want := tensor.MustSlice[float32](y), tensor.MustSlice[float32](ref[im.Name+".map"])
				if len(got) != len(want) {
					t.Fatalf("%s: map %v, reference %v", im.Name, y.Shape(), ref[im.Name+".map"].Shape())
				}
				md, sd := 0.0, 0.0
				for i := range got {
					d := math.Abs(float64(got[i] - want[i]))
					md, sd = math.Max(md, d), sd+d
				}
				mean := sd / float64(len(got))
				t.Logf("%s: forward %.2f s (reference %.2f s), map max diff %.3g, mean %.3g", im.Name, fwd.Seconds(), im.ForwardS, md, mean)
				if md > 1e-2 || mean > 1e-4 {
					t.Errorf("%s: map differs (max %.3g, mean %.3g)", im.Name, md, mean)
				}

				img := readPNG(t, filepath.Join(dir, im.Name+"_rgb.png"))
				alpha := readPNG(t, filepath.Join(dir, im.Name+"_alpha.png"))
				b := img.Bounds()
				w, h := b.Dx(), b.Dy()
				rgb := make([]float32, 3*w*h)
				for yy := range h {
					for xx := range w {
						c := color.NRGBAModel.Convert(img.At(b.Min.X+xx, b.Min.Y+yy)).(color.NRGBA)
						i := yy*w + xx
						rgb[i], rgb[w*h+i], rgb[2*w*h+i] = float32(c.R)/255, float32(c.G)/255, float32(c.B)/255
					}
				}
				t0 = time.Now()
				a, err := m.RemoveBackground(rgb, w, h)
				if err != nil {
					t.Fatal(err)
				}
				el := time.Since(t0)
				off, maxd := 0, 0
				ab := alpha.Bounds()
				for yy := range h {
					for xx := range w {
						g := color.GrayModel.Convert(alpha.At(ab.Min.X+xx, ab.Min.Y+yy)).(color.Gray)
						if d := int(a[yy*w+xx]) - int(g.Y); d != 0 {
							off++
							maxd = max(maxd, d, -d)
						}
					}
				}
				t.Logf("%s: remove background %.2f s, %d x %d alpha: %d values differ, max by %d", im.Name, el.Seconds(), w, h, off, maxd)
				if maxd > 3 {
					t.Errorf("%s: alpha differs by up to %d", im.Name, maxd)
				}
				report[dev.String()+"/"+im.Name] = map[string]any{"map_max": md, "map_mean": mean, "alpha_off": off,
					"alpha_max": maxd, "forward_s": fwd.Seconds(), "remove_s": el.Seconds()}
			}
		})
	}
	b, _ := json.MarshalIndent(report, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}
