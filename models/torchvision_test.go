package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

var tvTinyDir = testfix.Path("testdata/torchvision-tiny")

type tvTinyRef struct {
	Arch       string    `json:"arch"`
	Heads      int       `json:"heads"`
	InputShape []int     `json:"input_shape"`
	Logits     []float32 `json:"logits"`
}

// tvTinyInput is ref_torchvision.py's tiny_input: x[i] = float32(sin(0.7 i
// + 0.3) * cos(0.013 i)), row-major.
func tvTinyInput(shape []int) []float32 {
	n := 1
	for _, d := range shape {
		n *= d
	}
	x := make([]float32, n)
	for i := range x {
		f := float64(i)
		x[i] = float32(math.Sin(0.7*f+0.3) * math.Cos(0.013*f))
	}
	return x
}

func tvDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// tvLogitsDiff is the largest |got − want| relative to max(1, max |want|).
func tvLogitsDiff(got, want []float32) float64 {
	scale, md := 1.0, 0.0
	for _, v := range want {
		scale = math.Max(scale, math.Abs(float64(v)))
	}
	for i := range got {
		md = math.Max(md, math.Abs(float64(got[i]-want[i])))
	}
	return md / scale
}

// Every reduced torchvision classifier (scripts/verify/ref_torchvision.py:
// weights=None at reduced widths, seeded, BatchNorm statistics randomised)
// against torchvision's eval logits, on CPU and WebGPU.
func TestTorchvisionTinyMatchesTorchvision(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(filepath.Join(tvTinyDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	if err := json.Unmarshal(raw, &names); err != nil {
		t.Fatal(err)
	}
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			raw, err := os.ReadFile(filepath.Join(tvTinyDir, name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			var ref tvTinyRef
			if err := json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			for _, dev := range tvDevices() {
				t.Run(fmt.Sprint(dev), func(t *testing.T) {
					c, err := LoadTorchvisionWith(ref.Arch, filepath.Join(tvTinyDir, name+".pth"), dev, TVOptions{Heads: ref.Heads})
					if err != nil {
						t.Fatal(err)
					}
					x, err := tensor.New(tvTinyInput(ref.InputShape), ref.InputShape, dev)
					if err != nil {
						t.Fatal(err)
					}
					t0 := time.Now()
					y, err := c.Forward(x)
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
					if len(got) != len(ref.Logits) {
						t.Fatalf("%d logits (%v), want %d", len(got), y.Shape(), len(ref.Logits))
					}
					d := tvLogitsDiff(got, ref.Logits)
					t.Logf("%s: max diff %.3g (relative to max(1, |logit|)) in %v", ref.Arch, d, time.Since(t0).Round(time.Millisecond))
					if d > 1e-4 {
						t.Errorf("logits differ by %.3g: got %v, want %v", d, got[:min(5, len(got))], ref.Logits[:min(5, len(got))])
					}
				})
			}
		})
	}
}

// ImageClassification (weights.transforms()) on a uint8 tensor and on a
// PIL image, bilinear and bicubic, upscaling and downscaling, crops larger
// than the resized image (padded).
func TestTorchvisionPreprocessMatchesTransforms(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(filepath.Join(tvTinyDir, "preprocess.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		W, H         int
		RGB          []int
		Bicubic      bool
		Crop, Resize int
		Tensor, PIL  []float32
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for i, c := range cases {
		rgb := make([]uint8, len(c.RGB))
		for j, v := range c.RGB {
			rgb[j] = uint8(v)
		}
		tr := TVTransform{Crop: c.Crop, Resize: c.Resize, Bicubic: c.Bicubic,
			Mean: [3]float32{0.485, 0.456, 0.406}, Std: [3]float32{0.229, 0.224, 0.225}}
		for _, pil := range []bool{false, true} {
			want := c.Tensor
			if pil {
				want = c.PIL
			}
			got := tr.Apply(rgb, c.W, c.H, pil)
			if len(got) != len(want) {
				t.Fatalf("case %d pil=%v: %d values, want %d", i, pil, len(got), len(want))
			}
			// One uint8 level is 1/255/std ≈ 0.0175; a few pixels may
			// round the other way.
			off, md := 0, 0.0
			for j := range got {
				d := math.Abs(float64(got[j] - want[j]))
				md = math.Max(md, d)
				if d > 1e-5 {
					off++
				}
			}
			t.Logf("case %d (%dx%d, resize %d, crop %d, bicubic %v, pil %v): %d / %d off, max %.3g", i, c.W, c.H, c.Resize, c.Crop, c.Bicubic, pil, off, len(got), md)
			if md > 0.02 || off > len(got)/50 {
				t.Errorf("case %d pil=%v: %d values off, max %.3g", i, pil, off, md)
			}
		}
	}
}

// Real torchvision weights on CPU: LIGHT_TV_WEIGHTS is a folder of
// torchvision .pth files (their download names, e.g. resnet50-11ad3fa6.pth)
// and LIGHT_TV_REF a folder of <file stem>.json written by
// scripts/verify/ref_torchvision_real.py: the image, torchvision's
// preprocessed input and its logits.
func TestTorchvisionRealMatchesTorchvision(t *testing.T) {
	wdir, rdir := os.Getenv("LIGHT_TV_WEIGHTS"), os.Getenv("LIGHT_TV_REF")
	if wdir == "" || rdir == "" {
		t.Skip("set LIGHT_TV_WEIGHTS and LIGHT_TV_REF")
	}
	refs, err := filepath.Glob(filepath.Join(rdir, "*.json"))
	if err != nil || len(refs) == 0 {
		t.Fatalf("no *.json in %s", rdir)
	}
	for _, rp := range refs {
		var ref struct {
			Arch, File string
			W, H       int
			RGB        []int
			Input      []float32
			Logits     []float32
		}
		raw, err := os.ReadFile(rp)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &ref); err != nil {
			t.Fatal(err)
		}
		t.Run(ref.Arch, func(t *testing.T) {
			c, err := LoadTorchvision(ref.Arch, filepath.Join(wdir, ref.File), device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			rgb := make([]uint8, len(ref.RGB))
			for j, v := range ref.RGB {
				rgb[j] = uint8(v)
			}
			px := c.Transform.Apply(rgb, ref.W, ref.H, false)
			pd := 0.0
			for j := range px {
				pd = math.Max(pd, math.Abs(float64(px[j]-ref.Input[j])))
			}
			s := c.Transform.Crop
			x, err := tensor.New(ref.Input, []int{1, 3, s, s}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			y, err := c.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			got := tensor.MustSlice[float32](y)
			d := tvLogitsDiff(got, ref.Logits)
			top := TVTopK(got, c.Labels, 1)[0]
			want := TVTopK(ref.Logits, c.Labels, 1)[0]
			t.Logf("%s (%s): preprocess max diff %.3g, logits %.3g; top-1 %q (%.3f), torchvision %q", ref.Arch, c.Weights.Name, pd, d, top.Label, top.Prob, want.Label)
			if d > 1e-3 || top.Class != want.Class {
				t.Errorf("logits differ by %.3g", d)
			}
		})
	}
}
