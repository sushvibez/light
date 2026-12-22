package models

import (
	"encoding/json"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestIPAdapterSDXLRealMatchesDiffusers runs SDXL base with h94's
// ip-adapter_sdxl (scripts/colab/ip_adapter_check.py's noise, image prompt
// and paths; LIGHT_IP_ADAPTER_REF=<its out_dir>) at F32 (or BF16) on CUDA, with the
// adapter at the reference's scale and without it (scale 0), and compares
// the images with diffusers' F32 ones: mean / max |Δ| of the [0, 1] pixels
// and the median step time on each side. Writes light_{ip,no_ip}.png.
func TestIPAdapterSDXLRealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_IP_ADAPTER_REF")
	if dir == "" {
		t.Skip("LIGHT_IP_ADAPTER_REF not set (scripts/colab/ip_adapter_check.py)")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ip_adapter.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Base, Adapter, Encoder, Prompt string
		Size, Steps                    int
		Guidance, Scale                float32
		IP                             struct {
			StepS float64 `json:"step_s"`
		} `json:"ip"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ip_adapter.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(dir, "ip_image.png"))
	if err != nil {
		t.Fatal(err)
	}
	ipImg, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	// LIGHT_IP_ADAPTER_DTYPE=bf16: BF16 UNet / VAE weights and activations
	// (F32 SDXL beside the F32 ViT-bigG encoder does not fit a 24 GB card).
	wdt, tol := dtype.F32, 0.02
	if os.Getenv("LIGHT_IP_ADAPTER_DTYPE") == "bf16" {
		wdt, tol = dtype.BF16, 0.04
	}
	releaseModelMemory(t)
	t0 := time.Now()
	sd, err := LoadSDXLFromHF(meta.Base, wdt, dev)
	if err != nil {
		t.Fatal(err)
	}
	ad, err := LoadIPAdapter(meta.Adapter, meta.Encoder, dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded SDXL + IP-Adapter in %v", time.Since(t0))
	S := meta.Size
	for _, c := range []struct {
		name  string
		scale float32
		img   image.Image
	}{{"ip", meta.Scale, ipImg}, {"no_ip", 0, nil}} {
		o := DefaultSDXLGenerateOpts(meta.Prompt)
		o.Width, o.Height, o.NumInference, o.GuidanceScale = S, S, meta.Steps, meta.Guidance
		o.SeparateCFG = true // half the activations; the same numbers
		if o.Noise, err = ref["noise"].To(dev); err != nil {
			t.Fatal(err)
		}
		if c.img != nil {
			o.IPAdapter, o.IPImage, o.IPScale = ad, c.img, c.scale
		}
		var steps []float64
		o.OnStep = func(_, _, _ int, d time.Duration) { steps = append(steps, d.Seconds()) }
		t0 := time.Now()
		img, err := sd.Generate(o, dev)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		total := time.Since(t0).Seconds()
		got, want := tensor.MustSlice[float32](img), tensor.MustSlice[float32](ref[c.name])
		var sum, mx float64
		for ch := range 3 {
			for i := range S * S {
				d := math.Abs(float64(got[i*3+ch] - want[ch*S*S+i]))
				sum += d
				mx = math.Max(mx, d)
			}
		}
		mean := sum / float64(3*S*S)
		slices.Sort(steps)
		t.Logf("%s (%v): mean |Δ| %.4g, max %.4g; step %.3f s (diffusers with offload %.3f s), total %.1f s", c.name, wdt, mean, mx,
			steps[len(steps)/2], meta.IP.StepS, total)
		if mean > tol {
			t.Errorf("%s: mean pixel difference %.4g", c.name, mean)
		}
		savePNGHWC(t, filepath.Join(dir, "light_"+c.name+".png"), img)
	}
}
