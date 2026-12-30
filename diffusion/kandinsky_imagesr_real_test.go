package diffusion

import (
	"encoding/json"
	"fmt"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestKandinskyImageSRRealMatchesRelease replays
// scripts/verify/ref_kandinsky_imagesr_real.py (KandinskyImageSRPipeline on
// the released bundle, BF16, plus an F32 yardstick) with Light on CUDA:
// LIGHT_KSR_MODEL is the bundle folder, LIGHT_KSR_REF the script's output
// folder, its images in LIGHT_KSR_IMAGES. Light keeps the transformer in
// BF16 storage (LIGHT_KSR_F32=1: F32) and the VAE in F32. Per case, the
// first tile's stages are teacher-forced from the BF16 reference (encode,
// the one-step transformer, decode) and Light's whole run is compared;
// each is measured against the F32 yardstick next to diffusers' own BF16
// gap to it, and must not be more than 1.5 x that gap (+1e-3) away. Light's
// outputs go to LIGHT_KSR_REF/light_<case>.png.
func TestKandinskyImageSRRealMatchesRelease(t *testing.T) {
	modelDir, refDir, imgDir := os.Getenv("LIGHT_KSR_MODEL"), os.Getenv("LIGHT_KSR_REF"), os.Getenv("LIGHT_KSR_IMAGES")
	if modelDir == "" || refDir == "" || imgDir == "" {
		t.Skip("set LIGHT_KSR_MODEL, LIGHT_KSR_REF and LIGHT_KSR_IMAGES")
	}
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Cases []struct {
			Name, Image string
			Factor      int
			T           float64
			Seconds     float64
			PeakGB      float64 `json:"peak_gb"`
		}
		LoadPeakGB float64 `json:"load_peak_gb"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	get := func(n string) *tensor.Tensor {
		x, ok := ref[n]
		if !ok {
			t.Fatalf("no %s in the reference", n)
		}
		return x
	}
	host := func(x *tensor.Tensor) []float32 {
		c, err := x.To(device.CPU())
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	rel := func(a, b []float32) float64 {
		if len(a) != len(b) {
			t.Fatalf("%d values vs %d", len(a), len(b))
		}
		var num, den float64
		for i := range b {
			d := float64(a[i]) - float64(b[i])
			num += d * d
			den += float64(b[i]) * float64(b[i])
		}
		return math.Sqrt(num / max(den, 1e-30))
	}
	psnr := func(a, b []float32) float64 {
		var se float64
		for i := range b {
			d := float64(a[i]) - float64(b[i])
			se += d * d
		}
		return 10 * math.Log10(1/max(se/float64(len(b)), 1e-20))
	}
	// stage compares Light's got with the BF16 reference and the F32
	// yardstick, next to the BF16 reference's own gap to the yardstick.
	stage := func(what string, got []float32, bf16, f32 string) {
		t.Helper()
		g16, g32, gap := rel(got, host(get(bf16))), rel(got, host(get(f32))), rel(host(get(bf16)), host(get(f32)))
		t.Logf("%s: vs diffusers BF16 %.3g, vs F32 %.3g (diffusers BF16 vs F32 %.3g)", what, g16, g32, gap)
		if g32 > 1.5*gap+1e-3 {
			t.Errorf("%s: %.3g from the F32 yardstick, diffusers' BF16 is %.3g", what, g32, gap)
		}
	}

	f32 := os.Getenv("LIGHT_KSR_F32") == "1"
	free0, _, _ := cudart.MemInfo()
	start := time.Now()
	p, err := LoadKandinskyImageSR(modelDir, dev, KandinskyImageSRLoadOptions{Storage16: !f32})
	if err != nil {
		t.Fatal(err)
	}
	freeL, _, _ := cudart.MemInfo()
	t.Logf("loaded in %.0f s (BF16 storage %v), %.1f GB on the device; diffusers BF16 load peak %.1f GB",
		time.Since(start).Seconds(), !f32, float64(int64(free0)-int64(freeL))/1e9, meta.LoadPeakGB)
	for _, c := range meta.Cases {
		n := c.Name
		z, err := p.EncodeTile(get("tile_" + n))
		if err != nil {
			t.Fatal(err)
		}
		stage(n+" encode", host(z), "lq_"+n, "lq32_"+n)
		lq, err := get("lq_" + n).To(dev)
		if err != nil {
			t.Fatal(err)
		}
		y, err := p.PredictLatents(lq, c.T)
		if err != nil {
			t.Fatal(err)
		}
		stage(fmt.Sprintf("%s transformer (t %g)", n, c.T), host(y), "pred_"+n, "pred32_"+n)
		pr, err := get("pred_" + n).To(dev)
		if err != nil {
			t.Fatal(err)
		}
		d, err := p.DecodeTile(pr)
		if err != nil {
			t.Fatal(err)
		}
		stage(n+" decode", host(d), "dec_"+n, "dec32_"+n)
		releaseMemory()

		fh, err := os.Open(filepath.Join(imgDir, c.Image))
		if err != nil {
			t.Fatal(err)
		}
		img, err := png.Decode(fh)
		fh.Close()
		if err != nil {
			t.Fatal(err)
		}
		px, err := ImageToKandinskyImageSR(img)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := p.Upscale(px, KandinskyImageSROptions{Factor: c.Factor}); err != nil { // warm-up
			t.Fatal(err)
		}
		var out *tensor.Tensor
		start := time.Now()
		peak := devicePeak(func() { out, err = p.Upscale(px, KandinskyImageSROptions{Factor: c.Factor}) })
		if err != nil {
			t.Fatal(err)
		}
		el := time.Since(start).Seconds()
		got := host(out)
		stage(n+" whole", got, "out_"+n, "out32_"+n)
		t.Logf("%s whole: PSNR %.1f dB vs diffusers BF16, %.1f dB vs F32 (diffusers BF16 vs F32 %.1f dB)", n,
			psnr(got, host(get("out_"+n))), psnr(got, host(get("out32_"+n))), psnr(host(get("out_"+n)), host(get("out32_"+n))))
		t.Logf("%s speed: Light %.2f s (+%.1f GB over the weights), diffusers BF16 %.2f s (peak %.1f GB allocated)",
			n, el, float64(peak)/1e9, c.Seconds, c.PeakGB)
		im, err := KandinskyImageSRToImage(out)
		if err != nil {
			t.Fatal(err)
		}
		if err := savePNGTest(filepath.Join(refDir, "light_"+n+".png"), im); err != nil {
			t.Fatal(err)
		}
		for _, k := range []string{"out_", "out32_"} {
			if im, err = KandinskyImageSRToImage(get(k + n)); err == nil {
				err = savePNGTest(filepath.Join(refDir, k+n+".png"), im)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		releaseMemory()
	}
}
