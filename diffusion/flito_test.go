package diffusion

import (
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestCvAreaTab checks the INTER_AREA weights: each output's weights sum to
// one, an integer shrink averages whole blocks, and a 3 -> 2 shrink splits
// the middle pixel in half (OpenCV's own result for that case).
func TestCvAreaTab(t *testing.T) {
	for _, c := range [][2]int{{1036, 518}, {1000, 518}, {300, 518}, {518, 518}, {3, 2}} {
		for d, taps := range cvAreaTab(c[0], c[1]) {
			s := 0.0
			for _, e := range taps {
				s += e.w
				if e.i < 0 || e.i >= c[0] {
					t.Fatalf("%v: output %d reads %d", c, d, e.i)
				}
			}
			if math.Abs(s-1) > 1e-9 {
				t.Fatalf("%v: output %d weights sum to %g", c, d, s)
			}
		}
	}
	got := cvAreaResize([]float64{1, 2, 3, 4}, 4, 1, 2, 1)
	if got[0] != 1.5 || got[1] != 3.5 {
		t.Fatalf("4 -> 2: %v", got)
	}
	got = cvAreaResize([]float64{0, 3, 6}, 3, 1, 2, 1)
	if math.Abs(got[0]-1) > 1e-12 || math.Abs(got[1]-5) > 1e-12 {
		t.Fatalf("3 -> 2: %v, want [1 5]", got)
	}
}

// TestFLiToPreprocessCentres checks the crop keeps the image centre at the
// centre and the object at 0.8 of the side: a 100 x 60 image with an opaque
// 20 x 20 square in its middle.
func TestFLiToPreprocessCentres(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 100, 60))
	for y := 20; y < 40; y++ {
		for x := 40; x < 60; x++ {
			img.SetNRGBA(x, y, color.NRGBA{200, 100, 50, 255})
		}
	}
	p := &FLiToPipeline{Size: 518, FillPct: 0.8}
	rgb, alpha, out, err := p.Preprocess(img)
	if err != nil {
		t.Fatal(err)
	}
	S := 518
	// the box's half size is 10 around (50, 30), so the crop is int(20/0.8) = 25 wide
	// and the square fills 20/25 of it, centred
	lo, hi := S, -1
	for x := range S {
		if alpha[(S/2)*S+x] > 0.5 {
			lo, hi = min(lo, x), max(hi, x)
		}
	}
	// determine_crop_and_pad starts the crop at int(50 - 10 - 2.5) = 37, so the
	// square (x 40..59) covers [3, 23) of the 25: its centre is 13/25 of the
	// side, half a source pixel right of the middle, as in the release
	if w := float64(hi - lo + 1); math.Abs(w/float64(S)-0.8) > 0.02 || math.Abs(float64(lo+hi+1)/2-13.0/25*float64(S)) > 2 {
		t.Fatalf("object spans %d..%d of %d", lo, hi, S)
	}
	if r := rgb[(S/2)*S+S/2]; math.Abs(float64(r)-200.0/255) > 1e-6 {
		t.Fatalf("centre red %g", r)
	}
	if out.Bounds().Dx() != S {
		t.Fatal("image size")
	}
}

// Each released checkpoint gets the release's sampler, and the overrides
// apply only where the generator takes them.
func TestFLiToDefaultSampler(t *testing.T) {
	mf := &models.FLiTo{Generator: &models.FLiToGenerator{}}
	fm := &models.FLiTo{FM: &models.FLiToFMGenerator{}}
	for _, c := range []struct {
		ckpt string
		m    *models.FLiTo
		want models.FLiToSampler
	}{
		{"flito_1step.ckpt", mf, models.FLiToSampler{Method: "euler", Steps: 1, CFGScale: 1}},
		{"x/flito_4step_mfinit.ckpt", mf, models.FLiToSampler{Method: "euler", Steps: 4, CFGScale: 1}},
		{"flito_4step_dmdinit.ckpt", fm, models.FLiToSampler{Method: "euler", Steps: 4, CFGScale: 1}},
		{"flito_teacher_fm.ckpt", fm, models.FLiToSampler{Method: "heun", Steps: 25, CFGScale: 3}},
	} {
		p := &FLiToPipeline{Model: c.m, Checkpoint: c.ckpt}
		if got := p.DefaultSampler(); got != c.want {
			t.Errorf("%s: %+v, want %+v", c.ckpt, got, c.want)
		}
	}
	p := &FLiToPipeline{Model: fm, Checkpoint: "flito_teacher_fm.ckpt"}
	if got, err := p.Sampler(models.FLiToSampler{Steps: 10, CFGScale: 2}); err != nil || got != (models.FLiToSampler{Method: "heun", Steps: 10, CFGScale: 2}) {
		t.Errorf("teacher with overrides: %+v, %v", got, err)
	}
	p = &FLiToPipeline{Model: mf, Checkpoint: "flito_1step.ckpt"}
	if _, err := p.Sampler(models.FLiToSampler{CFGScale: 3}); err == nil {
		t.Error("guidance accepted for the mean-flow generator")
	}
}

// TestFLiToDecontaminateMatchesRelease checks EstimateForegroundML against
// scripts/verify/ref_flito_decontam.py (pymatting's estimate_foreground_ml
// as the demo's decontaminate_rgb calls it, its kernel run as plain Python
// in F32 where numba promotes some terms to F64).
func TestFLiToDecontaminateMatchesRelease(t *testing.T) {
	ref, _, err := safetensors.LoadFiles([]string{"testdata/flito-decontam.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	img := tensor.MustSlice[float32](ref["image"])
	al := tensor.MustSlice[float32](ref["alpha"])
	h, w := ref["alpha"].Dim(0), ref["alpha"].Dim(1)
	f := EstimateForegroundML(img, al, w, h)
	want := tensor.MustSlice[float32](ref["fg"])
	var mx float64
	for i := range want {
		mx = math.Max(mx, math.Abs(float64(f[i]-want[i])))
	}
	t.Logf("foreground: max %.2e over %d values", mx, len(want))
	if mx > 1e-5 {
		t.Errorf("foreground differs by %.3g", mx)
	}
	n := w * h
	r, g, b, a := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
	for i := range n {
		r[i], g[i], b[i], a[i] = float64(img[3*i]), float64(img[3*i+1]), float64(img[3*i+2]), float64(al[i])
	}
	decontaminate(r, g, b, a, w, h)
	w8 := tensor.MustSlice[float32](ref["rgb8"])
	off := 0
	for i := range n {
		for c, p := range [3][]float64{r, g, b} {
			if d := math.Abs(p[i]*255 - float64(w8[3*i+c])); d > 1e-9 {
				off++
				if d > 1+1e-9 {
					t.Fatalf("pixel %d channel %d: %v, want %v", i, c, p[i]*255, w8[3*i+c])
				}
			}
		}
	}
	t.Logf("8-bit colours: %d of %d off by one", off, 3*n)
	if off > 3*n/100 {
		t.Errorf("%d 8-bit values differ", off)
	}
}
