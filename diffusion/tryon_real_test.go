package diffusion

import (
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// Shared by the real-weight try-on checks (IDM-VTON, Leffa, CatVTON:
// scripts/verify/ref_<model>_real.py write person.png, garment.png,
// mask.png and a pose map at the output size, and noise_step<i>, the
// scheduler's variance noise of step i).

// tryonPNG reads <dir>/<name>.png.
func (r *imageReal) tryonPNG(name string) image.Image {
	r.t.Helper()
	f, err := os.Open(filepath.Join(r.dir, name+".png"))
	if err != nil {
		r.t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		r.t.Fatalf("%s.png: %v", name, err)
	}
	return img
}

// tryonMask reads <dir>/mask.png as the pipelines binarize it (>= 0.5:
// repaint), row-major.
func (r *imageReal) tryonMask() []bool {
	img := r.tryonPNG("mask")
	b := img.Bounds()
	out := make([]bool, b.Dx()*b.Dy())
	n := 0
	for y := range b.Dy() {
		for x := range b.Dx() {
			g, _, _, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			if g>>8 >= 128 {
				out[y*b.Dx()+x] = true
				n++
			}
		}
	}
	r.t.Logf("mask (%s): %.1f%% of %d x %d", r.RawString("mask_source"), 100*float64(n)/float64(len(out)), b.Dx(), b.Dy())
	return out
}

// tryonNoises are the reference's noise_step<i>, in order.
func (r *imageReal) tryonNoises() [][]float32 {
	r.t.Helper()
	var out [][]float32
	for i := 0; ; i++ {
		x, ok := r.ref[fmt.Sprintf("noise_step%d", i)]
		if !ok {
			break
		}
		v, err := hostF32(x)
		if err != nil {
			r.t.Fatal(err)
		}
		out = append(out, v)
	}
	if len(out) == 0 {
		r.t.Fatal("no noise_step0 in the reference")
	}
	return out
}

// tryonNCHW turns a try-on result image (H, W, 3) on the CPU into
// (1, 3, H, W), the reference's layout.
func tryonNCHW(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Rank() != 3 || x.Dim(2) != 3 {
		return nil, fmt.Errorf("try-on image %v, want (H, W, 3)", x.Shape())
	}
	v, err := hostF32(x)
	if err != nil {
		return nil, err
	}
	H, W := x.Dim(0), x.Dim(1)
	out := make([]float32, len(v))
	for i := range H * W {
		for c := range 3 {
			out[c*H*W+i] = v[3*i+c]
		}
	}
	return tensor.New(out, []int{1, 3, H, W}, device.CPU())
}

// tryonBars are the bars of a run: the F32 ones when both sides ran in F32,
// else the BF16 ones of the image checks.
func tryonBars(f32 bool) (embeds, step1, last, img float64) {
	if f32 {
		return portTol(portTolF32Embeds), portTol(portTolF32Step1), portTol(portTolF32Latents), portTol(portTolF32Image)
	}
	return portTol(realTolEmbeds), portTol(realTolStep1), portTol(realTolLatents), portTol(realTolImage)
}
