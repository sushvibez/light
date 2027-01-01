package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// tinyVAECases are the devices and types to check, with a tolerance each.
func tinyVAECases(t *testing.T, f func(t *testing.T, dev device.Device, dt dtype.DType, tol float64)) {
	devs := realtimeDevices()
	if device.CUDAAvailable() {
		d, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		devs = append(devs, d)
	}
	for _, dev := range devs {
		for _, c := range []struct {
			dt  dtype.DType
			tol float64
		}{{dtype.F32, 2e-5}, {dtype.BF16, 0.04}, {dtype.F16, 5e-3}} {
			if c.dt != dtype.F32 && !device.IsCUDA(dev) {
				if _, err := LoadTinyVAE("testdata/taesd-tiny", c.dt, dev); err == nil {
					t.Errorf("%v on %v: no error", c.dt, dev)
				}
				continue
			}
			t.Run(dev.String()+"/"+c.dt.String(), func(t *testing.T) { f(t, dev, c.dt, c.tol) })
		}
	}
}

func tinyVAERun(t *testing.T, f func(*tensor.Tensor) (*tensor.Tensor, error), x *tensor.Tensor, dev device.Device) *tensor.Tensor {
	t.Helper()
	x, err := x.To(dev)
	if err != nil {
		t.Fatal(err)
	}
	if x, err = f(x); err != nil {
		t.Fatal(err)
	}
	return x
}

// TestTinyVAEMatchesDiffusers: a random AutoencoderTiny's latents and
// pictures, and an image-to-image run with it (scripts/verify/ref_sd_taesd.py).
func TestTinyVAEMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{"testdata/taesd-tiny/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	tinyVAECases(t, func(t *testing.T, dev device.Device, dt dtype.DType, tol float64) {
		v, err := LoadTinyVAE("testdata/taesd-tiny", dt, dev)
		if err != nil {
			t.Fatal(err)
		}
		relCompare(t, "latents", tinyVAERun(t, v.Encode, ref["image"], dev), ref["latents"], tol)
		relCompare(t, "decoded", tinyVAERun(t, v.Decode, ref["z"], dev), ref["decoded"], tol)
		sd, err := LoadSD15FromHFWithDType(testfix.Path("testdata/sd2-tiny-pipe"), dt, dev)
		if err != nil {
			t.Fatal(err)
		}
		if err := sd.SetTinyVAE(v); err != nil {
			t.Fatal(err)
		}
		o := DefaultSDGenerateOpts("a red fox in the snow")
		o.Width, o.Height, o.NumInference, o.GuidanceScale, o.Strength = 48, 32, 4, 0, 0.5
		o.InitImage, o.Noise = restylePNG(t, "sd-edit-init.png"), ref["noise"]
		img, err := sd.Generate(o, dev)
		if err != nil {
			t.Fatal(err)
		}
		want, err := ref["restyled"].Permute(0, 2, 3, 1)
		if err != nil {
			t.Fatal(err)
		}
		if want, err = want.Contiguous(); err != nil {
			t.Fatal(err)
		}
		if want, err = want.Reshape(32, 48, 3); err != nil {
			t.Fatal(err)
		}
		relCompare(t, "restyled", img, want, max(tol, 1e-4))
	})
	v, err := LoadTinyVAE("testdata/taesd-tiny", dtype.F32, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	v.Factor = 8
	sd := &StableDiffusion{UNet: &SDUNet{Cfg: SDUNetConfig{OutChannels: 4}}, LatentScale: 2}
	if err := sd.SetTinyVAE(v); err == nil {
		t.Error("a tiny VAE of another scale: no error")
	}
}

// TestTinyVAE16OddSize checks the 16-bit tiny VAE on CUDA at sizes whose
// stages have a pixel count off the fused bias-ReLU kernel's multiple of 4
// (a 5 x 7 latent, and an image of 5 x 7 latent pixels): those
// convolutions run unfused, a 16-bit input with the F32 bias, against the
// F32 model on the CPU within tinyVAECases' tolerances.
func TestTinyVAE16OddSize(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	gpu, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := LoadTinyVAE("testdata/taesd-tiny", dtype.F32, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	rnd := func(scale float32, shape ...int) *tensor.Tensor {
		x, err := tensor.Rand(dtype.F32, shape, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		v := tensor.MustSlice[float32](x)
		for i := range v {
			v[i] = (2*v[i] - 1) * scale
		}
		return x
	}
	z, img := rnd(2, 1, ref.Latent, 5, 7), rnd(1, 1, 3, ref.Factor*5, ref.Factor*7)
	wantDec := tinyVAERun(t, ref.Decode, z, device.CPU())
	wantEnc := tinyVAERun(t, ref.Encode, img, device.CPU())
	for _, c := range []struct {
		dt  dtype.DType
		tol float64
	}{{dtype.BF16, 0.04}, {dtype.F16, 5e-3}} {
		v, err := LoadTinyVAE("testdata/taesd-tiny", c.dt, gpu)
		if err != nil {
			t.Fatal(err)
		}
		relCompare(t, c.dt.String()+" decoded 5x7", tinyVAERun(t, v.Decode, z, gpu), wantDec, c.tol)
		relCompare(t, c.dt.String()+" latents 5x7", tinyVAERun(t, v.Encode, img, gpu), wantEnc, c.tol)
	}
}

// TestTinyVAEReal checks real weights: LIGHT_TAESD_REF is "repo=ref.safetensors"
// pairs, comma separated (ref_sd_taesd.py real).
func TestTinyVAEReal(t *testing.T) {
	env := os.Getenv("LIGHT_TAESD_REF")
	if env == "" {
		t.Skip("LIGHT_TAESD_REF not set")
	}
	for _, p := range strings.Split(env, ",") {
		repo, file, _ := strings.Cut(p, "=")
		ref, _, err := safetensors.LoadFiles([]string{file}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		t.Run(repo, func(t *testing.T) {
			tinyVAECases(t, func(t *testing.T, dev device.Device, dt dtype.DType, tol float64) {
				v, err := LoadTinyVAE(repo, dt, dev)
				if err != nil {
					t.Fatal(err)
				}
				// The mean: a few pixels of the frame's noise patch differ by
				// much more in 16 bits (BF16: up to 0.5).
				mean := func(name string, got, want *tensor.Tensor) {
					if got, err = got.To(device.CPU()); err != nil {
						t.Fatal(err)
					}
					d, err := ops.Sub(got, want)
					if err != nil {
						t.Fatal(err)
					}
					sum, top := 0.0, 0.0
					for _, e := range tensor.MustSlice[float32](d) {
						sum += math.Abs(float64(e))
						top = math.Max(top, math.Abs(float64(e)))
					}
					sum /= float64(d.NumElements())
					t.Logf("%s: mean difference %.2g, max %.2g", name, sum, top)
					if sum > tol {
						t.Errorf("%s: mean difference %.2g > %.2g", name, sum, tol)
					}
				}
				mean("latents", tinyVAERun(t, v.Encode, ref["image"], dev), ref["latents"])
				mean("decoded", tinyVAERun(t, v.Decode, ref["latents"], dev), ref["decoded"])
			})
		})
	}
}
