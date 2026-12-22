package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var viduTiny = testfix.Path("../diffusion/testdata/vidu-s3-tiny/")

type viduCases struct {
	VAE struct {
		Dim    int       `json:"dim"`
		DecDim int       `json:"dec_dim"`
		ZDim   int       `json:"z_dim"`
		Mean   []float32 `json:"mean"`
		Std    []float32 `json:"std"`
	} `json:"vae"`
}

func viduDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

func viduRef(t *testing.T, name string) map[string]*tensor.Tensor {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{viduTiny + name}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

// viduCmp checks got against want (max abs diff ≤ tol) and returns the diff.
func viduCmp(t *testing.T, name string, got, want *tensor.Tensor, tol float64) float64 {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
	}
	g, err := got.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if g, err = g.Contiguous(); err != nil {
		t.Fatal(err)
	}
	gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
	md := 0.0
	for i := range gv {
		md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
	}
	t.Logf("%s: max diff %.3g", name, md)
	if !(md <= tol) {
		t.Errorf("%s differs by %.3g (tolerance %.3g)", name, md, tol)
	}
	return md
}

func viduMask(t *testing.T, m *tensor.Tensor) []float32 {
	t.Helper()
	return append([]float32(nil), tensor.MustSlice[float32](m)...)
}

// TestViduS3BackboneMatchesReference runs the Editing Mini backbone with
// tiny random weights against Vidu's own ViduS3DenseBackbone
// (scripts/verify/ref_vidu_s3.py): prefill with two references and a
// masked caption, then five chunks with a sink-1 + window-2 KV cache (the
// fourth and fifth evict and re-rotate), BF16-layout and W8A8 weights.
// CPU and WebGPU.
func TestViduS3BackboneMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := viduRef(t, "backbone_ref.safetensors")
	for _, dev := range viduDevices() {
		for _, tc := range []struct {
			tag, dir string
			tol      float64
		}{
			// W8A8 rounds activations to int8: an F32 difference that moves
			// one value across a rounding boundary moves it a whole step,
			// and the KV cache carries it to later chunks. Vidu's own model
			// with its inputs scaled by 1 + 2e-7·N(0, 1) (1-2 ulp) moves by
			// up to 1.2e-2 (six noise seeds); Light is within 1.1e-2.
			{"bf16", "backbone", 1e-4}, {"int8", "backbone_int8", 2e-2},
		} {
			t.Run(dev.String()+"/"+tc.tag, func(t *testing.T) {
				m, err := LoadViduS3Backbone(viduTiny+tc.dir, dev)
				if err != nil {
					t.Fatal(err)
				}
				m.SinkChunks, m.WindowChunks = 1, 2
				st, err := m.Prefill([]*tensor.Tensor{ref["ref0"], ref["ref1"]}, ref["prompt"], viduMask(t, ref["mask"]))
				if err != nil {
					t.Fatal(err)
				}
				src := ref["source"]
				for i := range src.Dim(2) {
					s, err := src.Narrow(2, i, 1)
					if err != nil {
						t.Fatal(err)
					}
					if s, err = s.Contiguous(); err != nil {
						t.Fatal(err)
					}
					out, err := m.Chunk(st, s, ref[fmt.Sprintf("noise%d", i)])
					if err != nil {
						t.Fatal(err)
					}
					viduCmp(t, fmt.Sprintf("chunk %d", i), out, ref[fmt.Sprintf("%s_out%d", tc.tag, i)], tc.tol)
				}
			})
		}
	}
}

// TestViduS3RefinerMatchesReference runs the W8A8 Editing refiner against
// Vidu's ViduS3DenseRefiner: the latent upscaler on a two-frame window,
// then two frames (the first alone, the second with an HR reference).
func TestViduS3RefinerMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := viduRef(t, "refiner_ref.safetensors")
	for _, dev := range viduDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadViduS3Refiner(viduTiny+"refiner", dev)
			if err != nil {
				t.Fatal(err)
			}
			up, err := m.Upscale(ref["up_in"])
			if err != nil {
				t.Fatal(err)
			}
			viduCmp(t, "upscaler", up, ref["up_out"], 1e-4)
			for i := range 2 {
				var hr *tensor.Tensor
				if i > 0 {
					hr = ref["hr_ref"]
				}
				out, err := m.Refine(ref[fmt.Sprintf("lr%d", i)], hr, ref[fmt.Sprintf("noise%d", i)])
				if err != nil {
					t.Fatal(err)
				}
				// One int8 rounding flip (see the backbone test) moves a
				// frame by 1e-3 to 5e-3 here, in Vidu's own model too.
				viduCmp(t, fmt.Sprintf("frame %d", i), out, ref[fmt.Sprintf("out%d", i)], 1e-2)
			}
		})
	}
}

// viduTinyVAEConfig is the tiny Wan2.2-style VAE of the reference
// testdata (cases.json).
func viduTinyVAEConfig(t *testing.T) WanVAEConfig {
	t.Helper()
	raw, err := os.ReadFile(viduTiny + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var c viduCases
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	cfg := ViduS3VAEConfig(c.VAE.DecDim)
	cfg.BaseDim, cfg.ZDim = c.VAE.Dim, c.VAE.ZDim
	cfg.LatentsMean, cfg.LatentsStd = c.VAE.Mean, c.VAE.Std
	return cfg
}

// TestViduS3VAEMatchesReference checks the Wan2.2 encoder loaded from the
// original Wan names and the LightVAE decoder from its EMA keys against
// Vidu's WanVAE_: a 9-frame clip, a single image, and a streaming decode
// one latent frame at a time.
func TestViduS3VAEMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := viduRef(t, "vae_ref.safetensors")
	cfg := viduTinyVAEConfig(t)
	for _, dev := range viduDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			v, err := LoadViduS3VAEWith(cfg, viduTiny+"wan_vae.safetensors", viduTiny+"lightvae.safetensors", dev)
			if err != nil {
				t.Fatal(err)
			}
			enc := func(x *tensor.Tensor) *tensor.Tensor {
				xd, err := x.To(dev)
				if err != nil {
					t.Fatal(err)
				}
				z, err := v.EncodeMean(xd)
				if err != nil {
					t.Fatal(err)
				}
				if z, err = v.NormalizeLatents(z); err != nil {
					t.Fatal(err)
				}
				return z
			}
			z := enc(ref["pixels"])
			viduCmp(t, "latent", z, ref["latent"], 1e-4)
			img, err := ref["pixels"].Narrow(2, 0, 1)
			if err != nil {
				t.Fatal(err)
			}
			if img, err = img.Contiguous(); err != nil {
				t.Fatal(err)
			}
			viduCmp(t, "image latent", enc(img), ref["image_latent"], 1e-4)
			zr, err := ref["latent"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			if zr, err = v.DenormalizeLatents(zr); err != nil {
				t.Fatal(err)
			}
			s := v.NewDecodeSession()
			for i := range zr.Dim(2) {
				c, err := zr.Narrow(2, i, 1)
				if err != nil {
					t.Fatal(err)
				}
				if c, err = c.Contiguous(); err != nil {
					t.Fatal(err)
				}
				f, err := s.Decode(c)
				if err != nil {
					t.Fatal(err)
				}
				viduCmp(t, fmt.Sprintf("decoded %d", i), f, ref[fmt.Sprintf("decoded%d", i)], 1e-4)
			}
		})
	}
}

// TestViduRoundEven checks the W8A8 quantiser's rounding: halves to even,
// as Vidu's kernel (libdevice.nearbyint) and torch.round.
func TestViduRoundEven(t *testing.T) {
	in := []float32{-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 58.5, 72.5, 1.2, -1.7, 126.5, 0.49999997}
	want := []float32{-2, -2, 0, 0, 2, 2, 58, 72, 1, -2, 126, 0}
	for _, dev := range viduDevices() {
		x, err := tensor.New(in, []int{len(in)}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if x, err = x.To(dev); err != nil {
			t.Fatal(err)
		}
		o := &iop{}
		r := viduRoundEven(o, x)
		if o.err != nil {
			t.Fatal(o.err)
		}
		if r, err = r.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		for i, v := range tensor.MustSlice[float32](r) {
			if v != want[i] {
				t.Errorf("%v: round(%g) = %g, want %g", dev, in[i], v, want[i])
			}
		}
	}
}
