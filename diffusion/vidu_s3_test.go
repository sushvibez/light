package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestViduS3EditMatchesReference runs one short Vidu S3 Editing Mini edit
// with tiny random weights against Vidu's own flow
// (scripts/verify/ref_vidu_s3.py, after validate_transformers.py): a
// 9-frame 32 x 48 clip and two reference images through the Wan2.2
// encoder, three backbone chunks, three refiner chunks with the decoded
// frames fed back, and the LightVAE streaming decode. CPU and WebGPU.
func TestViduS3EditMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/vidu-s3-tiny/")
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases struct {
		VAE struct {
			Dim    int       `json:"dim"`
			DecDim int       `json:"dec_dim"`
			ZDim   int       `json:"z_dim"`
			Mean   []float32 `json:"mean"`
			Std    []float32 `json:"std"`
		} `json:"vae"`
		Edit struct {
			Seed int64 `json:"seed"`
		} `json:"edit"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	load := func(name string) map[string]*tensor.Tensor {
		r, _, err := safetensors.LoadFiles([]string{dir + name}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	ref, pix := load("edit_ref.safetensors"), load("vae_ref.safetensors")
	vcfg := models.ViduS3VAEConfig(cases.VAE.DecDim)
	vcfg.BaseDim, vcfg.ZDim = cases.VAE.Dim, cases.VAE.ZDim
	vcfg.LatentsMean, vcfg.LatentsStd = cases.VAE.Mean, cases.VAE.Std
	mask := tensor.MustSlice[float32](ref["mask"])

	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			vae, err := models.LoadViduS3VAEWith(vcfg, dir+"wan_vae.safetensors", dir+"lightvae.safetensors", dev)
			if err != nil {
				t.Fatal(err)
			}
			bb, err := models.LoadViduS3Backbone(dir+"backbone", dev)
			if err != nil {
				t.Fatal(err)
			}
			rf, err := models.LoadViduS3Refiner(dir+"refiner", dev)
			if err != nil {
				t.Fatal(err)
			}
			p := &ViduS3{Dev: dev, Backbone: bb, Refiner: rf, VAE: vae}
			cmp := func(name string, got, want *tensor.Tensor, tol float64) {
				t.Helper()
				if want == nil {
					return
				}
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
			}
			// The refiner is W8A8: a tiny F32 difference can move one
			// activation across an int8 rounding boundary (a whole step),
			// and the decoded frame fed back carries it on. Vidu's own
			// pipeline with the refiner's int8 inputs scaled by
			// 1 + 2e-7·N(0, 1) (1-2 ulp; the backbone exact) moves feedback1
			// by 5.4e-3 and the video by 6.7e-3 (six noise seeds); Light's
			// refiner also starts from low latents 1e-5 off.
			tols := map[byte]float64{'s': 1e-4, 'l': 1e-4, 'r': 2e-2, 'f': 2e-2}
			names := map[string]string{"source": "source_latent"}
			video, err := p.Edit(ViduS3Options{
				Source:     pix["pixels"],
				References: []*tensor.Tensor{ref["image0"], ref["image1"]},
				Prompt:     ref["prompt"], Mask: mask, Seed: cases.Edit.Seed,
				BackboneNoise: func(i int) *tensor.Tensor { return ref[fmt.Sprintf("bnoise%d", i)] },
				RefinerNoise:  func(i int) *tensor.Tensor { return ref[fmt.Sprintf("rnoise%d", i)] },
				Trace: func(name string, x *tensor.Tensor) {
					key := name
					if n, ok := names[name]; ok {
						key = n
					}
					cmp(name, x, ref[key], tols[name[0]])
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			cmp("video", video, ref["frames"], 2e-2)
		})
	}
}
