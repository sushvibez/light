package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// fp8PipeDevices are the devices the tiny FP8 pipeline tests run on.
func fp8PipeDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// imageMaxDiff is max |a − b| over two images (a on any device).
func imageMaxDiff(t *testing.T, a *tensor.Tensor, b []float32) float64 {
	t.Helper()
	a, err := a.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	av := tensor.MustSlice[float32](a)
	if len(av) != len(b) {
		t.Fatalf("%d values, want %d", len(av), len(b))
	}
	md := 0.0
	for i := range av {
		md = math.Max(md, math.Abs(float64(av[i]-b[i])))
	}
	return md
}

// FLUX 3 Image Klein with its transformer swapped for an FP8 folder
// (scripts/verify/make_flux3_fp8_real.py: per-tensor scales) through
// Components: kept at 8 bits (resident and loaded in turn) the image equals
// the one from the same folder dequantized at load, on the CPU, WebGPU and
// CUDA; logs how far FP8 moves it from the original weights' (diffusers).
func TestFlux3PipelineTinyFP8(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/flux3-tiny-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		Layers       []int     `json:"layers"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
		Image        []float32 `json:"image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("Qwen/Qwen3-VL-4B-Instruct", "main", "tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	comp := map[string]string{"transformer": "testdata/flux3-tiny-pipe-fp8"}
	for _, dev := range fp8PipeDevices() {
		gen := func(t *testing.T, o Flux3LoadOptions) (*Flux3, []float32) {
			o.TokenizerJSON, o.Components = tj, comp
			p, err := LoadFlux3(testfix.Path("testdata/flux3-tiny-pipe"), dev, o)
			if err != nil {
				t.Fatal(err)
			}
			lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			res, err := p.Generate(Flux3Options{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height,
				Steps: ref.Steps, Layers: ref.Layers, Latents: lat})
			if err != nil {
				t.Fatal(err)
			}
			img, err := res.Image.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			return p, tensor.MustSlice[float32](img)
		}
		t.Run(dev.String(), func(t *testing.T) {
			_, deq := gen(t, Flux3LoadOptions{})
			for _, seq := range []bool{false, true} {
				p, got := gen(t, Flux3LoadOptions{KeepFP8: true, Sequential: seq})
				if !seq {
					if l := p.Transformer.Single[0].FFIn; l.W.DType() != dtype.F8E4M3 || l.WScale == 0 {
						t.Errorf("transformer weight %v (scale %g), want F8E4M3 kept", l.W.DType(), l.WScale)
					}
				}
				img, _ := tensor.New(got, []int{len(got)}, device.CPU())
				md := imageMaxDiff(t, img, deq)
				t.Logf("seq=%v: fp8 kept vs dequantized at load: image max diff %.3g", seq, md)
				if md > 1e-5 {
					t.Errorf("seq=%v: image differs by %.3g", seq, md)
				}
			}
			img, _ := tensor.New(deq, []int{len(deq)}, device.CPU())
			t.Logf("fp8 vs diffusers on the original weights: image max diff %.3g", imageMaxDiff(t, img, ref.Image))
		})
	}
}

// Z-Image with its transformer swapped for a plain-cast FP8 folder
// (make_zimage_fp8_real.py --no-scale) through Components: kept at 8 bits
// (resident and in turn, F32 and 16-bit storage) against dequantized at
// load, on the CPU, WebGPU and CUDA.
func TestZImagePipelineTinyFP8(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/zimage-tiny-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		MaxSeqLen    int       `json:"max_seq_len"`
		Guidance     float32   `json:"guidance"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
		Image        []float32 `json:"image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	comp := map[string]string{"transformer": testfix.Path("testdata/zimage-tiny-pipe-fp8")}
	for _, dev := range fp8PipeDevices() {
		gen := func(t *testing.T, o ZImageLoadOptions) (*ZImage, []float32) {
			o.TokenizerJSON, o.Components = tj, comp
			p, err := LoadZImage(testfix.Path("testdata/zimage-tiny-pipe"), dev, o)
			if err != nil {
				t.Fatal(err)
			}
			lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			res, err := p.Generate(ZImageOptions{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height,
				Steps: ref.Steps, Guidance: ref.Guidance, MaxSeqLen: ref.MaxSeqLen, Latents: lat})
			if err != nil {
				t.Fatal(err)
			}
			img, err := res.Image.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			return p, tensor.MustSlice[float32](img)
		}
		t.Run(dev.String(), func(t *testing.T) {
			_, deq := gen(t, ZImageLoadOptions{})
			for _, o := range []ZImageLoadOptions{{KeepFP8: true}, {KeepFP8: true, Sequential: true}, {KeepFP8: true, Storage16: true}} {
				name := fmt.Sprintf("seq=%v/storage16=%v", o.Sequential, o.Storage16)
				p, got := gen(t, o)
				if !o.Sequential {
					if l := p.Transformer.Layers[0].W1; l.W.DType() != dtype.F8E4M3 || !l.F8WeightOnly {
						t.Errorf("%s: transformer weight %v, want F8E4M3 kept", name, l.W.DType())
					}
				}
				tol := 1e-5
				if o.Storage16 { // the text encoder at BF16 too; BF16 GEMMs on CUDA
					tol = 5e-2
				}
				img, _ := tensor.New(got, []int{len(got)}, device.CPU())
				md := imageMaxDiff(t, img, deq)
				t.Logf("%s: fp8 kept vs dequantized at load: image max diff %.3g", name, md)
				if md > tol {
					t.Errorf("%s: image differs by %.3g", name, md)
				}
			}
			img, _ := tensor.New(deq, []int{len(deq)}, device.CPU())
			t.Logf("fp8 vs diffusers on the original weights: image max diff %.3g", imageMaxDiff(t, img, ref.Image))
		})
	}
}
