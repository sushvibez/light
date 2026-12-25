package diffusion

import (
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math/rand/v2"
	"os"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestQwenImageEditFP8RealTeacherForced compares one transformer pass of
// lightx2v's scaled FP8 Qwen-Image-Edit-2511 file (kept at 8 bits) with the
// BF16 transformer on identical inputs: the real prompt states (vision tower
// and text encoder on the edit image and instruction), the real condition
// latents, and the BF16 edit's own output encoded by the VAE and noised to
// sigma 1, 0.6 and 0.3 (x_t = (1 - sigma) x0 + sigma noise). With the
// Lightning LoRA and lightx2v's FP8 file with the LoRA merged, it compares
// those two the same way. Reports relative RMS of the velocity per sigma.
//
//	LIGHT_QWEN_EDIT_PIPE=<Qwen-Image-Edit-2511 folder> LIGHT_QWEN_EDIT_FP8=<fp8 .safetensors>
//	LIGHT_QWEN_EDIT_IMAGE=<input> LIGHT_QWEN_EDIT_BF16_OUT=<BF16 edit .png> LIGHT_QWEN_EDIT_PROMPT=<instruction>
//	[LIGHT_QWEN_EDIT_LORA=<Lightning LoRA> LIGHT_QWEN_EDIT_FP8_LIGHTNING=<merged fp8 .safetensors>]
//	  go test ./diffusion -run TestQwenImageEditFP8RealTeacherForced -v -timeout 60m
func TestQwenImageEditFP8RealTeacherForced(t *testing.T) {
	pipe, fp8 := os.Getenv("LIGHT_QWEN_EDIT_PIPE"), os.Getenv("LIGHT_QWEN_EDIT_FP8")
	if pipe == "" || fp8 == "" {
		t.Skip("set LIGHT_QWEN_EDIT_PIPE, LIGHT_QWEN_EDIT_FP8, LIGHT_QWEN_EDIT_IMAGE, LIGHT_QWEN_EDIT_BF16_OUT, LIGHT_QWEN_EDIT_PROMPT")
	}
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device: ", err)
	}
	readImg := func(env string) image.Image {
		f, err := os.Open(os.Getenv(env))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		im, _, err := image.Decode(f)
		if err != nil {
			t.Fatal(err)
		}
		return im
	}
	in, out := readImg("LIGHT_QWEN_EDIT_IMAGE"), readImg("LIGHT_QWEN_EDIT_BF16_OUT")
	p, err := LoadQwenImageEdit(pipe, dev, QwenImageEditLoadOptions{Storage16: true, Mixed16: true})
	if err != nil {
		t.Fatal(err)
	}

	// The prompt states, as Generate makes them.
	imgs := []image.Image{in}
	vis, err := p.see(imgs, 384*384)
	if err != nil {
		t.Fatal(err)
	}
	var enc *models.Llama
	if err := store16(true, false, func() (err error) {
		enc, err = models.LoadCausalLMFromHFOpts(p.sub("text_encoder"), p.encDev, dtype.F32, models.CausalLMOptions{Layers: p.depth})
		return
	}); err != nil {
		t.Fatal(err)
	}
	embeds, err := p.encode(enc, os.Getenv("LIGHT_QWEN_EDIT_PROMPT"), vis)
	if err != nil {
		t.Fatal(err)
	}
	enc, vis = nil, nil
	releaseMemory()
	cond, condShapes, err := p.imageLatents(imgs, 1024*1024)
	if err != nil {
		t.Fatal(err)
	}
	x0, x0Shapes, err := p.imageLatents([]image.Image{out}, 1024*1024)
	if err != nil {
		t.Fatal(err)
	}
	shapes := append(x0Shapes, condShapes...)
	S := x0.Dim(1)
	x0h, err := hostF32(x0)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(7, 11))
	noise := make([]float32, len(x0h))
	for i := range noise {
		noise[i] = float32(rng.NormFloat64())
	}
	sigmas := []float32{1, 0.6, 0.3}
	inputs := make([]*tensor.Tensor, len(sigmas))
	for k, s := range sigmas {
		xt := make([]float32, len(x0h))
		for i := range xt {
			xt[i] = (1-s)*x0h[i] + s*noise[i]
		}
		x, err := tensor.New(xt, []int{1, S, x0.Dim(2)}, dev)
		if err != nil {
			t.Fatal(err)
		}
		if inputs[k], err = ops.Concat([]*tensor.Tensor{x, cond}, 1); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("inputs: %d image tokens + %d condition tokens, %d text tokens", S, cond.Dim(1), embeds.Dim(1))

	// velocities runs tr on every sigma and keeps the image part on the host.
	velocities := func(name string, tr *models.QwenImageTransformer) [][]float32 {
		var vs [][]float32
		for k, s := range sigmas {
			t0 := time.Now()
			v, err := tr.Forward(models.QwenImageInputs{Image: inputs[k], Shapes: shapes, Text: embeds, Timestep: s})
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if v, err = v.Narrow(1, 0, S); err != nil {
				t.Fatal(err)
			}
			h, err := hostF32(v)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: sigma %.1f pass %.2fs", name, s, time.Since(t0).Seconds())
			vs = append(vs, h)
		}
		return vs
	}
	load := func(name string, file string, keepFP8 bool) *models.QwenImageTransformer {
		t0 := time.Now()
		var tr *models.QwenImageTransformer
		if err := store16(true, true, func() (err error) {
			lo := models.FluxTransformerLoadOptions{KeepFP8: keepFP8}
			if file == "" {
				tr, err = models.LoadQwenImageTransformer(p.sub("transformer"), dev, lo)
			} else {
				tr, err = models.LoadQwenImageTransformerFile(p.sub("transformer"), file, dev, lo)
			}
			return
		}); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		t.Logf("%s: loaded in %.1fs", name, time.Since(t0).Seconds())
		return tr
	}
	compare := func(what string, got, want [][]float32) {
		for k, s := range sigmas {
			rel, mx, mean := relRMS(got[k], want[k])
			t.Logf("%s, sigma %.1f: relative RMS %.4f (max abs %.3f, mean abs %.4f)", what, s, rel, mx, mean)
			if rel > 0.1 {
				t.Errorf("%s, sigma %.1f: relative RMS %.4f above 0.1", what, s, rel)
			}
		}
	}

	tr := load("BF16", "", false)
	vBF16 := velocities("BF16", tr)
	lora, merged := os.Getenv("LIGHT_QWEN_EDIT_LORA"), os.Getenv("LIGHT_QWEN_EDIT_FP8_LIGHTNING")
	var vLoRA [][]float32
	if lora != "" && merged != "" {
		var ads []*models.FluxLoRA
		if err := applyLoadedLoras(tr.Flux, []FluxLoRA{{Path: lora, Scale: 1}}, &ads, models.LoadQwenImageEditLoRA); err != nil {
			t.Fatal(err)
		}
		vLoRA = velocities("BF16 + Lightning LoRA", tr)
	}
	tr = nil
	releaseMemory()

	tr = load("FP8", fp8, true)
	compare("FP8 vs BF16", velocities("FP8", tr), vBF16)
	tr = nil
	releaseMemory()
	if vLoRA != nil {
		tr = load("FP8 Lightning", merged, true)
		compare("FP8 with the Lightning merge vs BF16 + Lightning LoRA", velocities("FP8 Lightning", tr), vLoRA)
		tr = nil
		releaseMemory()
	}
}
