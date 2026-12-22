//go:build !nocuda && cgo

package diffusion

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/tensor"
)

// One real-weight FLUX 3 Image Klein / Z-Image run on CUDA for the FP8 vs
// BF16 comparison (scripts/colab/gpu_batch.sh fp8img): BF16 weights or an
// FP8 transformer folder, BF16 tensor-core compute (Mixed16) or F32, the
// encoder and transformer loaded in turn. Writes <out>.png, the raw image
// (<out>.f32: little-endian float32, (3, H, W)) and <out>.json (load and
// per-step times, peak device memory in use during the steps).
//
//	LIGHT_HEAVY_TESTS=1 LIGHT_FP8_MODEL=zimage|flux3 LIGHT_FP8_OUT=/content/out/zimage-fp8 \
//	  [LIGHT_FP8_TRANSFORMER=<fp8 folder>] [LIGHT_FP8_F32=1] [LIGHT_FP8_REF=<ref_real_pipe.py JSON>] \
//	  go test ./diffusion -run TestFP8ImageRealCUDA -v -timeout 60m
//
// Without a reference the noise is seeded (LIGHT_FP8_SEED, default 7), the
// same for every run of a model; with one (Z-Image) its latents, prompt,
// size and steps are used and the image compared to diffusers'.
func TestFP8ImageRealCUDA(t *testing.T) {
	if os.Getenv("LIGHT_HEAVY_TESTS") == "" {
		t.Skip("set LIGHT_HEAVY_TESTS=1")
	}
	model, out := os.Getenv("LIGHT_FP8_MODEL"), os.Getenv("LIGHT_FP8_OUT")
	if model == "" || out == "" {
		t.Skip("set LIGHT_FP8_MODEL and LIGHT_FP8_OUT")
	}
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	tf, f32 := os.Getenv("LIGHT_FP8_TRANSFORMER"), os.Getenv("LIGHT_FP8_F32") != ""
	var comp map[string]string
	if tf != "" {
		comp = map[string]string{"transformer": tf}
	}
	prompt := "a watercolour painting of a red lighthouse on a rocky shore at dawn, soft light"
	W, H, steps := 1024, 1024, 0
	var ref *realRef
	if p := os.Getenv("LIGHT_FP8_REF"); p != "" {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		ref = &realRef{}
		if err := json.Unmarshal(raw, ref); err != nil {
			t.Fatal(err)
		}
		prompt, W, H, steps = ref.Prompt, ref.Width, ref.Height, ref.Steps
	}
	seed := uint64(7)
	if s := os.Getenv("LIGHT_FP8_SEED"); s != "" {
		if err := json.Unmarshal([]byte(s), &seed); err != nil {
			t.Fatal(err)
		}
	}
	_, total, _ := cudart.MemInfo()
	var peak uintptr
	sample := func() {
		_ = cudart.DeviceSynchronize()
		if free, tot, err := cudart.MemInfo(); err == nil && tot-free > peak {
			peak = tot - free
		}
	}
	var marks []time.Time
	onStep := func(int, *tensor.Tensor, *tensor.Tensor) {
		sample()
		marks = append(marks, time.Now())
	}
	t0 := time.Now()
	var img *tensor.Tensor
	var loadS float64
	switch model {
	case "flux3":
		repo := envOr("LIGHT_FP8_REPO", "black-forest-labs/flux-3-image-klein")
		p, err := LoadFlux3(repo, dev, Flux3LoadOptions{Storage16: true, Mixed16: !f32, Sequential: true, KeepFP8: true, Components: comp})
		if err != nil {
			t.Fatal(err)
		}
		loadS = time.Since(t0).Seconds()
		t0 = time.Now()
		res, err := p.Generate(Flux3Options{Prompt: prompt, Width: W, Height: H, Steps: steps, Seed: seed, OnStep: onStep})
		if err != nil {
			t.Fatal(err)
		}
		img = res.Image
	case "zimage":
		repo := envOr("LIGHT_FP8_REPO", "Tongyi-MAI/Z-Image-Turbo")
		// Storage16 computes Z-Image's transformer at BF16 (Mixed16); F32
		// compute means F32 storage for the non-FP8 parts.
		p, err := LoadZImage(repo, dev, ZImageLoadOptions{Storage16: !f32, Sequential: true, KeepFP8: true, Components: comp})
		if err != nil {
			t.Fatal(err)
		}
		loadS = time.Since(t0).Seconds()
		t0 = time.Now()
		o := ZImageOptions{Prompt: prompt, Width: W, Height: H, Steps: steps, Seed: seed, OnStep: onStep}
		if ref != nil {
			o.Guidance = ref.Guidance
			if o.Latents, err = tensor.New(ref.Latents, ref.LatentsShape[1:], dev); err != nil {
				t.Fatal(err)
			}
		}
		res, err := p.Generate(o)
		if err != nil {
			t.Fatal(err)
		}
		img = res.Image
	default:
		t.Fatalf("LIGHT_FP8_MODEL %q: flux3 or zimage", model)
	}
	genS := time.Since(t0).Seconds()
	stepS := 0.0
	if n := len(marks); n > 1 {
		stepS = marks[n-1].Sub(marks[0]).Seconds() / float64(n-1)
	}
	c, err := img.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	px := tensor.MustSlice[float32](c)
	if err := (Image{Pixels: c}).SavePNG(out + ".png"); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(out + ".f32")
	if err != nil {
		t.Fatal(err)
	}
	if err := binary.Write(f, binary.LittleEndian, px); err != nil {
		t.Fatal(err)
	}
	f.Close()
	rep := map[string]any{"model": model, "transformer": tf, "f32_compute": f32, "width": W, "height": H,
		"steps": len(marks), "load_s": loadS, "generate_s": genS, "step_s": stepS,
		"peak_step_mem_gib": float64(peak) / (1 << 30), "device_mem_gib": float64(total) / (1 << 30)}
	if ref != nil && len(ref.Image) == len(px) {
		var sum, mx float64
		for i := range px {
			d := math.Abs(float64(px[i] - ref.Image[i]))
			sum += d
			mx = math.Max(mx, d)
		}
		rep["vs_diffusers_mean"], rep["vs_diffusers_max"] = sum/float64(len(px)), mx
	}
	raw, _ := json.MarshalIndent(rep, "", "  ")
	if err := os.WriteFile(out+".json", raw, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("%s", raw)
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
