package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// The SD 1.5 / SDXL editing paths on tiny pipelines against diffusers
// (scripts/verify/ref_sd_edit.py, 48 x 32, 4 DDIM steps, explicit noise):
// text-to-image, image-to-image, inpainting with an inpainting UNet and
// with a plain UNet (known region pasted back), ControlNet, plus the
// inpainting mask / masked-image latents and the ControlNet residuals; on
// the CPU and WebGPU.
func TestSDEditTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/sd-edit.json"))
	if err != nil {
		t.Fatal(err)
	}
	type run struct {
		Noise []float32 `json:"noise"`
		Image []float32 `json:"image"`
	}
	var ref struct {
		Width, Height, Steps int
		Prompt               string
		SD                   struct {
			Guidance           float32
			T2I                run         `json:"t2i"`
			I2I                run         `json:"i2i"`
			Inpaint            run         `json:"inpaint"`
			Inpaint075         run         `json:"inpaint_075"`
			InpaintBlend       run         `json:"inpaint_blend"`
			Control            run         `json:"control"`
			MaskLatents        []float32   `json:"mask_latents"`
			MaskedImageLatents []float32   `json:"masked_image_latents"`
			ControlT0          int         `json:"control_t0"`
			ControlDown        [][]float32 `json:"control_down"`
			ControlMid         []float32   `json:"control_mid"`
		} `json:"sd"`
		SDXL struct {
			Guidance     float32
			T2I          run `json:"t2i"`
			I2I          run `json:"i2i"`
			Inpaint      run `json:"inpaint"`
			InpaintBlend run `json:"inpaint_blend"`
			Control      run `json:"control"`
		} `json:"sdxl"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	load := func(name string) image.Image {
		f, err := os.Open(testfix.Path("testdata/" + name))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		img, err := png.Decode(f)
		if err != nil {
			t.Fatal(err)
		}
		return img
	}
	init, mask, ctl := load("sd-edit-init.png"), load("sd-edit-mask.png"), load("sd-edit-control.png")
	W, H := ref.Width, ref.Height
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	maxDiff := func(got, want []float32) float64 {
		if len(got) != len(want) {
			t.Fatalf("%d values, want %d", len(got), len(want))
		}
		md := 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		return md
	}
	check := func(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
		t.Helper()
		x, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		md := maxDiff(tensor.MustSlice[float32](x), want)
		t.Logf("%s: max diff %.3g over %d values", name, md, len(want))
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	// image compares an (H, W, 3) result with diffusers' (1, 3, H, W).
	image := func(t *testing.T, name string, hwc *tensor.Tensor, want []float32) {
		t.Helper()
		got := tensor.MustSlice[float32](hwc)
		chw := make([]float32, len(got))
		for c := range 3 {
			for i := range H * W {
				chw[c*H*W+i] = got[i*3+c]
			}
		}
		md := maxDiff(chw, want)
		t.Logf("%s: max diff %.3g over %d values", name, md, len(want))
		if md > 1e-4 {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	type gen func(SDGenerateOpts) (*tensor.Tensor, error)
	cases := func(t *testing.T, dev device.Device, g gen, swap func(inpaint bool), net *SDControlNet, guidance float32,
		runs map[string]run, i2iStrength, inpaintStrength float32) {
		noise := func(r run) *tensor.Tensor {
			n, err := tensor.New(r.Noise, []int{1, 4, H / 2, W / 2}, dev)
			if err != nil {
				t.Fatal(err)
			}
			return n
		}
		base := DefaultSDGenerateOpts(ref.Prompt)
		base.Width, base.Height, base.NumInference, base.GuidanceScale = W, H, ref.Steps, guidance
		for _, c := range []struct {
			name string
			edit func(o *SDGenerateOpts)
		}{
			{"t2i", func(o *SDGenerateOpts) {}},
			{"i2i", func(o *SDGenerateOpts) { o.InitImage, o.Strength = init, i2iStrength }},
			{"inpaint", func(o *SDGenerateOpts) { o.InitImage, o.Mask, o.Strength = init, mask, inpaintStrength }},
			{"inpaint_075", func(o *SDGenerateOpts) { o.InitImage, o.Mask, o.Strength = init, mask, 0.75 }},
			{"inpaint_blend", func(o *SDGenerateOpts) { o.InitImage, o.Mask, o.Strength = init, mask, 1 }},
			{"control", func(o *SDGenerateOpts) { o.Controls = []SDControl{{Net: net, Image: ctl, Scale: 0.8}} }},
		} {
			r, ok := runs[c.name]
			if !ok {
				continue
			}
			o := base
			o.Noise = noise(r)
			c.edit(&o)
			swap(c.name == "inpaint" || c.name == "inpaint_075")
			img, err := g(o)
			swap(false)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			image(t, c.name, img, r.Image)
		}
	}
	for _, dev := range devs {
		t.Run("sd/"+dev.String(), func(t *testing.T) {
			var repo = testfix.Path("testdata/sd-tiny-pipe")
			sd, err := LoadSD15FromHFWithDType(repo, dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			if sd.LatentScale != 2 || sd.ScalingFactor != 0.18215 {
				t.Fatalf("latent scale %d, scaling factor %g", sd.LatentScale, sd.ScalingFactor)
			}
			u9, err := loadSDUNetRepo(repo, "unet_inpaint", "", SDUNetSD15(), dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			cn, err := loadSDControlNetDir(repo, "controlnet", dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			plain := sd.UNet
			swap := func(inp bool) {
				sd.UNet = plain
				if inp {
					sd.UNet = u9
				}
			}
			s := ref.SD
			cases(t, dev, func(o SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(o, dev) }, swap, cn, s.Guidance,
				map[string]run{"t2i": s.T2I, "i2i": s.I2I, "inpaint": s.Inpaint, "inpaint_075": s.Inpaint075,
					"inpaint_blend": s.InpaintBlend, "control": s.Control}, 0.75, 1)

			// Intermediates: the latent mask and masked-image latents ...
			o := DefaultSDGenerateOpts(ref.Prompt)
			o.Width, o.Height, o.NumInference, o.InitImage, o.Mask, o.Strength = W, H, ref.Steps, init, mask, 1
			e, err := sdPrepare(o, u9, sd.Encoder, NewDDIMScheduler(ref.Steps), sd.ScalingFactor, 2, dev)
			if err != nil {
				t.Fatal(err)
			}
			check(t, "mask latents", e.loop.mask, s.MaskLatents, 0)
			check(t, "masked image latents", e.loop.maskedLat, s.MaskedImageLatents, 1e-5)
			// ... and the ControlNet residuals at the first step (cond half).
			ids, _ := tokensToI64Tensor(sd.Tokenizer.Encode(ref.Prompt, sd.TextEncoder.Cfg.MaxPosition), dev)
			ctx, err := sd.TextEncoder.Forward(ids)
			if err != nil {
				t.Fatal(err)
			}
			temb, _ := TimestepEmbedding([]float32{float32(s.ControlT0)}, 32, 10000, dev)
			lat, _ := tensor.New(s.Control.Noise, []int{1, 4, H / 2, W / 2}, dev)
			img, _ := tensor.New(sdPixels(ctl, W, H, 0, 1), []int{1, 3, H, W}, dev)
			down, mid, err := cn.Forward(lat, temb, ctx, nil, img, 0.8)
			if err != nil {
				t.Fatal(err)
			}
			if len(down) != len(s.ControlDown) {
				t.Fatalf("%d down residuals, want %d", len(down), len(s.ControlDown))
			}
			for i, d := range down {
				check(t, "controlnet down residual "+string(rune('0'+i)), d, s.ControlDown[i], 1e-5)
			}
			check(t, "controlnet mid residual", mid, s.ControlMid, 1e-5)
		})
		t.Run("sdxl/"+dev.String(), func(t *testing.T) {
			var repo = testfix.Path("testdata/sdxl-tiny-pipe")
			sd, err := LoadSDXLFromHF(repo, dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			if sd.Pad2 == 0 || !sd.ForceZeros {
				t.Fatalf("tokenizer_2 pad %d, force zeros %v", sd.Pad2, sd.ForceZeros)
			}
			u9, err := loadSDUNetRepo(repo, "unet_inpaint", "", SDUNetSDXL(), dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			cn, err := loadSDControlNetDir(repo, "controlnet", dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			plain := sd.UNet
			swap := func(inp bool) {
				sd.UNet = plain
				if inp {
					sd.UNet = u9
				}
			}
			s := ref.SDXL
			cases(t, dev, func(o SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(o, dev) }, swap, cn, s.Guidance,
				map[string]run{"t2i": s.T2I, "i2i": s.I2I, "inpaint": s.Inpaint, "inpaint_blend": s.InpaintBlend,
					"control": s.Control}, 0.6, 0.9999)
		})
	}
}
