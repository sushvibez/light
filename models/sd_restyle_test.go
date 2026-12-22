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

// The restyle path (ROADMAP 1.4 item 5) on tiny pipelines against diffusers
// (scripts/verify/ref_sd_restyle.py, 48 x 32, explicit initial and
// per-step noise), on the CPU and WebGPU:
//   - live LoRAs: two LoRAs attached as side branches (kohya with conv
//     adapters and text encoder, PEFT with lora_adapter_metadata), the
//     prompt embedding and one UNet forward at five mixes against
//     set_adapters(["a", "b"], adapter_weights=[wa, wb]); the same mix
//     merged into the weights; kohya's SGM names read as the same adapter;
//   - samplers: SD-Turbo's Euler (trailing; SD 2.x layout: GELU text
//     encoder, "!" padding, linear projections), with v-prediction and
//     CFG; SDXL-Turbo's Euler ancestral; LCM with LoRAs;
//   - Restyler: ControlNet image-to-image with a depth image and two LoRAs
//     cross-faded over two frames, SD and SDXL.

type restyleRun struct {
	Noise     []float32   `json:"noise"`
	StepNoise [][]float32 `json:"step_noise"`
	Image     []float32   `json:"image"`
	W         []float64   `json:"w"`
}

type restyleMix struct {
	W      []float64 `json:"w"`
	Ctx    []float32 `json:"ctx"`
	Pooled []float32 `json:"pooled"`
	Eps    []float32 `json:"eps"`
}

type restyleLoRARef struct {
	T      int          `json:"t"`
	Latent []float32    `json:"latent"`
	Mixes  []restyleMix `json:"mixes"`
}

type restyleRef struct {
	Width, Height int
	Prompt        string
	SDLoRA        restyleLoRARef        `json:"sd_lora"`
	SDXLLoRA      restyleLoRARef        `json:"sdxl_lora"`
	Runs          map[string]restyleRun `json:"runs"`
}

func loadRestyleRef(t *testing.T) *restyleRef {
	t.Helper()
	raw, err := os.ReadFile(testfix.Path("testdata/sd-restyle.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref restyleRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	return &ref
}

func restyleDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

func restyleMaxDiff(t *testing.T, x *tensor.Tensor, want []float32) float64 {
	t.Helper()
	x, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if x, err = x.Contiguous(); err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](x)
	if len(got) < len(want) {
		t.Fatalf("%d values, want %d", len(got), len(want))
	}
	md := 0.0
	for i := range want {
		md = math.Max(md, math.Abs(float64(got[i]-want[i])))
	}
	return md
}

func restyleCheck(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
	t.Helper()
	md := restyleMaxDiff(t, x, want)
	t.Logf("%s: max diff %.3g over %d values", name, md, len(want))
	if md > tol {
		t.Errorf("%s differs by %.3g", name, md)
	}
}

// restyleImage compares an (H, W, 3) result with diffusers' (1, 3, H, W).
func restyleImage(t *testing.T, name string, hwc *tensor.Tensor, want []float32, W, H int) {
	t.Helper()
	got := tensor.MustSlice[float32](hwc)
	chw := make([]float32, len(got))
	for c := range 3 {
		for i := range H * W {
			chw[c*H*W+i] = got[i*3+c]
		}
	}
	x, _ := tensor.New(chw, []int{len(chw)}, device.CPU())
	restyleCheck(t, name, x, want, 1e-4)
}

func restylePNG(t *testing.T, name string) image.Image {
	t.Helper()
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

func restyleT(t *testing.T, v []float32, dims []int, dev device.Device) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(v, dims, dev)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func restyleLoRA(t *testing.T, name string) *SDLoRA {
	t.Helper()
	l, err := LoadSDLoRA(testfix.Path("testdata/sd-restyle-loras/") + name + ".safetensors")
	if err != nil {
		t.Fatal(err)
	}
	return l
}

func TestSDLoRALiveMixesMatchDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := loadRestyleRef(t)
	W, H := ref.Width, ref.Height
	lat := []int{1, 4, H / 2, W / 2}
	for _, dev := range restyleDevices() {
		t.Run("sd/"+dev.String(), func(t *testing.T) {
			sd, err := LoadSD15FromHFWithDType(testfix.Path("testdata/sd-tiny-pipe"), dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			a, b := restyleLoRA(t, "sd_a"), restyleLoRA(t, "sd_b")
			if !a.HasTextEncoder() || b.HasTextEncoder() {
				t.Fatalf("text encoder modules: a %v, b %v", a.HasTextEncoder(), b.HasTextEncoder())
			}
			for _, l := range []*SDLoRA{a, b} {
				if err := sd.AttachLoRA(l, 0); err != nil {
					t.Fatal(err)
				}
			}
			r := ref.SDLoRA
			x := restyleT(t, r.Latent, lat, dev)
			temb, _ := TimestepEmbedding([]float32{float32(r.T)}, sd.UNet.Cfg.BlockOutChannels[0], 10000, dev)
			eval := func(name string, m restyleMix) {
				ctx, err := sd.EncodePrompt(ref.Prompt, dev)
				if err != nil {
					t.Fatal(err)
				}
				restyleCheck(t, name+" ctx", ctx, m.Ctx, 1e-5)
				eps, err := sd.UNet.Forward(x, temb, ctx)
				if err != nil {
					t.Fatal(err)
				}
				restyleCheck(t, name+" eps", eps, m.Eps, 1e-4)
			}
			for _, m := range r.Mixes {
				a.SetWeight(m.W[0])
				b.SetWeight(m.W[1])
				eval("live "+fmtW(m.W), m)
			}
			// The merged path: the mix (0.6, 0.4) folded into the weights.
			m := r.Mixes[2]
			a.SetWeight(m.W[0])
			b.SetWeight(m.W[1])
			if err := sd.MergeLoRAs(); err != nil {
				t.Fatal(err)
			}
			if len(sd.LoRAs()) != 0 || sd.UNet.ConvIn.Weight == nil {
				t.Fatal("LoRAs left after merging")
			}
			eval("merged "+fmtW(m.W), m)
		})
		t.Run("sdxl/"+dev.String(), func(t *testing.T) {
			sd, err := LoadSDXLFromHF(testfix.Path("testdata/sdxl-tiny-pipe"), dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			a, b := restyleLoRA(t, "sdxl_a"), restyleLoRA(t, "sdxl_b")
			if !a.HasComponent("te2") {
				t.Fatal("sdxl_a: no second text encoder modules")
			}
			for _, l := range []*SDLoRA{a, b} {
				if err := sd.AttachLoRA(l, 0); err != nil {
					t.Fatal(err)
				}
			}
			r := ref.SDXLLoRA
			x := restyleT(t, r.Latent, lat, dev)
			temb, _ := TimestepEmbedding([]float32{float32(r.T)}, sd.UNet.Cfg.BlockOutChannels[0], 10000, dev)
			eval := func(name string, m restyleMix) *tensor.Tensor {
				c, err := sd.Encode(ref.Prompt, W, H, dev)
				if err != nil {
					t.Fatal(err)
				}
				restyleCheck(t, name+" ctx", c.Ctx, m.Ctx, 1e-5)
				restyleCheck(t, name+" pooled", c.AddEmb, m.Pooled, 1e-5) // AddEmb starts with the pooled text
				eps, err := sd.UNet.ForwardAug(x, temb, c.Ctx, c.AddEmb)
				if err != nil {
					t.Fatal(err)
				}
				restyleCheck(t, name+" eps", eps, m.Eps, 1e-4)
				return eps
			}
			for _, m := range r.Mixes {
				a.SetWeight(m.W[0])
				b.SetWeight(m.W[1])
				eval("live "+fmtW(m.W), m)
			}
			// kohya's SGM names (input_blocks / middle_block / output_blocks)
			// are the same adapter: sdxl_a's UNet part, read from them.
			a.SetWeight(1)
			b.SetWeight(0)
			c, err := sd.Encode(ref.Prompt, W, H, dev)
			if err != nil {
				t.Fatal(err)
			}
			want, err := sd.UNet.ForwardAug(x, temb, c.Ctx, c.AddEmb)
			if err != nil {
				t.Fatal(err)
			}
			sgm := restyleLoRA(t, "sdxl_a_sgm")
			if err := sd.AttachLoRA(sgm, 1); err != nil {
				t.Fatal(err)
			}
			a.SetWeight(0)
			got, err := sd.UNet.ForwardAug(x, temb, c.Ctx, c.AddEmb)
			if err != nil {
				t.Fatal(err)
			}
			wc, _ := want.To(device.CPU())
			restyleCheck(t, "SGM names vs diffusers names", got, tensor.MustSlice[float32](wc), 1e-5)
			sd.DetachLoRA(sgm)
			m := r.Mixes[2]
			a.SetWeight(m.W[0])
			b.SetWeight(m.W[1])
			if err := sd.MergeLoRAs(); err != nil {
				t.Fatal(err)
			}
			eval("merged "+fmtW(m.W), m)
		})
	}
}

func fmtW(w []float64) string {
	b, _ := json.Marshal(w)
	return string(b)
}

func TestSDRestyleTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	ref := loadRestyleRef(t)
	W, H := ref.Width, ref.Height
	lat := []int{1, 4, H / 2, W / 2}
	init, depth := restylePNG(t, "sd-edit-init.png"), restylePNG(t, "sd-restyle-depth.png")
	noises := func(t *testing.T, r restyleRun, dev device.Device) (*tensor.Tensor, []*tensor.Tensor) {
		var zs []*tensor.Tensor
		for _, z := range r.StepNoise {
			zs = append(zs, restyleT(t, z, lat, dev))
		}
		return restyleT(t, r.Noise, lat, dev), zs
	}
	run := func(t *testing.T, name string, dev device.Device, gen func(SDGenerateOpts) (*tensor.Tensor, error), edit func(o *SDGenerateOpts)) {
		t.Helper()
		r, ok := ref.Runs[name]
		if !ok {
			t.Fatalf("no reference run %s", name)
		}
		o := DefaultSDGenerateOpts(ref.Prompt)
		o.Width, o.Height = W, H
		o.Noise, o.StepNoise = noises(t, r, dev)
		edit(&o)
		img, err := gen(o)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		restyleImage(t, name, img, r.Image, W, H)
	}
	for _, dev := range restyleDevices() {
		t.Run("sd2-turbo-layout/"+dev.String(), func(t *testing.T) {
			sd, err := LoadSD15FromHFWithDType(testfix.Path("testdata/sd2-tiny-pipe"), dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			if !sd.PadSet || sd.Sampler.Class != SamplerEuler || !sd.Sampler.FewStep() {
				t.Fatalf("pad set %v (%d), sampler %+v", sd.PadSet, sd.Pad, sd.Sampler)
			}
			gen := func(o SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(o, dev) }
			run(t, "sd2_t2i", dev, gen, func(o *SDGenerateOpts) { o.NumInference, o.GuidanceScale = 1, 0 })
			run(t, "sd2_i2i", dev, gen, func(o *SDGenerateOpts) {
				o.NumInference, o.GuidanceScale, o.InitImage, o.Strength = 4, 0, init, 0.5
			})
			v := sd.Sampler
			v.Prediction = "v_prediction"
			run(t, "sd2_vpred_i2i", dev, gen, func(o *SDGenerateOpts) {
				o.NumInference, o.GuidanceScale, o.InitImage, o.Strength, o.Negative, o.Sampler = 4, 3, init, 0.75, "blurry", &v
			})
		})
		t.Run("samplers/"+dev.String(), func(t *testing.T) {
			sd, err := LoadSD15FromHFWithDType(testfix.Path("testdata/sd-tiny-pipe"), dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			xl, err := LoadSDXLFromHF(testfix.Path("testdata/sdxl-tiny-pipe"), dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			ea := sd.Sampler.With(SamplerEulerA)
			ea.Spacing = "trailing"
			xea := xl.Sampler.With(SamplerEulerA)
			xea.Spacing = "trailing"
			lcm, xlcm := sd.Sampler.With(SamplerLCM), xl.Sampler.With(SamplerLCM)
			gen := func(o SDGenerateOpts) (*tensor.Tensor, error) { return sd.Generate(o, dev) }
			xgen := func(o SDGenerateOpts) (*tensor.Tensor, error) { return xl.Generate(o, dev) }
			run(t, "sd_ea_t2i", dev, gen, func(o *SDGenerateOpts) { o.NumInference, o.GuidanceScale, o.Sampler = 1, 0, &ea })
			run(t, "sdxl_ea_i2i", dev, xgen, func(o *SDGenerateOpts) {
				o.NumInference, o.GuidanceScale, o.InitImage, o.Strength, o.Sampler = 4, 0, init, 0.5, &xea
			})
			run(t, "sdxl_lcm_t2i", dev, xgen, func(o *SDGenerateOpts) { o.NumInference, o.GuidanceScale, o.Sampler = 4, 1, &xlcm })
			a, b := restyleLoRA(t, "sd_a"), restyleLoRA(t, "sd_b")
			if err := sd.AttachLoRA(a, 0.7); err != nil {
				t.Fatal(err)
			}
			if err := sd.AttachLoRA(b, 0.5); err != nil {
				t.Fatal(err)
			}
			run(t, "sd_lcm_i2i_lora", dev, gen, func(o *SDGenerateOpts) {
				o.NumInference, o.GuidanceScale, o.InitImage, o.Strength, o.Sampler = 4, 1, init, 0.5, &lcm
			})
		})
		t.Run("restyler/"+dev.String(), func(t *testing.T) {
			for _, c := range []struct {
				key, repo string
				xl        bool
				loras     [2]string
			}{{"sd", testfix.Path("testdata/sd-tiny-pipe"), false, [2]string{"sd_a", "sd_b"}},
				{"sdxl", testfix.Path("testdata/sdxl-tiny-pipe"), true, [2]string{"sdxl_a", "sdxl_b"}}} {
				cn, err := loadSDControlNetDir(c.repo, "controlnet", dtype.F32, dev)
				if err != nil {
					t.Fatal(err)
				}
				o := RestyleOptions{Prompt: ref.Prompt, Steps: 4, Strength: 0.5, Control: cn, ControlScale: 0.8}
				var rs *Restyler
				var cfg SDSamplerConfig
				if c.xl {
					sd, err := LoadSDXLFromHF(c.repo, dtype.F32, dev)
					if err != nil {
						t.Fatal(err)
					}
					cfg = sd.Sampler
					rs = NewRestylerXL(sd, o, dev)
				} else {
					sd, err := LoadSD15FromHFWithDType(c.repo, dtype.F32, dev)
					if err != nil {
						t.Fatal(err)
					}
					cfg = sd.Sampler
					rs = NewRestyler(sd, o, dev)
				}
				ea := cfg.With(SamplerEulerA)
				ea.Spacing = "trailing"
				rs.opts.Sampler = &ea
				for _, n := range c.loras {
					if err := rs.AddLoRA(restyleLoRA(t, n), 0); err != nil {
						t.Fatal(err)
					}
				}
				for i := range 2 { // a cross-fade: (0.8, 0.2) then (0.2, 0.8)
					name := c.key + "_restyle_" + string(rune('0'+i))
					r := ref.Runs[name]
					n, zs := noises(t, r, dev)
					img, err := rs.Frame(RestyleFrame{Image: init, Control: depth, Noise: n, StepNoise: zs,
						Weights: map[string]float64{c.loras[0]: r.W[0], c.loras[1]: r.W[1]}})
					if err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					restyleImage(t, name, img, r.Image, W, H)
				}
			}
		})
	}
}

// TestSDSamplerSchedules checks the samplers' grids against diffusers'
// set_timesteps (values printed by the diffusers classes for these
// configs).
func TestSDSamplerSchedules(t *testing.T) {
	turbo := DefaultSDSamplerConfig().With(SamplerEulerA)
	turbo.Spacing = "trailing"
	// An outdated steps_offset 0 (an SDXL repo keeps it; SD 1.x / 2.x
	// loaders rewrite it to 1 as diffusers' StableDiffusionPipeline does).
	off0 := DefaultSDSamplerConfig()
	off0.StepsOffset = 0
	for _, c := range []struct {
		cfg  SDSamplerConfig
		n    int
		want []float64
	}{
		{turbo, 1, []float64{999}},
		{turbo, 4, []float64{999, 749, 499, 249}},
		{turbo, 3, []float64{999, 666, 332}},
		{DefaultSDSamplerConfig().With(SamplerEuler), 4, []float64{751, 501, 251, 1}},
		{DefaultSDSamplerConfig(), 4, []float64{751, 501, 251, 1}},
		{off0, 4, []float64{750, 500, 250, 0}},
		{off0.With(SamplerEuler), 4, []float64{750, 500, 250, 0}},
		{DefaultSDSamplerConfig().With(SamplerLCM), 4, []float64{999, 759, 499, 259}},
		{DefaultSDSamplerConfig().With(SamplerLCM), 1, []float64{999}},
	} {
		s, err := newSDSampler(c.cfg, c.n)
		if err != nil {
			t.Fatal(err)
		}
		var got []float64
		for i := range s.steps() {
			got = append(got, s.timestep(i))
		}
		if len(got) != len(c.want) {
			t.Errorf("%s %d steps: %v, want %v", c.cfg.Class, c.n, got, c.want)
			continue
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Errorf("%s %d steps: %v, want %v", c.cfg.Class, c.n, got, c.want)
				break
			}
		}
	}
}

// TestSDWeightDTypes: an SD model loads at the type asked for or not at all
// (F16 once gave an F32 UNet without a word), and on CUDA BF16 and F16 are
// sdMixed's: F32 streams around 16-bit convolutions and GEMMs, whose pictures stay close to
// diffusers' F32 ones with a ControlNet and live or merged LoRAs (the layers'
// own path, which the fused one leaves to them).
func TestSDWeightDTypes(t *testing.T) {
	testfix.Need(t)
	for _, load := range []func(dtype.DType) error{
		func(dt dtype.DType) error {
			_, err := LoadSD15FromHFWithDType(testfix.Path("testdata/sd-tiny-pipe"), dt, device.CPU())
			return err
		},
		func(dt dtype.DType) error {
			_, err := LoadSDXLFromHF(testfix.Path("testdata/sdxl-tiny-pipe"), dt, device.CPU())
			return err
		},
		func(dt dtype.DType) error {
			_, err := LoadSDControlNet(testfix.Path("testdata/sd-tiny-pipe/controlnet"), dt, device.CPU())
			return err
		},
	} {
		if err := load(dtype.F32); err != nil {
			t.Error(err)
		}
		if err := load(dtype.F16); err == nil {
			t.Error("F16 weights on the CPU: no error")
		}
	}

	if !device.CUDAAvailable() {
		t.Skip("no CUDA: 16-bit pictures not checked")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	ref := loadRestyleRef(t)
	W, H := ref.Width, ref.Height
	lat := []int{1, 4, H / 2, W / 2}
	init, depth := restylePNG(t, "sd-edit-init.png"), restylePNG(t, "sd-restyle-depth.png")
	for _, xl := range []bool{false, true} {
		key, repo := "sd", testfix.Path("testdata/sd-tiny-pipe")
		if xl {
			key, repo = "sdxl", testfix.Path("testdata/sdxl-tiny-pipe")
		}
		for _, dt := range []dtype.DType{dtype.F32, dtype.BF16, dtype.F16} {
			tol := map[dtype.DType]float64{dtype.F32: 1e-4, dtype.BF16: 0.03, dtype.F16: 5e-3}[dt]
			cn, err := LoadSDControlNet(repo+"/controlnet", dt, dev)
			if err != nil {
				t.Fatal(err)
			}
			o := RestyleOptions{Prompt: ref.Prompt, Steps: 4, Strength: 0.5, Control: cn, ControlScale: 0.8}
			var rs *Restyler
			var cfg SDSamplerConfig
			var unet *SDUNet
			var merge func() error
			if xl {
				sd, err := LoadSDXLFromHF(repo, dt, dev)
				if err != nil {
					t.Fatal(err)
				}
				cfg, unet, merge, rs = sd.Sampler, sd.UNet, sd.MergeLoRAs, NewRestylerXL(sd, o, dev)
			} else {
				sd, err := LoadSD15FromHFWithDType(repo, dt, dev)
				if err != nil {
					t.Fatal(err)
				}
				cfg, unet, merge, rs = sd.Sampler, sd.UNet, sd.MergeLoRAs, NewRestyler(sd, o, dev)
			}
			if s, c := unet.ConvIn.Weight.DType(), unet.Mid.R0.Conv1.Weight.DType(); s != dtype.F32 || c != dt {
				t.Errorf("%s at %v: streams %v, convolutions %v", key, dt, s, c)
			}
			ea := cfg.With(SamplerEulerA)
			ea.Spacing = "trailing"
			rs.opts.Sampler = &ea
			a, b := restyleLoRA(t, key+"_a"), restyleLoRA(t, key+"_b")
			for _, l := range []*SDLoRA{a, b} {
				if err := rs.AddLoRA(l, 0); err != nil {
					t.Fatal(err)
				}
			}
			frame := func(name, what string, weights bool) {
				t.Helper()
				r := ref.Runs[name]
				var zs []*tensor.Tensor
				for _, z := range r.StepNoise {
					zs = append(zs, restyleT(t, z, lat, dev))
				}
				f := RestyleFrame{Image: init, Control: depth, Noise: restyleT(t, r.Noise, lat, dev), StepNoise: zs}
				if weights {
					f.Weights = map[string]float64{key + "_a": r.W[0], key + "_b": r.W[1]}
				}
				img, err := rs.Frame(f)
				if err != nil {
					t.Fatalf("%s at %v: %v", name, dt, err)
				}
				got, d := tensor.MustSlice[float32](img), 0.0
				for c := range 3 {
					for i := range H * W {
						d = math.Max(d, math.Abs(float64(got[i*3+c]-r.Image[c*H*W+i])))
					}
				}
				t.Logf("%s at %v, %s: max diff %.3g", name, dt, what, d)
				if d > tol {
					t.Errorf("%s at %v, %s: max diff %.3g", name, dt, what, d)
				}
			}
			frame(key+"_restyle_0", "live LoRAs", true)
			frame(key+"_restyle_1", "live LoRAs", true)
			if err := merge(); err != nil { // run 1's mix, the one set last
				t.Fatal(err)
			}
			frame(key+"_restyle_1", "merged LoRAs", false)
		}
	}
}
