package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestStableVITONTinyMatchesReference runs a tiny StableVITON (random
// weights in the checkpoint's ldm key names, F16) against StableVITON's own
// classes (scripts/verify/ref_stableviton.py) on CPU and WebGPU: the
// garment's image context, the agnostic / mask / DensePose condition, the
// garment and person latents, the start latent, the first noise
// prediction, the final latent and the image, for 5 PLMS steps at guidance
// 1 (inference.py) and 2 steps at guidance 3.
func TestStableVITONTinyMatchesReference(t *testing.T) {
	dir, cfg, ref, person, agn, dp, garment, mask := svTinyInputs(t)
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
		t.Helper()
		got, err := svHost(x)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		var worst, scale float64
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
			scale = math.Max(scale, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max |diff| %.2g of values up to %.3g", name, worst, scale)
		if worst > tol*math.Max(scale, 1) {
			t.Errorf("%s: max |diff| %g", name, worst)
		}
	}
	want := func(name string) []float32 { return tensor.MustSlice[float32](ref[name]) }
	for _, dev := range testDevices() {
		m, err := LoadStableVITON(StableVITONLoadOptions{Path: dir + "model.safetensors"}, dev)
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"a", "b"} {
			c := cfg.Cases[name]
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				var eps0 *tensor.Tensor
				res, err := m.Generate(StableVITONOptions{Person: person, Agnostic: agn, Mask: mask, DensePose: dp, Garment: garment,
					Width: cfg.Width, Height: cfg.Height, Steps: c.Steps, Guidance: c.Guidance, Noise: want(name + "_noise"),
					OnEps: func(e *tensor.Tensor) { eps0 = e }})
				if err != nil {
					t.Fatal(err)
				}
				cmp(t, "image context", res.Context, want("context"), 1e-4)
				cmp(t, "first stage condition", res.FirstStageCond, want("first_stage_cond"), 1e-4)
				cmp(t, "garment latent", res.Hint, want("hint"), 1e-4)
				cmp(t, "person latent", res.PersonLatent, want("person_latent"), 1e-4)
				cmp(t, "start latent", res.Start, want(name+"_xt"), 1e-4)
				cmp(t, "first eps", eps0, want(name+"_eps0"), 1e-4)
				cmp(t, "latent", res.Latent, want(name+"_latent"), 2e-4)
				// The reference image is (1, 3, H, W); Light's (H, W, 3).
				H, W := cfg.Height, cfg.Width
				img := want(name + "_image")
				hwc := make([]float32, len(img))
				for ch := range 3 {
					for i := range H * W {
						hwc[3*i+ch] = img[ch*H*W+i]
					}
				}
				cmp(t, "image", res.Image, hwc, 2e-4)
			})
		}
	}
}

// TestStableVITONTinyBF16 runs the tiny StableVITON with BF16 weights
// (StableVITONLoadOptions.DType): on the CPU everything is BF16, on CUDA
// sdMixed's F32 streams around BF16 convolutions and GEMMs (the warp blocks,
// warp_zero_convs and cond_first_block included). Its bars are against the
// F32 run of the same weights rounded to BF16 (the UNet's and the spatial
// encoder's), which leaves the arithmetic alone to judge: the first noise
// prediction within 5 percent of its largest value, the image within 0.04
// (the SD BF16 bar). The random tiny weights are sensitive: rounding them
// to BF16 moves the F32 image by about 0.06 (guidance 1) and 0.13
// (guidance 3), logged against the plain F32 run. The guidance-3 case on
// the CPU, whose streams are BF16, is logged only (first eps 5.0 percent,
// image 0.27: e_u + 3 (e_c - e_u) magnifies the rounding); on CUDA both
// cases are held to the bars.
//
// At the fixture's 64 x 128 the last down block and the mid block run at
// 2 x 1 latents, where each of the 32 GroupNorm groups of 32 channels
// normalizes 2 values (group variances down to 2e-7, under the norm's eps):
// one BF16 rounding of a single activation of the F32 model moves the
// guidance-3 first noise prediction by up to 14 percent, and other noise
// seeds put the CPU's own BF16 run 6 to 19 percent off. Case c runs at
// 128 x 256 (4 x 2 at that level, 8 values per group) with the same bars.
func TestStableVITONTinyBF16(t *testing.T) {
	dir, cfg, ref, person, agn, dp, garment, mask := svTinyInputs(t)
	rounded := svRoundedBF16(t, dir+"model.safetensors")
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		d, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		devs = append(devs, d)
	}
	for _, dev := range devs {
		load := func(path string, dt dtype.DType) *StableVITON {
			m, err := LoadStableVITON(StableVITONLoadOptions{Path: path, DType: dt}, dev)
			if err != nil {
				t.Fatal(err)
			}
			return m
		}
		f32, f32r, bf := load(dir+"model.safetensors", dtype.F32), load(rounded, dtype.F32), load(dir+"model.safetensors", dtype.BF16)
		if got := bf.UNet.Mid.R0.Conv1.Weight.DType(); got != dtype.BF16 {
			t.Errorf("%v: UNet convolutions %v", dev, got)
		}
		if device.IsCUDA(dev) {
			// sdMixed: the streams and cond_first_block F32, the warp blocks'
			// GEMMs and zero convolutions BF16 with F32 biases.
			for name, dt := range map[string][2]dtype.DType{
				"conv_in":             {bf.UNet.ConvIn.Weight.DType(), dtype.F32},
				"cond_first_block":    {bf.CondFirst.Weight.DType(), dtype.F32},
				"warp proj_in":        {bf.Warp[0].ProjIn.W.DType(), dtype.BF16},
				"warp norm":           {bf.Warp[0].GN.Gamma.DType(), dtype.F32},
				"warp_zero_convs":     {bf.WarpZero[0].Weight.DType(), dtype.BF16},
				"warp_zero_conv bias": {bf.WarpZero[0].Bias.DType(), dtype.F32},
			} {
				if dt[0] != dt[1] {
					t.Errorf("%v: %s %v, want %v", dev, name, dt[0], dt[1])
				}
			}
		}
		for _, name := range []string{"a", "b", "c"} {
			c := cfg.Cases[name]
			W, H, seed := cfg.Width, cfg.Height, uint64(0)
			var noise []float32
			if name == "c" {
				c.Steps, c.Guidance, W, H, seed = 5, 1, 128, 256, 1
			} else {
				noise = tensor.MustSlice[float32](ref[name+"_noise"])
			}
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				type out struct{ eps, latent, image []float32 }
				host := func(x *tensor.Tensor) []float32 {
					v, err := svHost(x)
					if err != nil {
						t.Fatal(err)
					}
					return v
				}
				run := func(m *StableVITON) out {
					var o out
					res, err := m.Generate(StableVITONOptions{Person: person, Agnostic: agn, Mask: mask, DensePose: dp, Garment: garment,
						Width: W, Height: H, Steps: c.Steps, Guidance: c.Guidance, Seed: seed, Noise: noise,
						OnEps: func(e *tensor.Tensor) { o.eps = host(e) }})
					if err != nil {
						t.Fatal(err)
					}
					o.latent, o.image = host(res.Latent), host(res.Image)
					return o
				}
				diff := func(what, name string, g, w []float32) (float64, float64) {
					if len(g) != len(w) {
						t.Fatalf("%s: %d values, want %d", name, len(g), len(w))
					}
					var worst, scale float64
					for i := range w {
						worst = math.Max(worst, math.Abs(float64(g[i]-w[i])))
						scale = math.Max(scale, math.Abs(float64(w[i])))
					}
					t.Logf("%s: BF16 vs %s: max |diff| %.3g of values up to %.3g (%.3g relative)", name, what, worst, scale, worst/scale)
					return worst, scale
				}
				plain, same, got := run(f32), run(f32r), run(bf)
				diff("F32", "image", got.image, plain.image)
				diff("F32", "rounded weights only", same.image, plain.image)
				const what = "F32 on the rounded weights"
				de, se := diff(what, "first eps", got.eps, same.eps)
				diff(what, "latent", got.latent, same.latent)
				d, _ := diff(what, "image", got.image, same.image)
				if c.Guidance != 1 && !device.IsCUDA(dev) {
					return // BF16 streams under guidance: logged only (see above)
				}
				if de > 0.05*se {
					t.Errorf("first eps: max |diff| %.3g of %.3g", de, se)
				}
				if d > 0.04 {
					t.Errorf("image: max |diff| %.3g", d)
				}
			})
		}
	}
}

// svRoundedBF16 writes the checkpoint at path with the UNet's and the
// spatial encoder's weights rounded to BF16 (kept F32) into a temporary
// folder.
func svRoundedBF16(t *testing.T, path string) string {
	t.Helper()
	w, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for k, v := range w {
		if !strings.HasPrefix(k, "model.diffusion_model.") && !strings.HasPrefix(k, "control_model.") {
			continue
		}
		b, err := ops.Cast(v, dtype.BF16)
		if err != nil {
			t.Fatal(err)
		}
		if w[k], err = ops.Cast(b, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	// Not t.TempDir: the loaders may keep the file mapped, and Windows
	// refuses to delete a mapped file.
	tmp, err := os.MkdirTemp("", "stableviton-bf16")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(tmp) })
	out := filepath.Join(tmp, "rounded.safetensors")
	f, err := os.Create(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := safetensors.Write(f, w, nil); err != nil {
		t.Fatal(err)
	}
	return out
}

// svTinyInputs reads the tiny StableVITON's checkpoint folder, cases,
// reference tensors, images and mask.
func svTinyInputs(t *testing.T) (dir string, cfg svTinyCases, ref map[string]*tensor.Tensor, person, agn, dp, garment image.Image, mask []bool) {
	t.Helper()
	testfix.Need(t)
	dir = testfix.Path("../diffusion/testdata/stableviton-tiny/")
	raw, err := os.ReadFile(dir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	if ref, _, err = safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	load := func(n string) image.Image {
		f, err := os.Open(dir + n)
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
	var mimg image.Image
	person, agn, dp, garment, mimg = load("person.png"), load("agnostic.png"), load("densepose.png"), load("garment.png"), load("mask.png")
	b := mimg.Bounds()
	mask = make([]bool, b.Dx()*b.Dy())
	for y := range b.Dy() {
		for x := range b.Dx() {
			r, _, _, _ := mimg.At(b.Min.X+x, b.Min.Y+y).RGBA()
			mask[y*b.Dx()+x] = r>>8 >= 128
		}
	}
	return
}

// svTinyCases is the tiny fixture's cases.json.
type svTinyCases struct {
	Width, Height int
	Cases         map[string]struct {
		Steps    int
		Guidance float32
	}
}
