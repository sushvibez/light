package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestSDLoRAFusedCUDA: with live LoRAs attached, the UNet's resnets stay on
// the fused CUDA kernels (the LoRAs run beside the fused convolutions) and
// give what the separate ops give, and at F32 what diffusers gives, at
// every mix of the two adapters. (The tiny UNets' attention heads are too
// narrow for the fused transformer: TestSDTransformerLoRAFusedCUDA.)
func TestSDLoRAFusedCUDA(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	ref := loadRestyleRef(t)
	W, H := ref.Width, ref.Height
	lat := []int{1, 4, H / 2, W / 2}
	for _, xl := range []bool{false, true} {
		for _, dt := range []dtype.DType{dtype.F32, dtype.F16, dtype.BF16} {
			name, mixes := "sd/", ref.SDLoRA
			if xl {
				name, mixes = "sdxl/", ref.SDXLLoRA
			}
			t.Run(name+dt.String(), func(t *testing.T) {
				var unet *SDUNet
				var a, b *SDLoRA
				var eps func() *tensor.Tensor
				x := restyleT(t, mixes.Latent, lat, dev)
				if xl {
					sd, err := LoadSDXLFromHF(testfix.Path("testdata/sdxl-tiny-pipe"), dt, dev)
					if err != nil {
						t.Fatal(err)
					}
					a, b = restyleLoRA(t, "sdxl_a"), restyleLoRA(t, "sdxl_b")
					for _, l := range []*SDLoRA{a, b} {
						if err := sd.AttachLoRA(l, 0); err != nil {
							t.Fatal(err)
						}
					}
					unet = sd.UNet
					temb, _ := TimestepEmbedding([]float32{float32(mixes.T)}, unet.Cfg.BlockOutChannels[0], 10000, dev)
					eps = func() *tensor.Tensor {
						c, err := sd.Encode(ref.Prompt, W, H, dev)
						if err == nil {
							var e *tensor.Tensor
							if e, err = unet.ForwardAug(x, temb, c.Ctx, c.AddEmb); err == nil {
								return e
							}
						}
						t.Fatal(err)
						return nil
					}
				} else {
					sd, err := LoadSD15FromHFWithDType(testfix.Path("testdata/sd-tiny-pipe"), dt, dev)
					if err != nil {
						t.Fatal(err)
					}
					a, b = restyleLoRA(t, "sd_a"), restyleLoRA(t, "sd_b")
					for _, l := range []*SDLoRA{a, b} {
						if err := sd.AttachLoRA(l, 0); err != nil {
							t.Fatal(err)
						}
					}
					unet = sd.UNet
					temb, _ := TimestepEmbedding([]float32{float32(mixes.T)}, unet.Cfg.BlockOutChannels[0], 10000, dev)
					eps = func() *tensor.Tensor {
						ctx, err := sd.EncodePrompt(ref.Prompt, dev)
						if err == nil {
							var e *tensor.Tensor
							if e, err = unet.Forward(x, temb, ctx); err == nil {
								return e
							}
						}
						t.Fatal(err)
						return nil
					}
				}
				sdLoRAFusedCheck(t, unet, dev)
				run := func(w [2]float64) (fused, sep []float32) {
					a.SetWeight(w[0])
					b.SetWeight(w[1])
					fused = restyleF32(t, eps())
					t.Setenv("LIGHT_SD_UNFUSED", "1")
					t.Setenv("LIGHT_SD_ATTN", "gemm")
					sep = restyleF32(t, eps())
					t.Setenv("LIGHT_SD_UNFUSED", "")
					t.Setenv("LIGHT_SD_ATTN", "")
					return fused, sep
				}
				pf, plain := run([2]float64{0, 0})
				for _, m := range mixes.Mixes {
					fused, sep := run([2]float64{m.W[0], m.W[1]})
					sdLoRAFusedCompare(t, "mix "+fmtW(m.W), dt, fused, sep, pf, plain)
					if dt == dtype.F32 { // the separate ops on CUDA are as far (the CPU: 1e-4)
						restyleCheck(t, "mix "+fmtW(m.W)+" vs diffusers", restyleT(t, fused, x.Shape().Dims(), device.CPU()), m.Eps, 2e-4)
					}
				}
			})
		}
	}
}

// sdLoRAFusedCheck: every resnet of u that carries a live LoRA would run
// fused for an F32 CUDA input, and some do carry one.
func sdLoRAFusedCheck(t *testing.T, u *SDUNet, dev device.Device) {
	t.Helper()
	var rs []*resnetBlock2D
	for _, b := range u.DownBlocks {
		if b.CA != nil {
			rs = append(rs, b.CA.Resnets...)
		} else {
			rs = append(rs, b.Plain.Resnets...)
		}
	}
	rs = append(rs, u.Mid.R0, u.Mid.R1)
	for _, b := range u.UpBlocks {
		if b.CA != nil {
			rs = append(rs, b.CA.Resnets...)
		} else {
			rs = append(rs, b.Plain.Resnets...)
		}
	}
	zeros := func(dims ...int) *tensor.Tensor {
		z, err := tensor.Zeros(dtype.F32, dims, dev)
		if err != nil {
			t.Fatal(err)
		}
		return z
	}
	nr := 0
	for _, r := range rs {
		if r.Conv1.LoRA == nil && r.Conv2.LoRA == nil {
			continue
		}
		nr++
		if !r.fusedOK(zeros(1, r.in, 8, 8), nil) {
			t.Errorf("a resnet (%d → %d) with a live LoRA runs unfused", r.in, r.out)
		}
	}
	t.Logf("%d resnets with live LoRAs", nr)
	if nr == 0 {
		t.Error("no resnet carries a LoRA")
	}
}

func restyleF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	x, err := x.To(device.CPU())
	if err == nil && x.DType() != dtype.F32 {
		x, err = castNil(x, dtype.F32)
	}
	if err == nil {
		x, err = x.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), tensor.MustSlice[float32](x)[x.Offset():x.Offset()+x.NumElements()]...)
}

// sdLoRAFusedCompare checks the fused result against the separate ops',
// given both without the LoRAs (pf, plain): the two round in other places
// (at 16 bits the fused path hands the LoRAs 16-bit inputs, as a 16-bit
// diffusers run does), so the limit is twice their plain difference plus a
// small share of what the LoRAs change (0.1 % at F32, 2 % at 16 bits). A
// LoRA dropped or added twice is off by about all of that change.
func sdLoRAFusedCompare(t *testing.T, what string, dt dtype.DType, fused, sep, pf, plain []float32) {
	t.Helper()
	rel := func(p, q []float32) float64 {
		var e, v float64
		for i := range p {
			e += math.Pow(float64(p[i]-q[i]), 2)
			v += float64(q[i]) * float64(q[i])
		}
		return math.Sqrt(e / v)
	}
	r, base, effect := rel(fused, sep), rel(pf, plain), rel(sep, plain)
	share := 1e-3
	if dt != dtype.F32 {
		share = 0.02
	}
	tol := 1e-6 + 2*base + share*effect
	t.Logf("%s: fused vs separate ops %.2g (without the LoRAs %.2g); the LoRAs change it by %.2g", what, r, base, effect)
	if !(r <= tol) {
		t.Errorf("%s: fused differs from the separate ops by %.3g (at most %.3g)", what, r, tol)
	}
	if effect < 0.03 && what != "mix [0,0]" {
		t.Errorf("%s: the LoRAs change the result by only %.2g", what, effect)
	}
}

// TestSDTransformerLoRAFusedCUDA: a transformer with 64-wide heads and live
// LoRAs (F32 and 16-bit factors, two on some layers) on every projection
// runs on the fused kernels and gives what the separate ops give, with its
// weights at F32, F16 and BF16.
func TestSDTransformerLoRAFusedCUDA(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	const C, heads, ctxDim, S = 128, 2, 96, 8
	rng := rand.New(rand.NewPCG(3, 4))
	randT := func(sc float64, dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * sc)
		}
		x, err := tensor.New(v, dims, device.CPU())
		if err == nil {
			x, err = x.To(dev)
		}
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.F16, dtype.BF16} {
		t.Run(dt.String(), func(t *testing.T) {
			tr, err := newTransformer2DModel(C, heads, ctxDim, 2, dtype.F32, dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, p := range tr.parameters() {
				if err := p.CopyFrom(randT(0.03, p.Shape().Dims()...)); err != nil {
					t.Fatal(err)
				}
			}
			norms := []*tensor.Tensor{tr.GN.Gamma}
			var ls []*nn.Linear
			ls = append(ls, tr.ProjIn, tr.ProjOut)
			for _, b := range tr.Blocks {
				norms = append(norms, b.N1.Gamma, b.N2.Gamma, b.N3.Gamma)
				ls = append(ls, b.Attn1.QProj, b.Attn1.KProj, b.Attn1.VProj, b.Attn1.OProj,
					b.Attn2.QProj, b.Attn2.KProj, b.Attn2.VProj, b.Attn2.OProj, b.FF.GEGLU.Proj, b.FF.Out)
			}
			for _, g := range norms {
				one, err := ops.Affine(randT(0.1, g.Shape().Dims()...), 1, 1)
				if err == nil {
					err = g.CopyFrom(one)
				}
				if err != nil {
					t.Fatal(err)
				}
			}
			mixA, mixB := &nn.LoRAMix{Name: "a"}, &nn.LoRAMix{Name: "b"}
			for i, l := range ls {
				in, out := l.InFeatures(), l.OutFeatures()
				if dt != dtype.F32 {
					w, err := ops.Cast(l.W, dt)
					if err == nil {
						err = l.SetWeight(w)
					}
					if err != nil {
						t.Fatal(err)
					}
				}
				ad, err := nn.NewLoRA(randT(0.15, 4, in), randT(0.15, out, 4), 0.5, dev)
				if err != nil {
					t.Fatal(err)
				}
				ad.Mix = mixA
				l.AttachLoRA(ad)
				if i%3 == 0 { // a second adapter, with 16-bit factors
					ad, err := nn.NewLoRA16(randT(0.15, 8, in), randT(0.15, out, 8), 0.25, dev)
					if err != nil {
						t.Fatal(err)
					}
					ad.Mix = mixB
					l.AttachLoRA(ad)
				}
			}
			x, ctx := randT(1, 2, C, 8, 8), randT(1, 2, S, ctxDim)
			if !tr.fusedOK(x, ctx) {
				t.Fatal("with live LoRAs: not on the fused path")
			}
			run := func(wa, wb float64) (fused, sep []float32) {
				mixA.W, mixB.W = wa, wb
				y, err := tr.forward(x, ctx)
				if err != nil {
					t.Fatal(err)
				}
				fused = restyleF32(t, y)
				t.Setenv("LIGHT_SD_UNFUSED", "1")
				t.Setenv("LIGHT_SD_ATTN", "gemm")
				if y, err = tr.forward(x, ctx); err != nil {
					t.Fatal(err)
				}
				sep = restyleF32(t, y)
				t.Setenv("LIGHT_SD_UNFUSED", "")
				t.Setenv("LIGHT_SD_ATTN", "")
				return fused, sep
			}
			pf, plain := run(0, 0)
			for _, w := range [][2]float64{{1, 0}, {0, 1}, {0.6, 0.4}, {0.3, -0.5}} {
				fused, sep := run(w[0], w[1])
				sdLoRAFusedCompare(t, "mix "+fmtW(w[:]), dt, fused, sep, pf, plain)
			}
		})
	}
}
