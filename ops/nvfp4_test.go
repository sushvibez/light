package ops_test

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// nvfp4Rand is a random NVFP4 stack (E, N, K) on the host: every code, scales
// from 2⁻⁸ to 8 (subnormal E4M3 included) and a row scale per matrix.
func nvfp4Rand(t *testing.T, rng *rand.Rand, E, N, K int) ops.NVFP4Weight {
	t.Helper()
	codes, scales, global := make([]byte, E*N*K/2), make([]byte, E*N*K/16), make([]float32, E*N)
	for i := range codes {
		codes[i] = byte(rng.Intn(256))
	}
	for i := range scales {
		for {
			b := byte(rng.Intn(0x60)) // E4M3 0 .. 2^4, below the NaN codes
			if b != 0 {
				scales[i] = b
				break
			}
		}
	}
	for e := range E {
		g := float32(math.Exp2(-float64(rng.Intn(6))-3) * (1 + rng.Float64()))
		for n := range N {
			global[e*N+n] = g
		}
	}
	var w ops.NVFP4Weight
	var err error
	if w.Codes, err = tensor.FromBytes(codes, dtype.U8, []int{E, N, K / 2}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	if w.Scales, err = tensor.FromBytes(scales, dtype.F8E4M3, []int{E, N, K / 16}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	if w.Global, err = tensor.New(global, []int{E, N}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	return w
}

// nvfp4Ref64 is the stack widened in F64, independently of DequantNVFP4.
func nvfp4Ref64(w ops.NVFP4Weight) []float64 {
	E, N, K := w.Dims()
	codes, scales, global := tensor.MustSlice[uint8](w.Codes), w.Scales.Storage().CPUBytes(), tensor.MustSlice[float32](w.Global)
	mag := []float64{0, 0.5, 1, 1.5, 2, 3, 4, 6}
	out := make([]float64, E*N*K)
	for r := range E * N {
		for k := range K {
			b := codes[r*K/2+k/2]
			c := b & 15
			if k%2 == 1 {
				c = b >> 4
			}
			v := mag[c&7]
			if c&8 != 0 {
				v = -v
			}
			out[r*K+k] = v * float64(dtype.Float8(scales[r*K/16+k/16]).ToF32()) * float64(global[r])
		}
	}
	return out
}

func nvfp4Devices(t *testing.T) []device.Device {
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	} else {
		t.Logf("no WebGPU: %v", err)
	}
	return devs
}

// DequantNVFP4 against the F64 decode, and E2M1's table.
func TestDequantNVFP4(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	w := nvfp4Rand(t, rng, 3, 5, 48)
	got := tensor.MustSlice[float32](nvMust(ops.DequantNVFP4(w)))
	for i, v := range nvfp4Ref64(w) {
		if float64(got[i]) != float64(float32(v)) {
			t.Fatalf("value %d: %g, want %g", i, got[i], v)
		}
	}
}

func nvMust(t *tensor.Tensor, err error) *tensor.Tensor {
	if err != nil {
		panic(err)
	}
	return t
}

// MoEGemmNVFP4 against x · dequant(W)ᵀ in F64 on every device: one input row
// per token and one per pair, with and without routing weights, F32 and BF16
// activations, few pairs (CUDA's decode kernel) and many (its tensor-core
// tiles, with N and K not multiples of the tiles).
func TestMoEGemmNVFP4(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	cases := []struct {
		name           string
		E, N, K, T, tk int
	}{
		{"decode", 6, 40, 96, 1, 4},
		{"verify", 5, 72, 48, 6, 2},
		{"prefill", 4, 70, 112, 61, 3},
		{"prefill-wide", 3, 130, 64, 50, 2},
	}
	for _, c := range cases {
		w := nvfp4Rand(t, rng, c.E, c.N, c.K)
		ref := nvfp4Ref64(w)
		M := c.T * c.tk
		ids, wts := make([]int64, M), make([]float32, M)
		for i := 0; i < c.T; i++ {
			perm := rng.Perm(c.E)
			for j := 0; j < c.tk; j++ {
				ids[i*c.tk+j], wts[i*c.tk+j] = int64(perm[j]), float32(rng.Float64())
			}
		}
		for _, perPair := range []bool{false, true} {
			rows := c.T
			if perPair {
				rows = M
			}
			x := make([]float32, rows*c.K)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
				xr := x
				if dt == dtype.BF16 {
					xr = make([]float32, len(x))
					for i, v := range x {
						xr[i] = dtype.BF16FromF32(v).ToF32()
					}
				}
				for _, weighted := range []bool{false, true} {
					want := make([]float64, M*c.N)
					var scale float64
					for p := range M {
						r := p / c.tk
						if perPair {
							r = p
						}
						e := int(ids[p])
						for n := range c.N {
							var acc float64
							for k := range c.K {
								acc += float64(xr[r*c.K+k]) * ref[(e*c.N+n)*c.K+k]
							}
							if weighted {
								acc *= float64(wts[p])
							}
							want[p*c.N+n] = acc
							scale = math.Max(scale, math.Abs(acc))
						}
					}
					for _, dev := range nvfp4Devices(t) {
						name := fmt.Sprintf("%s/perPair=%v/%v/weighted=%v/%v", c.name, perPair, dt, weighted, dev)
						t.Run(name, func(t *testing.T) {
							xt, err := tensor.New(x, []int{rows, c.K}, dev)
							if err != nil {
								t.Fatal(err)
							}
							if dt != dtype.F32 {
								if xt, err = ops.Cast(xt, dt); err != nil {
									t.Fatal(err)
								}
							}
							wd, err := w.To(dev)
							if err != nil {
								t.Fatal(err)
							}
							route, err := ops.MoERouteFromIDs(ids, wts, c.T, c.tk, dev)
							if err != nil {
								t.Fatal(err)
							}
							var tw *tensor.Tensor
							if weighted {
								tw = route.Weights
							}
							y, err := ops.MoEGemmNVFP4(xt, wd, route, tw, c.tk)
							skipIfNeedsAmpere(t, dev, err)
							if err != nil {
								t.Fatal(err)
							}
							if y.DType() != dt {
								t.Fatalf("output %v, want %v", y.DType(), dt)
							}
							got := nvHostF32(t, y)
							// BF16 outputs are rounded once; CUDA's tensor-core tiles
							// also round F32 activations to BF16.
							tol := 2e-5 * scale
							if dt == dtype.BF16 || device.IsCUDA(dev) && M > 64 {
								tol = 1.5e-2 * scale
							}
							var worst float64
							for i, v := range got {
								worst = math.Max(worst, math.Abs(float64(v)-want[i]))
							}
							t.Logf("largest difference %.3g of %.3g", worst, scale)
							if !(worst <= tol) {
								t.Errorf("largest difference %.3g, want <= %.3g", worst, tol)
							}
						})
					}
				}
			}
		}
	}
}

func nvHostF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	if x.DType() != dtype.F32 {
		var err error
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	h, err := x.To(device.CPU())
	if err == nil {
		h, err = h.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](h)
}

// MoENVFP4 (the routed block: gate-up, SiLU · up, down, routing weights, the
// sum over the slots) against MoEGemm's dense block on the widened weights.
func TestMoENVFP4MatchesDense(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	E, H, I, T, tk := 5, 32, 48, 7, 2
	gu, dn := nvfp4Rand(t, rng, E, 2*I, H), nvfp4Rand(t, rng, E, H, I)
	for _, dev := range nvfp4Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			x := make([]float32, T*H)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			xt, err := tensor.New(x, []int{T, H}, dev)
			if err != nil {
				t.Fatal(err)
			}
			ids, wts := make([]int64, T*tk), make([]float32, T*tk)
			for i := range T {
				perm := rng.Perm(E)
				for j := range tk {
					ids[i*tk+j], wts[i*tk+j] = int64(perm[j]), float32(rng.Float64())
				}
			}
			route, err := ops.MoERouteFromIDs(ids, wts, T, tk, dev)
			if err != nil {
				t.Fatal(err)
			}
			gud, err := gu.To(dev)
			if err != nil {
				t.Fatal(err)
			}
			dnd, err := dn.To(dev)
			if err != nil {
				t.Fatal(err)
			}
			got, err := ops.MoENVFP4(xt, gud, dnd, route, tk, ops.SiLU)
			if err != nil {
				t.Fatal(err)
			}
			wgu, err := nvMust(ops.DequantNVFP4(gu)).To(dev)
			if err != nil {
				t.Fatal(err)
			}
			wdn, err := nvMust(ops.DequantNVFP4(dn)).To(dev)
			if err != nil {
				t.Fatal(err)
			}
			h, err := ops.MoEGemm(xt, wgu, route, nil, tk)
			if err != nil {
				t.Fatal(err)
			}
			g, _ := h.Narrow(1, 0, I)
			g, _ = g.Contiguous()
			g, _ = ops.SiLU(g)
			u, _ := h.Narrow(1, I, I)
			a, err := ops.Mul(g, u)
			if err != nil {
				t.Fatal(err)
			}
			y, err := ops.MoEGemm(a, wdn, route, route.Weights, tk)
			if err != nil {
				t.Fatal(err)
			}
			want, err := ops.MoECombine(y, tk)
			if err != nil {
				t.Fatal(err)
			}
			gv, wv := nvHostF32(t, got), nvHostF32(t, want)
			var worst, scale float64
			for i := range gv {
				worst = math.Max(worst, math.Abs(float64(gv[i]-wv[i])))
				scale = math.Max(scale, math.Abs(float64(wv[i])))
			}
			t.Logf("largest difference %.3g of %.3g", worst, scale)
			if worst > 1e-4*scale {
				t.Errorf("largest difference %.3g of %.3g", worst, scale)
			}
		})
	}
}
