package ops_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// nfTensor is (m, k) random values of very different sizes by row and block
// (zeros, outliers and tiny blocks among them), at dt, starting off elements
// (whole rows) into its storage.
func nfTensor(t *testing.T, seed uint64, dt dtype.DType, m, k, off int) *tensor.Tensor {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 11))
	v := make([]float32, off+m*k)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
		switch b := (i - off) / 16; {
		case b%7 == 3:
			v[i] *= 1e-4
		case b%11 == 5:
			v[i] = 0
		case b%13 == 6:
			v[i] *= 40
		}
	}
	x, err := tensor.New(v, []int{off/k + m, k}, device.CPU())
	if err == nil && dt != dtype.F32 {
		x, err = ops.Cast(x, dt)
	}
	if err == nil {
		x, err = x.Narrow(0, off/k, m)
	}
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func nfF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	x, err := x.To(device.CPU())
	if err == nil && x.DType() != dtype.F32 {
		x, err = ops.Cast(x, dtype.F32)
	}
	if err == nil {
		x, err = x.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](x)[x.Offset() : x.Offset()+x.NumElements()]
}

// nfEye is the identity as a weight in either format: times it, rounded
// activations come back as values.
func nfEyeFP4(t *testing.T, k int, dev device.Device) *ops.NVFP4Matrix {
	t.Helper()
	codes, scales := make([]byte, k*k/2), make([]byte, k*k/16)
	for i := range k {
		codes[i*k/2+i/2] = 2 << (4 * (i & 1)) // 1.0
		scales[i*k/16+i/16] = byte(dtype.F8FromF32(1))
	}
	c, err := tensor.FromBytes(codes, dtype.U8, []int{k, k / 2}, dev)
	if err != nil {
		t.Fatal(err)
	}
	s, err := tensor.FromBytes(scales, dtype.F8E4M3, []int{k, k / 16}, dev)
	if err != nil {
		t.Fatal(err)
	}
	return &ops.NVFP4Matrix{Codes: c, Scales: s, Global: 1}
}

func nfEyeF8(t *testing.T, k int, dev device.Device) *tensor.Tensor {
	t.Helper()
	b := make([]byte, k*k)
	for i := range k {
		b[i*k+i] = byte(dtype.F8FromF32(1))
	}
	w, err := tensor.FromBytes(b, dtype.F8E4M3, []int{k, k}, dev)
	if err != nil {
		t.Fatal(err)
	}
	return w
}

// nfRounded is x rounded to the format and widened again.
func nfRounded(t *testing.T, x *tensor.Tensor, nvfp4 bool) []float32 {
	t.Helper()
	dev := x.Device()
	a, err := ops.NewQuantAct(nvfp4, 8, dev) // grows
	if err == nil {
		err = a.Set(x)
	}
	if err != nil {
		t.Fatal(err)
	}
	out, err := tensor.Zeros(dtype.F32, x.Shape().Dims(), dev)
	if err != nil {
		t.Fatal(err)
	}
	if nvfp4 {
		err = a.MatMulNVFP4Into(out, nfEyeFP4(t, x.Dim(1), dev))
	} else {
		err = a.MatMulF8Into(out, nfEyeF8(t, x.Dim(1), dev), 1)
	}
	if err != nil {
		t.Fatal(err)
	}
	return nfF32(t, out)
}

// Every rounded activation is the nearest representable value: FP8 against
// dtype.F8FromF32 (PyTorch's rounding), NVFP4 against all 16 codes.
func TestQuantActRoundsToNearest(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		for _, off := range []int{0, 64} {
			x := nfTensor(t, 3, dt, 70, 64, off)
			v := nfF32(t, x)
			amax := float32(0)
			for _, a := range v {
				amax = max(amax, float32(math.Abs(float64(a))))
			}
			got := nfRounded(t, x, false)
			s := amax * float32(1.0/448)
			for i, a := range v {
				if want := dtype.F8FromF32(a*(1/s)).ToF32() * s; math.Abs(float64(got[i]-want)) > 1e-6*math.Abs(float64(want)) {
					t.Fatalf("fp8 %v [%d]: %g -> %g, want %g", dt, i, a, got[i], want)
				}
			}
			got = nfRounded(t, x, true)
			g := amax * float32(1.0/(6*448))
			var ee, vv float64
			for b := 0; b < len(v); b += 16 {
				m := float32(0)
				for _, a := range v[b : b+16] {
					m = max(m, float32(math.Abs(float64(a))))
				}
				s := dtype.F8FromF32(m/6/g).ToF32() * g
				for i := b; i < b+16; i++ {
					best := float32(math.Inf(1))
					for _, c := range ops.E2M1 {
						best = min(best, float32(math.Abs(float64(c*s-v[i]))))
					}
					if d := float32(math.Abs(float64(got[i] - v[i]))); d > best+2e-6*amax {
						t.Fatalf("nvfp4 %v [%d]: %g -> %g, %g off; %g is possible", dt, i, v[i], got[i], d, best)
					}
					ee += float64(got[i]-v[i]) * float64(got[i]-v[i])
					vv += float64(v[i]) * float64(v[i])
				}
			}
			if r := math.Sqrt(ee / vv); r > 0.15 {
				t.Errorf("nvfp4 %v: relative error %.3g", dt, r)
			}
		}
	}
}

// nfWeights are a random FP8 and NVFP4 weight (n, k) with their values.
func nfWeights(t *testing.T, seed uint64, n, k int) (f8 *tensor.Tensor, f8v []float32, f4 *ops.NVFP4Matrix, f4v []float32) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 12))
	b8, c4, s4 := make([]byte, n*k), make([]byte, n*k/2), make([]byte, n*k/16)
	for i := range b8 {
		b8[i] = byte(dtype.F8FromF32(float32(rng.NormFloat64() * 100)))
		f8v = append(f8v, dtype.Float8(b8[i]).ToF32()*0.01)
	}
	for i := range c4 {
		c4[i] = byte(rng.Uint32())
	}
	for i := range s4 {
		s4[i] = byte(rng.IntN(127))
	}
	f4v = make([]float32, n*k)
	for i := range f4v {
		f4v[i] = ops.E2M1[c4[i/2]>>(4*(i&1))&15] * dtype.Float8(s4[i/16]).ToF32() * 0.003
	}
	f8, err := tensor.FromBytes(b8, dtype.F8E4M3, []int{n, k}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	c, err := tensor.FromBytes(c4, dtype.U8, []int{n, k / 2}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	s, err := tensor.FromBytes(s4, dtype.F8E4M3, []int{n, k / 16}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return f8, f8v, &ops.NVFP4Matrix{Codes: c, Scales: s, Global: 0.003}, f4v
}

// The GEMMs of the codes against the product of the rounded values in F64,
// into a row slice of a larger output; and the widened NVFP4 weight's.
func TestNativeFPGEMM(t *testing.T) {
	const M, N, K = 70, 36, 96
	x := nfTensor(t, 5, dtype.BF16, M, K, 0)
	w8, v8, w4, v4 := nfWeights(t, 6, N, K)
	check := func(name string, got, xv, wv []float32) {
		t.Helper()
		for i := range M * N {
			var want, size float64
			for k := range K {
				p := float64(xv[i/N*K+k]) * float64(wv[i%N*K+k])
				want += p
				size += math.Abs(p)
			}
			if d := math.Abs(float64(got[i]) - want); d > 2e-5*size+1e-12 {
				t.Fatalf("%s [%d]: %g, want %g", name, i, got[i], want)
			}
		}
	}
	for _, nvfp4 := range []bool{false, true} {
		buf, err := tensor.Zeros(dtype.F32, []int{M + 3, N}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		out, err := buf.Narrow(0, 3, M)
		if err != nil {
			t.Fatal(err)
		}
		wv := v8
		if err := ops.WithSharedAct(nvfp4, x, func(a *ops.QuantAct) error {
			if nvfp4 {
				wv = v4
				return a.MatMulNVFP4Into(out, w4)
			}
			return a.MatMulF8Into(out, w8, 0.01)
		}); err != nil {
			t.Fatal(err)
		}
		check(fmt.Sprintf("nvfp4 %v", nvfp4), nfF32(t, out), nfRounded(t, x, nvfp4), wv)
		for i, v := range nfF32(t, buf)[:3*N] {
			if v != 0 {
				t.Fatalf("nvfp4 %v: wrote outside its slice at %d", nvfp4, i)
			}
		}
	}
	xf, err := ops.Cast(x, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	out, err := tensor.Zeros(dtype.F32, []int{M, N}, device.CPU())
	if err == nil {
		err = ops.MatMulNVFP4WInto(out, xf, w4)
	}
	if err != nil {
		t.Fatal(err)
	}
	check("nvfp4 weight widened", nfF32(t, out), nfF32(t, xf), v4)
}

func TestNativeFPOKRules(t *testing.T) {
	for _, c := range []struct {
		nvfp4   bool
		m, n, k int
		want    bool
	}{{false, 64, 4, 16, true}, {false, 63, 4, 16, false}, {false, 64, 6, 16, false}, {false, 64, 4, 24, false},
		{true, 64, 4, 32, true}, {true, 64, 4, 48, false}} {
		if got := ops.NativeFPOK(device.CPU(), c.nvfp4, c.m, c.n, c.k); got != c.want {
			t.Errorf("%+v: %v", c, got)
		}
	}
}

// CUDA against the CPU: the same codes, so the same rounded values bit for
// bit, the widened weight bit for bit, and GEMMs within the GPU's
// accumulation.
func TestNativeFPCUDAParity(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA")
	}
	// Ada's FP8 tensor cores keep their sums at about 2e-4 relative error
	// (an RTX 4090: 1.6e-4 to 2.5e-4 for K from 64 to 8192, with every
	// cuBLASLt algorithm and the fast-accumulation flag off; 7e-4 with it on);
	// Hopper's are reported to do the same. Blackwell's (an RTX 5060 Ti) and
	// the CPU's are within 3e-7 of the exact sum.
	gemmTol := map[bool]float64{false: 1e-4, true: 1e-4}
	if major, minor, err := device.CUDAComputeCapability(dev.Ordinal()); err == nil && (major == 8 && minor == 9 || major == 9) {
		gemmTol[false] = 1e-3
	}
	for _, nvfp4 := range []bool{false, true} {
		if !ops.NativeFPOK(dev, nvfp4, 64, 64, 64) {
			t.Logf("nvfp4 %v: not on this GPU", nvfp4)
			continue
		}
		for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
			for _, d := range [][3]int{{70, 36, 96}, {64, 64, 64}, {1031, 512, 640}} {
				M, N, K := d[0], d[1], d[2]
				t.Run(fmt.Sprintf("nvfp4=%v %v %dx%dx%d", nvfp4, dt, M, N, K), func(t *testing.T) {
					x := nfTensor(t, 7, dt, M, K, 0)
					w8, _, w4, _ := nfWeights(t, 8, N, K)
					xg, err := x.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					g8, err := w8.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					g4, err := w4.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					want, got := nfRounded(t, x, nvfp4), nfRounded(t, xg, nvfp4)
					amax := 0.0
					for i := range want {
						amax = max(amax, math.Abs(float64(want[i])))
					}
					for i := range want {
						if math.Abs(float64(got[i]-want[i])) > 1e-6*math.Abs(float64(want[i])) {
							t.Fatalf("rounded [%d]: CUDA %g, CPU %g (max %g)", i, got[i], want[i], amax)
						}
					}
					run := func(x, f8 *tensor.Tensor, f4 *ops.NVFP4Matrix) []float32 {
						out, err := tensor.Zeros(dtype.F32, []int{M, N}, x.Device())
						if err == nil {
							err = ops.WithSharedAct(nvfp4, x, func(a *ops.QuantAct) error {
								if nvfp4 {
									return a.MatMulNVFP4Into(out, f4)
								}
								return a.MatMulF8Into(out, f8, 0.01)
							})
						}
						if err != nil {
							t.Fatal(err)
						}
						return nfF32(t, out)
					}
					a, b := run(xg, g8, g4), run(x, w8, w4)
					var ee, vv float64
					for i := range b {
						ee += math.Pow(float64(a[i]-b[i]), 2)
						vv += math.Pow(float64(b[i]), 2)
					}
					if r := math.Sqrt(ee / vv); r > gemmTol[nvfp4] {
						t.Errorf("GEMM: relative L2 %.3g from the CPU's (at most %.3g)", r, gemmTol[nvfp4])
					}
				})
			}
		}
	}
	_, _, w4, _ := nfWeights(t, 9, 64, 96)
	g4, err := w4.To(dev)
	if err != nil {
		t.Fatal(err)
	}
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		var v [2][]float32
		for i, w := range []*ops.NVFP4Matrix{w4, g4} {
			out, err := tensor.Zeros(dt, []int{64, 96}, w.Codes.Device())
			if err == nil {
				err = ops.DequantizeNVFP4Into(out, w)
			}
			if err != nil {
				t.Fatal(err)
			}
			v[i] = nfF32(t, out)
		}
		for i := range v[0] {
			if v[0][i] != v[1][i] {
				t.Fatalf("widened %v [%d]: CPU %g, CUDA %g", dt, i, v[0][i], v[1][i])
			}
		}
	}
}
