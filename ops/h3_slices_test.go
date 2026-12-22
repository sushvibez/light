package ops_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The "Into" ops MiniMax-H3's feed-forward runs on row slices, reading and
// writing in the middle of larger tensors, against the whole-tensor ops:
// the BF16 GEMM, the FP8 one and (CUDA) the SwiGLU product. The rows around
// a slice keep their values. The CPU has all but the product's kernel.
func TestH3SlicedInto(t *testing.T) {
	devs := []device.Device{device.CPU()}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	const S, K, N, r0, n = 40, 64, 96, 12, 16
	must := func(x *tensor.Tensor, err error) *tensor.Tensor {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	host := func(x *tensor.Tensor) []float32 {
		x = must(must(x.Contiguous()).To(device.CPU()))
		return tensor.MustSlice[float32](must(ops.Cast(x, dtype.F32)))
	}
	for _, dev := range devs {
		rng := rand.New(rand.NewPCG(3, 4))
		mk := func(dt dtype.DType, scale float64, shape ...int) *tensor.Tensor {
			v := make([]float32, shape[0]*shape[1])
			for i := range v {
				v[i] = float32(scale * rng.NormFloat64())
			}
			return must(must(ops.Cast(must(tensor.New(v, shape, device.CPU())), dt)).To(dev))
		}
		x, w, w8 := mk(dtype.BF16, 1, S, K), mk(dtype.BF16, 1, N, K), mk(dtype.F8E4M3, 1, N, K)
		check := func(name string, whole, got *tensor.Tensor, r0, n, N int, tol float64) {
			t.Helper()
			a, b, md := host(whole), host(got), 0.0
			for i := range b {
				want := float32(7) // untouched
				if i >= r0*N && i < (r0+n)*N {
					want = a[i]
				}
				md = math.Max(md, math.Abs(float64(b[i]-want)))
			}
			if md > tol {
				t.Errorf("%v %s: slice differs from the whole by %.3g", dev, name, md)
			}
		}
		filled := func(dt dtype.DType, cols int) *tensor.Tensor {
			return must(ops.Cast(must(ops.Affine(must(tensor.Zeros(dtype.F32, []int{S, cols}, dev)), 1, 7)), dt))
		}
		xs, wT := must(x.Narrow(0, r0, n)), must(w.Transpose(0, 1))
		out := filled(dtype.F32, N)
		if err := ops.MatMulMixedF32OutInto(must(out.Narrow(0, r0, n)), xs, wT); err != nil {
			t.Fatal(err)
		}
		check("BF16 GEMM", must(ops.MatMulMixedF32Out(x, wT)), out, r0, n, N, 1e-5)
		out = filled(dtype.F32, N)
		if err := ops.MatMulF8PerTensorMixedF32OutInto(must(out.Narrow(0, r0, n)), xs, w8, 0.5); err != nil {
			t.Fatal(err)
		}
		check("FP8 GEMM", must(ops.MatMulF8PerTensorMixedF32Out(x, w8, 0.5)), out, r0, n, N, 1e-5)
		if !device.IsCUDA(dev) {
			continue
		}
		g, u := mk(dtype.F32, 1, S, N), mk(dtype.F32, 1, S, N)
		out = filled(dtype.BF16, N)
		if err := ops.SiLUMulBF16Into(must(out.Narrow(0, r0, n)), must(g.Narrow(0, r0, n)), must(u.Narrow(0, r0, n))); err != nil {
			t.Fatal(err)
		}
		check("SwiGLU product", must(ops.SiLUMulBF16(g, u)), out, r0, n, N, 0)
	}
}
