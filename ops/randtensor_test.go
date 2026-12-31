package ops_test

import (
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

func randTensor(t *testing.T, rng *rand.Rand, dims []int, scale float32, dev device.Device, dt dtype.DType) *tensor.Tensor {
	t.Helper()
	n := 1
	for _, d := range dims {
		n *= d
	}
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(rng.NormFloat64()) * scale
	}
	x, err := tensor.New(data, dims, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if dt != dtype.F32 {
		if x, err = ops.Cast(x, dt); err != nil {
			t.Fatal(err)
		}
	}
	if x, err = x.To(dev); err != nil {
		t.Fatal(err)
	}
	return x
}

func f32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	c, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c.DType() != dtype.F32 {
		if c, err = ops.Cast(c, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	return tensor.MustSlice[float32](c)
}

// skipIfNeedsAmpere skips t when err is the loader's refusal of an sm_80-only
// kernel (BF16 / F16 flash attention, NVFP4) on a CUDA GPU below compute
// capability 8.0 (Turing); any other error is left to the caller.
func skipIfNeedsAmpere(t *testing.T, dev device.Device, err error) {
	t.Helper()
	if err == nil || !device.IsCUDA(dev) {
		return
	}
	major, _, e := device.CUDAComputeCapability(dev.Ordinal())
	if e == nil && major < 8 && strings.Contains(err.Error(), "needs a GPU of compute capability 8.0") {
		t.Skip(err)
	}
}
