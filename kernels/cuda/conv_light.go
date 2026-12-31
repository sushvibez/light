//go:build !nocuda && cgo

package cuda

import (
	"fmt"
	"os"
	"runtime"
	"unsafe"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/tensor"
)

// ConvImpl picks the F32 conv2d / conv3d path (LIGHT_CONV_IMPL): "" for
// Light's own kernels where they take the shape (conv_igemm_f32_*,
// conv_smallc_f32 in src/conv3d.cu) and cuDNN elsewhere, "cudnn" for
// cuDNN always (its F32 kernels; the results differ from Light's in the
// last bits, as the sums run in another order). LIGHT_CONV_TF32=1 (cuDNN
// with TF32 tensor cores, approximate) also keeps cuDNN.
var ConvImpl = os.Getenv("LIGHT_CONV_IMPL")

// ConvTile forces the GEMM tile (LIGHT_CONV_TILE=128 or 64), for measurement.
var ConvTile = os.Getenv("LIGHT_CONV_TILE")

var convTF32Env = os.Getenv("LIGHT_CONV_TF32") == "1"

// lightConvArgs is one F32 convolution with its epilogue: 2-D ones have
// D = Do = kD = 1. bias, slope and res may be nil; r is the pixel shuffle
// (2-D only), act conv_epilogue_f32's activation code.
type lightConvArgs struct {
	x, w, bias, slope, res, out *tensor.Tensor
	N, Cin, D, H, W             int
	Cout, kD, kH, kW            int
	Do, Ho, Wo                  int
	s, p, d                     [3]int // stride, padding, dilation (D, H, W)
	r                           int
	act                         int32
	alpha                       float64
}

// lightConvTakes reports whether Light's kernels run this convolution.
func lightConvTakes(a *lightConvArgs) bool {
	if ConvImpl == "cudnn" || convTF32Env {
		return false
	}
	if a.N > 65535 || a.Cin == 0 || a.N*a.Do*a.Ho*a.Wo == 0 {
		return false
	}
	if smallcTakes(a) {
		return a.N*a.Do <= 65535
	}
	// The GEMM tile wants enough output channels to fill a fair part of
	// its 64 or 128 rows; with fewer, cuDNN.
	return a.Cout >= 16
}

func smallcTakes(a *lightConvArgs) bool {
	return a.Cout <= 4 && a.r == 1 && a.s == [3]int{1, 1, 1} && a.d == [3]int{1, 1, 1} && a.kH <= 7 && a.kW <= 7
}

// lightConv runs a on Light's kernels (lightConvTakes must hold).
func lightConv(a *lightConvArgs) error {
	if err := cudart.SetDevice(a.out.Device().Ordinal()); err != nil {
		return err
	}
	ptr := func(t *tensor.Tensor) uintptr {
		if t == nil {
			return 0
		}
		return t.Storage().CUDAPtr()
	}
	i32 := func(v int) int32 { return int32(v) }
	xP, bP, sP, rP, oP := ptr(a.x), ptr(a.bias), ptr(a.slope), ptr(a.res), ptr(a.out)
	alpha := float32(a.alpha)
	shared := int32(0)
	if a.slope != nil && a.slope.NumElements() == 1 {
		shared = 1
	}
	Cin, D, H, W := i32(a.Cin), i32(a.D), i32(a.H), i32(a.W)
	Cout, kD, kH, kW := i32(a.Cout), i32(a.kD), i32(a.kH), i32(a.kW)
	Do, Ho, Wo := i32(a.Do), i32(a.Ho), i32(a.Wo)
	pD, pH, pW := i32(a.p[0]), i32(a.p[1]), i32(a.p[2])
	act := a.act

	if smallcTakes(a) {
		name := "conv_smallc_f32"
		if a.kH == 3 && a.kW == 3 {
			name = "conv_smallc3_f32"
		}
		fn, err := GetKernel(name)
		if err != nil {
			return err
		}
		wP := ptr(a.w)
		args := []unsafe.Pointer{
			unsafe.Pointer(&xP), unsafe.Pointer(&wP), unsafe.Pointer(&bP), unsafe.Pointer(&sP), unsafe.Pointer(&rP), unsafe.Pointer(&oP),
			unsafe.Pointer(&Cin), unsafe.Pointer(&D), unsafe.Pointer(&H), unsafe.Pointer(&W),
			unsafe.Pointer(&Cout), unsafe.Pointer(&kD), unsafe.Pointer(&kH), unsafe.Pointer(&kW),
			unsafe.Pointer(&Do), unsafe.Pointer(&Ho), unsafe.Pointer(&Wo),
			unsafe.Pointer(&pD), unsafe.Pointer(&pH), unsafe.Pointer(&pW),
			unsafe.Pointer(&act), unsafe.Pointer(&alpha), unsafe.Pointer(&shared),
		}
		gx, gy, gz := uint32((a.Wo+31)/32), uint32((a.Ho+31)/32), uint32(a.N*a.Do)
		return cudart.LaunchKernel(fn, gx, gy, gz, 256, 1, 1, 0, 0, args)
	}

	// The weight as (taps, Cin, Cout): the GEMM tile's rows are output
	// channels, read contiguously.
	taps := a.kD * a.kH * a.kW
	wt, err := tensor.Empty(dtype.F32, []int{taps * a.Cin * a.Cout}, a.out.Device())
	if err != nil {
		return err
	}
	tr, err := GetKernel("conv_wt_transpose_f32")
	if err != nil {
		return err
	}
	wP, wtP := ptr(a.w), ptr(wt)
	co64, ci64, taps64 := int64(a.Cout), int64(a.Cin), int64(taps)
	if err := Launch1D(tr, uint64(taps*a.Cin*a.Cout), []unsafe.Pointer{
		unsafe.Pointer(&wP), unsafe.Pointer(&wtP), unsafe.Pointer(&co64), unsafe.Pointer(&ci64), unsafe.Pointer(&taps64),
	}); err != nil {
		return err
	}

	// The tile with the fewest padded rows: 64 x 256 (up to 64 channels),
	// 96 x 128 or 128 x 128; ties to the taller tile.
	bm := 128
	for _, t := range []int{96, 64} {
		if (a.Cout+t-1)/t*t < (a.Cout+bm-1)/bm*bm {
			bm = t
		}
	}
	switch ConvTile {
	case "64", "96", "128":
		bm = map[string]int{"64": 64, "96": 96, "128": 128}[ConvTile]
	}
	bn := map[int]int{64: 256, 96: 128, 128: 128}[bm]
	name := fmt.Sprintf("conv_igemm_f32_%dx%d", bm, bn)
	fn, err := GetKernel(name)
	if err != nil {
		return err
	}
	sD, sH, sW := i32(a.s[0]), i32(a.s[1]), i32(a.s[2])
	dD, dH, dW := i32(a.d[0]), i32(a.d[1]), i32(a.d[2])
	r := i32(max(a.r, 1))
	args := []unsafe.Pointer{
		unsafe.Pointer(&xP), unsafe.Pointer(&wtP), unsafe.Pointer(&bP), unsafe.Pointer(&sP), unsafe.Pointer(&rP), unsafe.Pointer(&oP),
		unsafe.Pointer(&Cin), unsafe.Pointer(&D), unsafe.Pointer(&H), unsafe.Pointer(&W),
		unsafe.Pointer(&Cout), unsafe.Pointer(&kD), unsafe.Pointer(&kH), unsafe.Pointer(&kW),
		unsafe.Pointer(&Do), unsafe.Pointer(&Ho), unsafe.Pointer(&Wo),
		unsafe.Pointer(&sD), unsafe.Pointer(&sH), unsafe.Pointer(&sW),
		unsafe.Pointer(&pD), unsafe.Pointer(&pH), unsafe.Pointer(&pW),
		unsafe.Pointer(&dD), unsafe.Pointer(&dH), unsafe.Pointer(&dW),
		unsafe.Pointer(&r), unsafe.Pointer(&act), unsafe.Pointer(&alpha), unsafe.Pointer(&shared),
	}
	P := a.Do * a.Ho * a.Wo
	gx, gy, gz := uint32((P+bn-1)/bn), uint32((a.Cout+bm-1)/bm), uint32(a.N)
	err = cudart.LaunchKernel(fn, gx, gy, gz, 256, 1, 1, 0, 0, args)
	runtime.KeepAlive(wt) // queued work keeps it; the pool reuses it in stream order
	return err
}
