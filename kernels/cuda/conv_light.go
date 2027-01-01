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

// ConvImpl picks the conv2d / conv3d path (LIGHT_CONV_IMPL): "" for
// Light's own kernels where they take the shape (F32: conv_igemm_f32_*,
// conv_smallc_f32 in src/conv3d.cu; BF16 / F16 on compute capability 8.0
// and newer: the tensor-core conv_igemm_{bf16,f16}_* in src/conv16.cu,
// 16 or more output channels) and cuDNN elsewhere, "cudnn" for cuDNN always (the
// results differ from Light's in the last bits, as the sums run in another
// order). LIGHT_CONV_TF32=1 (cuDNN with TF32 tensor cores, approximate)
// keeps the F32 convolutions on cuDNN.
var ConvImpl = os.Getenv("LIGHT_CONV_IMPL")

// ConvTile forces the GEMM tile (LIGHT_CONV_TILE=128 or 64), for measurement.
var ConvTile = os.Getenv("LIGHT_CONV_TILE")

var convTF32Env = os.Getenv("LIGHT_CONV_TF32") == "1"

// lightConvArgs is one convolution with its epilogue: 2-D ones have
// D = Do = kD = 1. bias, slope and res may be nil; r is the pixel shuffle
// (2-D only), act conv_epilogue_f32's activation code.
type lightConvArgs struct {
	x, w, bias, slope, res, out *tensor.Tensor
	dt                          dtype.DType // x's and w's: F32, BF16 or F16 (out, bias, slope, res: out's)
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
	if ConvImpl == "cudnn" || convTF32Env && a.dt == dtype.F32 {
		return false
	}
	if a.N > 65535 || a.Cin == 0 || a.N*a.Do*a.Ho*a.Wo == 0 {
		return false
	}
	if a.dt != dtype.F32 && !conv16Device(a.out) {
		return false
	}
	// 1 to 4 output channels: the small-Cout kernel in F32, and for a
	// 16-bit input with an F32 output (as fast as cuDNN's 16-bit conv plus
	// the cast and epilogue passes on TecoGAN's 1080p head, 4.3 ms, and
	// the output not rounded to 16 bits); 16-bit out on cuDNN, faster there
	// (its 16-bit RGB heads ran 1.2 to 1.6x the F32 kernel's speed on the
	// VAE / upscaler shapes).
	if smallcTakes(a) && (a.dt == dtype.F32 || a.out.DType() == dtype.F32) {
		return a.N*a.Do <= 65535
	}
	// The GEMM tile wants enough output channels to fill a fair part of
	// its 64 or 128 rows; with fewer, cuDNN.
	return a.Cout >= 16
}

// conv16Device reports whether out's GPU runs Light's 16-bit convolutions
// (src/conv16.cu): compute capability 8.0 or newer (the m16n8k16 mma).
func conv16Device(out *tensor.Tensor) bool {
	if cudart.SetDevice(out.Device().Ordinal()) != nil {
		return false
	}
	cc, err := currentCC()
	return err == nil && cc >= 80
}

// convSuffix names a's kernel variant: f32, bf16 or f16, and _o32 for a
// 16-bit convolution with an F32 output.
func convSuffix(a *lightConvArgs) string {
	s := map[dtype.DType]string{dtype.F32: "f32", dtype.BF16: "bf16", dtype.F16: "f16"}[a.dt]
	if a.dt != dtype.F32 && a.out.DType() == dtype.F32 {
		s += "_o32"
	}
	return s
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

	if smallcTakes(a) && (a.dt == dtype.F32 || a.out.DType() == dtype.F32) {
		name := "conv_smallc_" + convSuffix(a)
		if a.kH == 3 && a.kW == 3 {
			name = "conv_smallc3_" + convSuffix(a)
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

	// The weight as (taps, Cin, Cout) for F32, the GEMM tile's rows (output
	// channels) read contiguously; as (taps, Cout, CinP) for 16-bit, the
	// tensor-core A tile's K (input channels, padded to the K step of 32
	// with zeros) read 16 bytes at a time.
	taps := a.kD * a.kH * a.kW
	cinP := a.Cin
	trName := "conv_wt_transpose_f32"
	if a.dt != dtype.F32 {
		cinP = (a.Cin + 31) / 32 * 32
		trName = "conv_wt16_transpose"
	}
	wt, err := tensor.Empty(a.dt, []int{taps * cinP * a.Cout}, a.out.Device())
	if err != nil {
		return err
	}
	tr, err := GetKernel(trName)
	if err != nil {
		return err
	}
	wP, wtP := ptr(a.w), ptr(wt)
	co64, ci64, taps64, cinP64 := int64(a.Cout), int64(a.Cin), int64(taps), int64(cinP)
	trArgs := []unsafe.Pointer{
		unsafe.Pointer(&wP), unsafe.Pointer(&wtP), unsafe.Pointer(&co64), unsafe.Pointer(&ci64), unsafe.Pointer(&taps64),
	}
	if a.dt != dtype.F32 {
		trArgs = append(trArgs, unsafe.Pointer(&cinP64))
	}
	if err := Launch1D(tr, uint64(taps*cinP*a.Cout), trArgs); err != nil {
		return err
	}

	// The tile with the fewest padded rows: 64 x 256 (16-bit: 64 x 128)
	// up to 64 channels, 96 x 128 or 128 x 128; ties to the taller tile.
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
	if a.dt != dtype.F32 {
		bn = 128
	}
	name := fmt.Sprintf("conv_igemm_%s_%dx%d", convSuffix(a), bm, bn)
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
	cinP32 := int32(cinP)
	if a.dt != dtype.F32 {
		args = append(args, unsafe.Pointer(&cinP32))
	}
	P := a.Do * a.Ho * a.Wo
	gx, gy, gz := uint32((P+bn-1)/bn), uint32((a.Cout+bm-1)/bm), uint32(a.N)
	err = cudart.LaunchKernel(fn, gx, gy, gz, 256, 1, 1, 0, 0, args)
	runtime.KeepAlive(wt) // queued work keeps it; the pool reuses it in stream order
	return err
}
