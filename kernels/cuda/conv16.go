//go:build !nocuda && cgo

package cuda

import (
	_ "embed"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
)

//go:embed ptx/conv16.ptx
var conv16PTX []byte

// Light's 16-bit convolutions (src/conv16.cu): BF16 / F16 implicit GEMM on
// tensor cores with the F32 kernels' fused epilogue, on compute capability
// 8.0 and newer (conv16Device). conv2d / conv3d in BF16 and F16 take them
// where they take the shape, 16 or more output channels, or 1 to 4 with an
// F32 output (conv_smallc*_o32; cuDNN elsewhere, and on Turing);
// conv2d_fused / conv3d_fused in BF16 and F16
// run only on them (ErrUnsupported otherwise: ops.Conv2dFused and
// ops.Conv3dFused then take the separate ops). Their output may be F32
// (ConvFusion.OutF32), the bias, slopes and residual F32 with it.
func init() {
	modules = append(modules, &lazyModule{name: "conv16", data: conv16PTX})
	for _, dt := range []dtype.DType{dtype.BF16, dtype.F16} {
		registry.Register(registry.Key{Op: "conv2d_fused", Dev: device.KindCUDA, DType: dt}, conv2dFused16Launcher)
		registry.Register(registry.Key{Op: "conv3d_fused", Dev: device.KindCUDA, DType: dt}, conv3dFused16Launcher)
	}
}

// conv2dFused16Launcher is ops.Conv2dFused in BF16 / F16 (Inputs x, w,
// bias, PReLU slopes, residual; Attrs as conv2dFusedF32Launcher's).
func conv2dFused16Launcher(ctx *registry.Context) error {
	if up, _ := ctx.Attrs["upsample"].(int); up > 1 {
		return registry.ErrUnsupported
	}
	if rp, _ := ctx.Attrs["reflect_pad"].(int); rp > 0 {
		return registry.ErrUnsupported
	}
	a, ok := conv2dLightArgs(ctx, ctx.Attrs["act"])
	if !ok {
		return registry.ErrUnsupported
	}
	a.bias, a.slope, a.res = ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4]
	return lightConv(a)
}

// conv3dFused16Launcher is ops.Conv3dFused in BF16 / F16 (Inputs x, w,
// bias, residual; Attrs as conv3dFusedF32Launcher's).
func conv3dFused16Launcher(ctx *registry.Context) error {
	a, ok := conv3dLightArgs(ctx)
	if !ok {
		return registry.ErrUnsupported
	}
	return lightConv(a)
}
