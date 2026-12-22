//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
)

//go:embed ptx/qwen4_hc.ptx
var qwen4HCPTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "qwen4_hc", data: qwen4HCPTX})
	for dt, s := range map[dtype.DType]string{dtype.F32: "f32", dtype.BF16: "bf16"} {
		registry.Register(registry.Key{Op: "hc_norm", Dev: device.KindCUDA, DType: dt}, hcNormLauncher(s))
		registry.Register(registry.Key{Op: "hc_gate", Dev: device.KindCUDA, DType: dt}, hcGateLauncher(s))
		registry.Register(registry.Key{Op: "hc_mix", Dev: device.KindCUDA, DType: dt}, hcMixLauncher(s))
		registry.Register(registry.Key{Op: "hc_inject", Dev: device.KindCUDA, DType: dt}, hcInjectLauncher(s))
	}
}

// hcNormLauncher runs ops.HCNorm: Inputs x, w, n; Output flat; Attrs S, D,
// eps. One block of 256 threads per row and stream.
func hcNormLauncher(sfx string) registry.Kernel {
	return func(ctx *registry.Context) error {
		x, w, n, flat := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
		if err := cudart.SetDevice(flat.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel("hc_norm_" + sfx)
		if err != nil {
			return err
		}
		S, D, eps := int32(ctx.Attrs["S"].(int)), int32(ctx.Attrs["D"].(int)), float32(ctx.Attrs["eps"].(float64))
		xP, wP, nP, fP := devPtr(x), devPtr(w), devPtr(n), devPtr(flat)
		blocks := uint32(flat.NumElements() / int(D))
		return cudart.LaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, 0, []unsafe.Pointer{unsafe.Pointer(&xP), unsafe.Pointer(&wP),
			unsafe.Pointer(&nP), unsafe.Pointer(&fP), unsafe.Pointer(&S), unsafe.Pointer(&D), unsafe.Pointer(&eps)})
	}
}

// hcGateLauncher runs ops.HCGate: Inputs x; Output y; Attrs scale.
func hcGateLauncher(sfx string) registry.Kernel {
	return func(ctx *registry.Context) error {
		x, y := ctx.Inputs[0], ctx.Output
		if err := cudart.SetDevice(y.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel("hc_gate_" + sfx)
		if err != nil {
			return err
		}
		count, scale := int64(y.NumElements()), float32(ctx.Attrs["scale"].(float64))
		xP, yP := devPtr(x), devPtr(y)
		return Launch1D(fn, uint64(count), []unsafe.Pointer{unsafe.Pointer(&xP), unsafe.Pointer(&yP), unsafe.Pointer(&count), unsafe.Pointer(&scale)})
	}
}

// hcMixLauncher runs ops.HCMix: Inputs up, n, and inj and w or neither;
// Output out; Attrs S, D, scale. ceil(D / 256) blocks a row.
func hcMixLauncher(sfx string) registry.Kernel {
	return func(ctx *registry.Context) error {
		up, n, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel("hc_mix_" + sfx)
		if err != nil {
			return err
		}
		S, D, scale := int32(ctx.Attrs["S"].(int)), int32(ctx.Attrs["D"].(int)), float32(ctx.Attrs["scale"].(float64))
		uP, nP, oP, iP, wP := devPtr(up), devPtr(n), devPtr(out), uintptr(0), uintptr(0)
		if len(ctx.Inputs) == 4 {
			iP, wP = devPtr(ctx.Inputs[2]), devPtr(ctx.Inputs[3])
		}
		blocks := uint32(out.NumElements() / int(D) * int((D+255)/256))
		return cudart.LaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, 0, []unsafe.Pointer{unsafe.Pointer(&uP),
			unsafe.Pointer(&nP), unsafe.Pointer(&iP), unsafe.Pointer(&oP), unsafe.Pointer(&wP), unsafe.Pointer(&S), unsafe.Pointer(&D),
			unsafe.Pointer(&scale)})
	}
}

// hcInjectLauncher runs ops.HCInject: Inputs h, x, w; Output out; Attrs S, D.
func hcInjectLauncher(sfx string) registry.Kernel {
	return func(ctx *registry.Context) error {
		h, x, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel("hc_inject_" + sfx)
		if err != nil {
			return err
		}
		S, D, count := int32(ctx.Attrs["S"].(int)), int32(ctx.Attrs["D"].(int)), int64(out.NumElements())
		hP, xP, wP, oP := devPtr(h), devPtr(x), devPtr(w), devPtr(out)
		return Launch1D(fn, uint64(count), []unsafe.Pointer{unsafe.Pointer(&hP), unsafe.Pointer(&xP), unsafe.Pointer(&wP),
			unsafe.Pointer(&oP), unsafe.Pointer(&S), unsafe.Pointer(&D), unsafe.Pointer(&count)})
	}
}
