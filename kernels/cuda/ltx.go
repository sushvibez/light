//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

//go:embed ptx/ltx.ptx
var ltxPTX []byte

// LTX-2's fused block kernels (src/ltx.cu); ops/ltx_fused.go checks the
// shapes.
func init() {
	modules = append(modules, &lazyModule{name: "ltx", data: ltxPTX})
	registry.Register(registry.Key{Op: "ltx_qk", Dev: device.KindCUDA, DType: dtype.BF16}, ltxQKCUDA)
	registry.Register(registry.Key{Op: "ltx_gate", Dev: device.KindCUDA, DType: dtype.BF16}, ltxGateCUDA)
	registry.Register(registry.Key{Op: "gelu_to_bf16", Dev: device.KindCUDA, DType: dtype.BF16}, geluToBF16CUDA)
}

// ltxQKCUDA: Inputs y, w, cos, sin (the tables nil without RoPE); Output
// (rows, cols) BF16. Attrs heads, dh, s, eps.
func ltxQKCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	fn, err := ltxKernel(out, "ltx_qk_bf16")
	if err != nil {
		return err
	}
	rows, cols := int64(in[0].Dim(0)), int32(in[0].Dim(1))
	if rows == 0 {
		return nil
	}
	if rows > 1<<31-1 {
		return fmt.Errorf("cuda ltx_qk: %d rows", rows)
	}
	H, Dh, S, eps := int32(wanAttr(ctx, "heads")), int32(wanAttr(ctx, "dh")), wanAttr(ctx, "s"), wanF32Attr(ctx, "eps")
	y, w, c, s, o := wanPtr(in[0]), wanPtr(in[1]), wanPtr(in[2]), wanPtr(in[3]), wanPtr(out)
	args := []unsafe.Pointer{unsafe.Pointer(&y), unsafe.Pointer(&w), unsafe.Pointer(&c), unsafe.Pointer(&s), unsafe.Pointer(&o),
		unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&H), unsafe.Pointer(&Dh), unsafe.Pointer(&S), unsafe.Pointer(&eps)}
	return cudart.LaunchKernel(fn, uint32(rows), 1, 1, 256, 1, 1, 0, 0, args)
}

// ltxGateCUDA: Inputs o, logits; Output BF16 like o. Attrs dh.
func ltxGateCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	fn, err := ltxKernel(out, "ltx_gate_bf16")
	if err != nil {
		return err
	}
	n, Dh := int64(out.NumElements()), int32(wanAttr(ctx, "dh"))
	if n == 0 {
		return nil
	}
	o, l, p := wanPtr(in[0]), wanPtr(in[1]), wanPtr(out)
	args := []unsafe.Pointer{unsafe.Pointer(&o), unsafe.Pointer(&l), unsafe.Pointer(&p), unsafe.Pointer(&n), unsafe.Pointer(&Dh)}
	return cudart.LaunchKernel(fn, uint32((n+255)/256), 1, 1, 256, 1, 1, 0, 0, args)
}

// geluToBF16CUDA: Inputs x F32; Output BF16 like x.
func geluToBF16CUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	fn, err := ltxKernel(out, "gelu_f32_bf16")
	if err != nil {
		return err
	}
	n := int64(out.NumElements())
	if n == 0 {
		return nil
	}
	x, p := wanPtr(in[0]), wanPtr(out)
	args := []unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&p), unsafe.Pointer(&n)}
	return cudart.LaunchKernel(fn, uint32((n+255)/256), 1, 1, 256, 1, 1, 0, 0, args)
}

// ltxKernel is kernel name on out's device.
func ltxKernel(out *tensor.Tensor, name string) (*cudart.Function, error) {
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return nil, err
	}
	return GetKernel(name)
}
