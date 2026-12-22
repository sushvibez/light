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
)

//go:embed ptx/h3.ptx
var h3PTX []byte

// MiniMax-H3's fused block kernels (src/h3.cu); ops/h3_fused.go checks the
// shapes.
func init() {
	modules = append(modules, &lazyModule{name: "h3", data: h3PTX})
	registry.Register(registry.Key{Op: "h3_res_rms", Dev: device.KindCUDA, DType: dtype.F32}, h3ResRMSCUDA)
	registry.Register(registry.Key{Op: "h3_qk", Dev: device.KindCUDA, DType: dtype.BF16}, h3QKCUDA)
}

// h3ResRMSCUDA: Inputs y, gate, gidx, w, scale, shift, nidx, out (y or out
// nil when unused); Output x, updated in place. Attrs gstride, nstride, eps.
func h3ResRMSCUDA(ctx *registry.Context) error {
	in, x := ctx.Inputs, ctx.Output
	name := "h3_res_rms_f32"
	if in[7] != nil && in[7].DType() == dtype.BF16 {
		name = "h3_res_rms_bf16"
	}
	if err := cudart.SetDevice(x.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel(name)
	if err != nil {
		return err
	}
	rows, cols := int64(x.Dim(0)), int32(x.Dim(1))
	if rows == 0 {
		return nil
	}
	gs, ns, eps := wanAttr(ctx, "gstride"), wanAttr(ctx, "nstride"), wanF32Attr(ctx, "eps")
	xp, y, g, gi, w, sc, sh, ni, o := wanPtr(x), wanPtr(in[0]), wanPtr(in[1]), wanPtr(in[2]), wanPtr(in[3]), wanPtr(in[4]),
		wanPtr(in[5]), wanPtr(in[6]), wanPtr(in[7])
	args := []unsafe.Pointer{unsafe.Pointer(&xp), unsafe.Pointer(&y), unsafe.Pointer(&g), unsafe.Pointer(&gi), unsafe.Pointer(&gs),
		unsafe.Pointer(&w), unsafe.Pointer(&sc), unsafe.Pointer(&sh), unsafe.Pointer(&ni), unsafe.Pointer(&ns),
		unsafe.Pointer(&o), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&eps)}
	return cudart.LaunchKernel(fn, uint32(rows), 1, 1, 256, 1, 1, 0, 0, args)
}

// h3QKCUDA: Inputs y, w, cos, sin; Attrs heads, r, eps.
func h3QKCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("h3_qk_bf16")
	if err != nil {
		return err
	}
	n := int64(out.NumElements() / 128)
	if n == 0 {
		return nil
	}
	if (n+7)/8 > 1<<31-1 {
		return fmt.Errorf("cuda h3_qk: %d head rows", n)
	}
	H, R, eps := int32(wanAttr(ctx, "heads")), int32(wanAttr(ctx, "r")), wanF32Attr(ctx, "eps")
	y, w, c, s, o := wanPtr(in[0]), wanPtr(in[1]), wanPtr(in[2]), wanPtr(in[3]), wanPtr(out)
	args := []unsafe.Pointer{unsafe.Pointer(&y), unsafe.Pointer(&w), unsafe.Pointer(&c), unsafe.Pointer(&s), unsafe.Pointer(&o),
		unsafe.Pointer(&n), unsafe.Pointer(&H), unsafe.Pointer(&R), unsafe.Pointer(&eps)}
	return cudart.LaunchKernel(fn, uint32((n+7)/8), 1, 1, 256, 1, 1, 0, 0, args)
}
