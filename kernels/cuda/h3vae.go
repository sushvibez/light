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

//go:embed ptx/h3vae.ptx
var h3vaePTX []byte

// MiniMax-H3's ViT decoder kernels (src/h3vae.cu); ops/h3vae.go checks the
// shapes. Op h3vae, the kernel named by Attrs "k".
func init() {
	modules = append(modules, &lazyModule{name: "h3vae", data: h3vaePTX})
	registry.Register(registry.Key{Op: "h3vae", Dev: device.KindCUDA, DType: dtype.F32}, h3vaeCUDA)
}

// h3vaeCUDA: Attrs k (qk, bias, swiglu, res), cols, and for qk heads, r,
// eps. Inputs per kernel as in h3vae.cu, the output last.
func h3vaeCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	k, _ := ctx.Attrs["k"].(string)
	n, cols := uint64(out.NumElements()), uint64(wanAttr(ctx, "cols"))
	if n == 0 {
		return nil
	}
	if cols == 0 || n%cols != 0 {
		return fmt.Errorf("cuda h3vae %s: %d elements in rows of %d", k, n, cols)
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("h3vae_" + map[string]string{"qk": "qk_bf16", "bias": "bias_bf16", "swiglu": "swiglu_bf16", "res": "res_f32"}[k])
	if err != nil {
		return err
	}
	var p []uintptr
	for _, t := range in {
		p = append(p, wanPtr(t))
	}
	o := wanPtr(out)
	var args []unsafe.Pointer
	for i := range p {
		args = append(args, unsafe.Pointer(&p[i]))
	}
	args = append(args, unsafe.Pointer(&o))
	if k == "qk" {
		rows := n / cols
		H, R, eps := int32(wanAttr(ctx, "heads")), int32(wanAttr(ctx, "r")), wanF32Attr(ctx, "eps")
		args = append(args, unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&H), unsafe.Pointer(&R), unsafe.Pointer(&eps))
		if (rows+7)/8 > 1<<31-1 {
			return fmt.Errorf("cuda h3vae qk: %d head rows", rows)
		}
		return cudart.LaunchKernel(fn, uint32((rows+7)/8), 1, 1, 256, 1, 1, 0, 0, args)
	}
	args = append(args, unsafe.Pointer(&n), unsafe.Pointer(&cols))
	return Launch1D(fn, n, args)
}
