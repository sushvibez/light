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

//go:embed ptx/zimage.ptx
var zimagePTX []byte

// The Z-Image DiT block's kernels (src/zimage.cu); ops/zimage.go checks the
// shapes. Op zimage, the kernel named by Attrs "k".
func init() {
	modules = append(modules, &lazyModule{name: "zimage", data: zimagePTX})
	registry.Register(registry.Key{Op: "zimage", Dev: device.KindCUDA, DType: dtype.F32}, zimageCUDA)
}

// zimageCUDA: Attrs k (qk, rms, res), cols, eps, and for qk heads. Inputs
// per kernel as in zimage.cu, the output last.
func zimageCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	k, _ := ctx.Attrs["k"].(string)
	n, cols := uint64(out.NumElements()), uint64(wanAttr(ctx, "cols"))
	if n == 0 {
		return nil
	}
	if cols == 0 || n%cols != 0 {
		return fmt.Errorf("cuda zimage %s: %d elements in rows of %d", k, n, cols)
	}
	name := map[string]string{"qk": "zimage_qk_bf16", "rms": "zimage_rms_bf16", "res": "zimage_rms_res"}[k]
	if name == "" {
		return fmt.Errorf("cuda zimage: kernel %q", k)
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel(name)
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
	rows, eps := n/cols, wanF32Attr(ctx, "eps")
	args = append(args, unsafe.Pointer(&rows), unsafe.Pointer(&cols))
	if k == "qk" {
		H := int32(wanAttr(ctx, "heads"))
		args = append(args, unsafe.Pointer(&H), unsafe.Pointer(&eps))
		if (rows+7)/8 > 1<<31-1 {
			return fmt.Errorf("cuda zimage qk: %d head rows", rows)
		}
		return cudart.LaunchKernel(fn, uint32((rows+7)/8), 1, 1, 256, 1, 1, 0, 0, args)
	}
	args = append(args, unsafe.Pointer(&eps))
	if rows > 1<<31-1 {
		return fmt.Errorf("cuda zimage %s: %d rows", k, rows)
	}
	return cudart.LaunchKernel(fn, uint32(rows), 1, 1, 256, 1, 1, 0, 0, args)
}
