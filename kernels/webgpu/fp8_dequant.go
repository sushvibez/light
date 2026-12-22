//go:build !nowebgpu

package webgpu

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
)

func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		registry.Register(registry.Key{Op: "fp8_block_dequant", Dev: device.KindWebGPU, DType: dt}, fp8BlockDequant)
	}
}

// fp8BlockDequant: ops.DequantizeF8Block in one pass,
// out[r, c] = f32(w[r, c]) · scale[r/bR, c/bC], rounded once to F32 or BF16
// (round to nearest even), as the CPU kernel does.
//
//	Inputs: w (R, C) F8E4M3 contiguous (any byte offset), scale (R/bR, C/bC) F32
//	Output: (R, C) F32 or BF16, contiguous
//	Attrs:  "block_r", "block_c" int
func fp8BlockDequant(ctx *registry.Context) error {
	w, out := ctx.Inputs[0], ctx.Output
	bR, _ := ctx.Attrs["block_r"].(int)
	bC, _ := ctx.Attrs["block_c"].(int)
	R, C := w.Dim(0), w.Dim(1)
	if bR <= 0 || bC <= 0 || R%bR != 0 || C%bC != 0 {
		return fmt.Errorf("webgpu fp8_block_dequant: (%d, %d) not a multiple of block (%d, %d)", R, C, bR, bC)
	}
	if !w.IsContiguous() {
		return fmt.Errorf("webgpu fp8_block_dequant: weight must be contiguous")
	}
	s, err := contig(ctx.Inputs[1])
	if err != nil {
		return err
	}
	n := R * C
	mode := uint32(0)
	if out.DType() == dtype.BF16 {
		if n%2 != 0 {
			return fmt.Errorf("webgpu fp8_block_dequant: BF16 output of %d elements is not whole words", n)
		}
		mode, n = 1, n/2 // one thread per output word
	}
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	params, err := d.Uniform(uint32(n), uint32(C), uint32(bR), uint32(bC),
		uint32(C/bC), uint32(w.Offset()), mode, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	return run1D(d, "fp8_block_dequant", []wgpudev.Binding{rd(raw(w)), rd(raw(s)), rw(raw(out)), uni(params)}, n)
}
