//go:build !nowebgpu

package webgpu

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"
)

func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.I32, dtype.I64} {
		registry.Register(registry.Key{Op: "sort", Dev: device.KindWebGPU, DType: dt}, sortWebGPU)
	}
	registry.Register(registry.Key{Op: "topk", Dev: device.KindWebGPU, DType: dtype.F32}, topkWebGPU)
}

// sortWebGPU: ops.Sort (F32, I32, I64) — every row of the contiguous input
// along the last axis, values to Output and I64 positions to Inputs[1]; a bitonic network
// over the row padded to a power of two, ties by position (the CPU's
// stable order).
func sortWebGPU(ctx *registry.Context) error {
	in, idx, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	return bitonicRows(in, out, idx, in.Dim(-1), ctx.Attrs["descending"].(bool))
}

// topkWebGPU: ops.TopK — the first k of each row's sort (largest first
// when "largest"), values to Output and I64 positions to Attrs["idx"].
func topkWebGPU(ctx *registry.Context) error {
	in, out := ctx.Inputs[0], ctx.Output
	idx := ctx.Attrs["idx"].(*tensor.Tensor)
	return bitonicRows(in, out, idx, ctx.Attrs["k"].(int), ctx.Attrs["largest"].(bool))
}

func bitonicRows(in, vals, idx *tensor.Tensor, outCols int, desc bool) error {
	cols := in.Dim(-1)
	if cols == 0 || outCols == 0 || in.NumElements() == 0 {
		return nil
	}
	if outCols > cols {
		return fmt.Errorf("webgpu sort: %d outputs of a %d-column row", outCols, cols)
	}
	rows := in.NumElements() / cols
	var mode, ew uint32
	switch in.DType() {
	case dtype.F32:
		mode, ew = 0, 1
	case dtype.I32:
		mode, ew = 1, 1
	case dtype.I64:
		mode, ew = 2, 2
	default:
		return fmt.Errorf("webgpu sort: dtype %v", in.DType())
	}
	P := 1
	for P < cols {
		P *= 2
	}
	d, err := dev()
	if err != nil {
		return err
	}
	in, err = contig(in)
	if err != nil {
		return err
	}
	total := rows * P
	if uint64(total) > 1<<32-1 {
		return fmt.Errorf("webgpu sort: %d rows of %d too large", rows, P)
	}
	keyBuf, err := d.Alloc(uint64(8*total), false)
	if err != nil {
		return err
	}
	defer d.Free(keyBuf)
	idxBuf, err := d.Alloc(uint64(4*total), false)
	if err != nil {
		return err
	}
	defer d.Free(idxBuf)
	ds := uint32(0)
	if desc {
		ds = 1
	}
	binds := func(p *wgpudev.Param) []wgpudev.Binding {
		return []wgpudev.Binding{rd(raw(in)), rw(keyBuf.Buf), rw(idxBuf.Buf), rw(raw(vals)), rw(raw(idx)), uni(p)}
	}
	step := func(n int, phase, j, k uint32) error {
		p, err := d.Uniform(uint32(n), uint32(P), uint32(cols), phase, j, k, uint32(outCols), ds, mode, ew, 0, 0)
		if err != nil {
			return err
		}
		defer p.Release()
		return run1D(d, "bitonic", binds(p), n)
	}
	if err := step(total, 0, 0, 0); err != nil {
		return err
	}
	for k := 2; k <= P; k *= 2 {
		for j := k / 2; j > 0; j /= 2 {
			if err := step(total, 1, uint32(j), uint32(k)); err != nil {
				return err
			}
		}
	}
	return step(rows*outCols, 2, 0, 0)
}
