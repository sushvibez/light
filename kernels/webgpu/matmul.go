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
	registry.Register(registry.Key{Op: "matmul", Dev: device.KindWebGPU, DType: dtype.F32}, matmulF32)
	registry.Register(registry.Key{Op: "matmul_batched", Dev: device.KindWebGPU, DType: dtype.F32}, matmulBatchedF32)
}

const matmulTile = 16

// gemvMaxM is MAXM in gemv.wgsl: x · Wᵀ with at most this many rows runs
// the GEMV kernel.
const gemvMaxM = 8

func matmulF32(ctx *registry.Context) error {
	a, b, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	if a.Rank() != 2 || b.Rank() != 2 {
		return fmt.Errorf("webgpu matmul: only 2-D supported (got ranks %d and %d)", a.Rank(), b.Rank())
	}
	a, err := contig(a)
	if err != nil {
		return err
	}
	m, k := a.Dim(0), a.Dim(1)
	n := b.Dim(1)
	// nn.Linear passes W^T as a transpose view of the row-major (N, K)
	// weight: strides (1, K), offset 0. Read it in place via the transB
	// flag instead of materialising a K×N copy on every forward.
	transB := uint32(0)
	if b.Offset() == 0 && b.Strides().Get(0) == 1 && b.Strides().Get(1) == k && !(k == 1 && n == 1) {
		transB = 1
	} else {
		b, err = contig(b)
		if err != nil {
			return err
		}
	}
	d, err := dev()
	if err != nil {
		return err
	}
	if m == 0 || n == 0 {
		return nil
	}
	if transB == 1 && m <= gemvMaxM {
		// Decode: one workgroup per output column reading the weight row.
		params, err := d.Uniform(uint32(m), uint32(n), uint32(k), 0)
		if err != nil {
			return err
		}
		defer params.Release()
		gx, gy := d.Rows(uint64(n))
		return d.Run("gemv", shader("gemv"), []wgpudev.Binding{rd(raw(a)), rd(raw(b)), rw(raw(out)), uni(params)}, gx, gy, 1)
	}
	params, err := d.Uniform(uint32(m), uint32(n), uint32(k), transB)
	if err != nil {
		return err
	}
	defer params.Release()
	binds := []wgpudev.Binding{rd(raw(a)), rd(raw(b)), rw(raw(out)), uni(params)}
	if !matmulOld() {
		layout := "n"
		if transB == 1 {
			layout = "t"
		}
		return runTiledMatmul(d, mmTile(layout, k%4 == 0 && n%4 == 0), binds, m, n)
	}
	wx := uint32((m + matmulTile - 1) / matmulTile)
	wy := uint32((n + matmulTile - 1) / matmulTile)
	return d.Run("matmul", shader("matmul"), binds, wx, wy, 1)
}

func matmulBatchedF32(ctx *registry.Context) error {
	a, b, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	if a.Rank() != 3 || b.Rank() != 3 {
		return fmt.Errorf("webgpu matmul_batched: need rank-3, got %d and %d", a.Rank(), b.Rank())
	}
	a, err := contig(a)
	if err != nil {
		return err
	}
	b, err = contig(b)
	if err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	batch, m, k := a.Dim(0), a.Dim(1), a.Dim(2)
	n := b.Dim(2)
	if batch == 0 || m == 0 || n == 0 {
		return nil
	}
	if uint32(batch) > d.MaxWorkgroupsPerDim {
		return fmt.Errorf("webgpu matmul_batched: batch %d exceeds max workgroups per dimension %d", batch, d.MaxWorkgroupsPerDim)
	}
	params, err := d.Uniform(uint32(m), uint32(n), uint32(k), 0)
	if err != nil {
		return err
	}
	defer params.Release()
	wx := uint32((m + matmulTile - 1) / matmulTile)
	wy := uint32((n + matmulTile - 1) / matmulTile)
	return d.Run("batchedmatmul", shader("batchedmatmul"), []wgpudev.Binding{rd(raw(a)), rd(raw(b)), rw(raw(out)), uni(params)}, wx, wy, uint32(batch))
}
