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
	registry.Register(registry.Key{Op: "matmul_w8", Dev: device.KindWebGPU, DType: dtype.F8E4M3}, matmulW8)
}

// matmulW8: ops.MatMulF8W on WebGPU — x (M, K) F32 times an F8E4M3 weight
// (N, K) with an F32 block scale (N/bR, K/bC), transposed, F32 out. The
// codes are widened in the shader (four per u32 word), exactly as
// DequantizeF8Block forms them; decode (M ≤ 8) runs gemv8, larger M the
// tiled matmul8.
func matmulW8(ctx *registry.Context) error {
	x, w, s, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
	bR, _ := ctx.Attrs["block_r"].(int)
	bC, _ := ctx.Attrs["block_c"].(int)
	if bR <= 0 || bC <= 0 || N%bR != 0 || K%bC != 0 {
		return fmt.Errorf("webgpu matmul_w8: (%d, %d) not a multiple of block (%d, %d)", N, K, bR, bC)
	}
	if uint64(N)*uint64(K) >= 1<<32 {
		return fmt.Errorf("webgpu matmul_w8: weight (%d, %d) too large for 32-bit indexing", N, K)
	}
	d, err := dev()
	if err != nil {
		return err
	}
	if x, err = contig(x); err != nil {
		return err
	}
	if w, err = contig(w); err != nil {
		return err
	}
	if s, err = contig(s); err != nil {
		return err
	}
	params, err := d.Uniform(uint32(M), uint32(N), uint32(K), uint32(bR), uint32(bC), uint32(K/bC), 0, 0)
	if err != nil {
		return err
	}
	defer params.Release()
	binds := []wgpudev.Binding{rd(raw(x)), rd(raw(w)), rd(raw(s)), rw(raw(out)), uni(params)}
	if M <= gemvMaxM {
		gx, gy := d.Rows(uint64(N))
		return d.Run("gemv8", shader("gemv8"), binds, gx, gy, 1)
	}
	return d.Run("matmul8", shader("matmul8"), binds, uint32((M+matmulTile-1)/matmulTile), uint32((N+matmulTile-1)/matmulTile), 1)
}
