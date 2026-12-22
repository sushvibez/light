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

//go:embed ptx/mamba2.ptx
var mamba2PTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "mamba2", data: mamba2PTX})
	registry.Register(registry.Key{Op: "mamba2_conv", Dev: device.KindCUDA, DType: dtype.F32}, mamba2Conv)
	registry.Register(registry.Key{Op: "mamba2_scan", Dev: device.KindCUDA, DType: dtype.F32}, mamba2Scan)
	registry.Register(registry.Key{Op: "mamba2_norm", Dev: device.KindCUDA, DType: dtype.F32}, mamba2Norm)
}

const (
	m2Seg = 64 // M2_SEG in mamba2.cu: tokens a conv thread walks
	m2CH  = 16 // M2_CH: tokens the scan stages at a time
)

func isBF16(dt dtype.DType) int32 {
	if dt == dtype.BF16 {
		return 1
	}
	return 0
}

// mamba2Conv: ops.Mamba2.Conv, kernel 4.
//
//	Inputs: proj (B,T,W) F32 or BF16, w (C,4), bias (C,), state (B,C,3), final written (may be state for T = 1)
//	Output: (B,T,C)
//	Attrs:  "off" int, the first conv channel of proj
func mamba2Conv(ctx *registry.Context) error {
	proj, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	B, T, W, C := proj.Dim(0), proj.Dim(1), proj.Dim(2), w.Dim(0)
	if w.Dim(1) != 4 {
		return fmt.Errorf("cuda mamba2_conv: kernel size %d, want 4", w.Dim(1))
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("mamba2_conv_f32")
	if err != nil {
		return err
	}
	pP, wP, bP := proj.Storage().CUDAPtr(), w.Storage().CUDAPtr(), ctx.Inputs[2].Storage().CUDAPtr()
	sP, fP, oP := ctx.Inputs[3].Storage().CUDAPtr(), ctx.Inputs[4].Storage().CUDAPtr(), out.Storage().CUDAPtr()
	b32, t32, c32, w32, off, bf := int32(B), int32(T), int32(C), int32(W), int32(ctx.Attrs["off"].(int)), isBF16(proj.DType())
	return Launch1D(fn, uint64(B*((T+m2Seg-1)/m2Seg)*C), []unsafe.Pointer{
		unsafe.Pointer(&pP), unsafe.Pointer(&wP), unsafe.Pointer(&bP), unsafe.Pointer(&sP), unsafe.Pointer(&fP), unsafe.Pointer(&oP),
		unsafe.Pointer(&b32), unsafe.Pointer(&t32), unsafe.Pointer(&c32), unsafe.Pointer(&w32), unsafe.Pointer(&off), unsafe.Pointer(&bf),
	})
}

// mamba2Scan: ops.Mamba2.Scan, one block per (batch, head).
//
//	Inputs: xbc (B,T,C), proj (B,T,W) F32 or BF16, dtBias, negA, d (H,),
//	        state (B,H,P,N), final (B,H,P,N) written (may be state)
//	Output: (B,T,H*P)
//	Attrs:  "heads", "head_dim", "groups", "state" int
func mamba2Scan(ctx *registry.Context) error {
	proj, out := ctx.Inputs[1], ctx.Output
	H, P, G, N := ctx.Attrs["heads"].(int), ctx.Attrs["head_dim"].(int), ctx.Attrs["groups"].(int), ctx.Attrs["state"].(int)
	B, T, W := proj.Dim(0), proj.Dim(1), proj.Dim(2)
	shared := m2CH * (P + 2*N + 2) * 4
	if N > 128 || P > 256 || shared > 48<<10 {
		return fmt.Errorf("cuda mamba2_scan: head dim %d, state size %d (up to 256 and 128 supported)", P, N)
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("mamba2_scan_f32")
	if err != nil {
		return err
	}
	var ptrs [8]uintptr
	for i, x := range ctx.Inputs {
		ptrs[i] = x.Storage().CUDAPtr()
	}
	ptrs[7] = out.Storage().CUDAPtr()
	ints := [8]int32{int32(B), int32(T), int32(H), int32(P), int32(G), int32(N), int32(W), isBF16(proj.DType())}
	args := make([]unsafe.Pointer, 0, 16)
	for i := range ptrs {
		args = append(args, unsafe.Pointer(&ptrs[i]))
	}
	for i := range ints {
		args = append(args, unsafe.Pointer(&ints[i]))
	}
	return cudart.LaunchKernel(fn, uint32(B*H), 1, 1, uint32((P+7)/8*8), 1, 1, uint32(shared), 0, args)
}

// mamba2Norm: ops.Mamba2.Norm, one block per (row, group).
//
//	Inputs: y (B,T,I) F32, proj (B,T,W) F32 or BF16, w (I,) F32
//	Output: (B,T,I) F32 or BF16
//	Attrs:  "eps" float64, "groups" int
func mamba2Norm(ctx *registry.Context) error {
	y, proj, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	I, G := y.Dim(2), ctx.Attrs["groups"].(int)
	rows := int64(y.Dim(0)) * int64(y.Dim(1))
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("mamba2_norm_f32")
	if err != nil {
		return err
	}
	yP, pP, wP, oP := y.Storage().CUDAPtr(), proj.Storage().CUDAPtr(), ctx.Inputs[2].Storage().CUDAPtr(), out.Storage().CUDAPtr()
	i32, g32, w32, eps := int32(I), int32(G), int32(proj.Dim(2)), float32(ctx.Attrs["eps"].(float64))
	bf, obf := isBF16(proj.DType()), isBF16(out.DType())
	return cudart.LaunchKernel(fn, uint32(rows)*uint32(G), 1, 1, 256, 1, 1, 0, 0, []unsafe.Pointer{
		unsafe.Pointer(&yP), unsafe.Pointer(&pP), unsafe.Pointer(&wP), unsafe.Pointer(&oP), unsafe.Pointer(&rows),
		unsafe.Pointer(&i32), unsafe.Pointer(&g32), unsafe.Pointer(&w32), unsafe.Pointer(&eps), unsafe.Pointer(&bf), unsafe.Pointer(&obf),
	})
}
