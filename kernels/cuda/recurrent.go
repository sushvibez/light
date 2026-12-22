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

//go:embed ptx/recurrent.ptx
var recurrentPTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "recurrent", data: recurrentPTX})
	registry.Register(registry.Key{Op: "mamba_scan", Dev: device.KindCUDA, DType: dtype.F32}, mambaScanCUDA)
	registry.Register(registry.Key{Op: "rwkv_wkv", Dev: device.KindCUDA, DType: dtype.F32}, rwkvWKVCUDA)
}

const (
	msK    = 4  // MS_K in recurrent.cu: state values a lane keeps
	wkvMax = 64 // WKV_MAX: the largest head size
)

// mambaScanCUDA: ops.Mamba.Scan, a group of L lanes per (batch, channel).
//
//	Inputs: x, dt (B,T,E), xdbc (B,T,R+2N) F32, proj (B,T,2E) F32 or BF16,
//	        coef (E,N+2), state (B,E,N), final (B,E,N) written (may be state)
//	Output: (B,T,E)
//	Attrs:  "rank", "state" int
func mambaScanCUDA(ctx *registry.Context) error {
	x, proj, out := ctx.Inputs[0], ctx.Inputs[3], ctx.Output
	R, N := ctx.Attrs["rank"].(int), ctx.Attrs["state"].(int)
	if N > 32*msK {
		return fmt.Errorf("cuda mamba_scan: state size %d (up to %d supported)", N, 32*msK)
	}
	B, T, E := x.Dim(0), x.Dim(1), x.Dim(2)
	if B*E == 0 {
		return nil
	}
	L := 1
	for L < N && L < 32 {
		L <<= 1
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("mamba_scan_f32")
	if err != nil {
		return err
	}
	var ptrs [8]uintptr
	for i, t := range ctx.Inputs {
		ptrs[i] = t.Storage().CUDAPtr()
	}
	ptrs[7] = out.Storage().CUDAPtr()
	ints := [7]int32{int32(B), int32(T), int32(E), int32(N), int32(R), int32(L), isBF16(proj.DType())}
	args := make([]unsafe.Pointer, 0, len(ptrs)+len(ints))
	for i := range ptrs {
		args = append(args, unsafe.Pointer(&ptrs[i]))
	}
	for i := range ints {
		args = append(args, unsafe.Pointer(&ints[i]))
	}
	const block = 256
	per := block / L
	return cudart.LaunchKernel(fn, uint32((B*E+per-1)/per), 1, 1, block, 1, 1, 0, 0, args)
}

// rwkvWKVCUDA: ops.WKV, one block per (batch, head).
//
//	Inputs: r, k, v (B,T,C), w (B,T,C) or (C,) when "static", u (C,),
//	        state, final (B,H,N,N) (final may be state)
//	Output: (B,T,C)
//	Attrs:  "heads" int, "static" bool
func rwkvWKVCUDA(ctx *registry.Context) error {
	r, out := ctx.Inputs[0], ctx.Output
	H, static := ctx.Attrs["heads"].(int), ctx.Attrs["static"].(bool)
	B, T, C := r.Dim(0), r.Dim(1), r.Dim(2)
	N := C / H
	if N > wkvMax {
		return fmt.Errorf("cuda rwkv_wkv: head size %d (up to %d supported)", N, wkvMax)
	}
	if B*H == 0 || T == 0 {
		return nil
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("rwkv_wkv_f32")
	if err != nil {
		return err
	}
	var ptrs [8]uintptr
	for i, t := range ctx.Inputs {
		ptrs[i] = t.Storage().CUDAPtr()
	}
	ptrs[7] = out.Storage().CUDAPtr()
	st := int32(0)
	if static {
		st = 1
	}
	ints := [5]int32{int32(B), int32(T), int32(H), int32(N), st}
	args := make([]unsafe.Pointer, 0, len(ptrs)+len(ints))
	for i := range ptrs {
		args = append(args, unsafe.Pointer(&ptrs[i]))
	}
	for i := range ints {
		args = append(args, unsafe.Pointer(&ints[i]))
	}
	return cudart.LaunchKernel(fn, uint32(B*H), 1, 1, uint32((N+31)/32*32), 1, 1, 0, 0, args)
}
