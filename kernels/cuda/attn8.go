//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
)

//go:embed ptx/attn8.ptx
var attn8PTX []byte

// attn8_sm89.ptx is compiled for compute_89 (its FP8 mma); older GPUs
// never load it (ptxForCC refuses it there).
//
//go:embed ptx/attn8_sm89.ptx
var attn8SM89PTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "attn8", data: attn8PTX}, &lazyModule{name: "attn8_sm89", data: attn8SM89PTX})
	registry.Register(registry.Key{Op: "flash_attention_8", Dev: device.KindCUDA, DType: dtype.BF16}, attn8CUDA)
}

const (
	attn8Chunk    = 1024  // ops.Attn8Chunk, A8_CHUNK in attn8.cu
	attn8F16Stage = 26880 // attn8.cuh's stage bytes: K tile, F16 V tile, key scales
	attn8FP8Smem  = 2 * 19712
)

var (
	attn8SmemSet sync.Map // kernel name -> true once its shared-memory limit is raised
	attn8CCs     sync.Map // device ordinal -> compute capability, major*10 + minor
)

func attn8CC(ord int) (int, error) {
	if v, ok := attn8CCs.Load(ord); ok {
		return v.(int), nil
	}
	p, err := cudart.GetDeviceProperties(ord)
	if err != nil {
		return 0, err
	}
	cc := p.ComputeMajor*10 + p.ComputeMinor
	attn8CCs.Store(ord, cc)
	return cc, nil
}

// attn8CUDA runs ops.FlashAttention8SeqMajorInPlace (kernels/cuda/src/attn8.cu,
// attn8_sm89.cu): the statistics of k and v, the rewriting of q, k, v in
// place, then the attention.
//
//	Inputs: q, k, v BF16 (B, S, H, 128); ws F32, ops.Attn8ScratchLen values
//	Output: F32 (B, S, H, 128)
//	Attrs:  "scale" float64, "pv" string ("f16", "fp8", "" for FP8 on
//	        compute capability 8.9 and newer, else F16)
func attn8CUDA(ctx *registry.Context) error {
	q, k, v, ws, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Output
	B, S, H := q.Dim(0), q.Dim(1), q.Dim(2)
	BH := B * H
	ord := out.Device().Ordinal()
	cc, err := attn8CC(ord)
	if err != nil {
		return err
	}
	pv, _ := ctx.Attrs["pv"].(string)
	fp8 := cc >= 89
	switch pv {
	case "fp8":
		if cc < 89 {
			return fmt.Errorf("cuda flash_attention_8: FP8 P·V needs compute capability 8.9 or newer; this GPU is %d.%d", cc/10, cc%10)
		}
	case "f16":
		fp8 = false
	case "":
	default:
		return fmt.Errorf("cuda flash_attention_8: pv %q", pv)
	}
	if cc < 75 {
		return fmt.Errorf("cuda flash_attention_8: needs compute capability 7.5 or newer; this GPU is %d.%d", cc/10, cc%10)
	}
	if err := cudart.SetDevice(ord); err != nil {
		return err
	}
	spad, chunks := (S+63)/64*64, (S+attn8Chunk-1)/attn8Chunk
	w := ws.Storage().CUDAPtr()
	qsP := w
	ksP := qsP + uintptr(4*BH*spad)
	kmP := ksP + uintptr(4*BH*spad)
	vsP := kmP + uintptr(4*BH*128)
	partP := vsP + uintptr(4*BH*128)
	qP, kP, vP, oP := q.Storage().CUDAPtr(), k.Storage().CUDAPtr(), v.Storage().CUDAPtr(), out.Storage().CUDAPtr()
	s32, h32, spad32, chunks32 := int32(S), int32(H), int32(spad), int32(chunks)

	fn, err := GetKernel("attn8_stats")
	if err != nil {
		return err
	}
	if err := cudart.LaunchKernel(fn, uint32(chunks), uint32(BH), 1, 128, 1, 1, 0, 0, []unsafe.Pointer{
		unsafe.Pointer(&kP), unsafe.Pointer(&vP), unsafe.Pointer(&partP), unsafe.Pointer(&s32), unsafe.Pointer(&h32)}); err != nil {
		return err
	}
	vmax := float32(1)
	if fp8 {
		vmax = 448
	}
	if fn, err = GetKernel("attn8_stats_final"); err != nil {
		return err
	}
	if err := cudart.LaunchKernel(fn, uint32(BH), 1, 1, 128, 1, 1, 0, 0, []unsafe.Pointer{
		unsafe.Pointer(&partP), unsafe.Pointer(&kmP), unsafe.Pointer(&vsP), unsafe.Pointer(&s32), unsafe.Pointer(&chunks32), unsafe.Pointer(&vmax)}); err != nil {
		return err
	}
	rows := int64(B) * int64(S) * int64(H)
	f8 := int32(0)
	if fp8 {
		f8 = 1
	}
	if fn, err = GetKernel("attn8_quant"); err != nil {
		return err
	}
	if err := cudart.LaunchKernel(fn, uint32((rows+7)/8), 3, 1, 256, 1, 1, 0, 0, []unsafe.Pointer{
		unsafe.Pointer(&qP), unsafe.Pointer(&kP), unsafe.Pointer(&vP), unsafe.Pointer(&kmP), unsafe.Pointer(&vsP),
		unsafe.Pointer(&qsP), unsafe.Pointer(&ksP), unsafe.Pointer(&s32), unsafe.Pointer(&h32), unsafe.Pointer(&spad32),
		unsafe.Pointer(&rows), unsafe.Pointer(&f8)}); err != nil {
		return err
	}

	name, smem := "attn8_f16", attn8F16Stage
	if cc >= 80 {
		smem *= 2 // double-buffered (cp.async)
	}
	if fp8 {
		name, smem = "attn8_fp8", attn8FP8Smem
	}
	if fn, err = GetKernel(name); err != nil {
		return err
	}
	if smem > 48*1024 {
		if _, ok := attn8SmemSet.Load(name); !ok {
			if err := flashSmemFits("flash_attention_8", smem, ord); err != nil {
				return err
			}
			if err := fn.SetMaxDynamicSharedMemory(smem); err != nil {
				return err
			}
			attn8SmemSet.Store(name, true)
		}
	}
	sl2 := float32(ctx.Attrs["scale"].(float64) * math.Log2E)
	return cudart.LaunchKernel(fn, uint32(spad/64), uint32(BH), 1, 128, 1, 1, uint32(smem), 0, []unsafe.Pointer{
		unsafe.Pointer(&qP), unsafe.Pointer(&kP), unsafe.Pointer(&vP), unsafe.Pointer(&qsP), unsafe.Pointer(&ksP),
		unsafe.Pointer(&vsP), unsafe.Pointer(&oP), unsafe.Pointer(&s32), unsafe.Pointer(&h32), unsafe.Pointer(&spad32), unsafe.Pointer(&sl2)})
}
