//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"os"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
)

//go:embed ptx/flash_attn_hopper.ptx
var flashHopperPTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "flash_attn_hopper", data: flashHopperPTX})
	registry.Register(registry.Key{Op: "flash_attention_bf16", Dev: device.KindCUDA, DType: dtype.BF16}, flashAttnBF16CUDA)
	registry.Register(registry.Key{Op: "flash_attention_bf16", Dev: device.KindCUDA, DType: dtype.F16}, flashAttnBF16CUDA)
}

const (
	flashBF16TileQ   = 128 // query rows per block: 8 warps x 16 (BF16, head dims 64 and 256), 4 x 32 (head dim 128, F16)
	flashBF16Threads = 256
	flashMT2Threads  = 128
	// flash_attn_bf16_d256's dynamic shared memory: two buffers of 32 key and
	// 32 value rows, (256 + 8) BF16 each.
	flashD256Smem = 2 * 2 * 32 * (256 + 8) * 2
)

// flashAttnBF16CUDA launches the head dim's flash_attn_bf16 kernel (tensor cores,
// FlashAttention-2 tiling; kernels/cuda/src/flash_attn_bf16.cu).
//
//	Inputs[0..2]: q, k, v contiguous BF16 (or F16), (BH, S, D), or (B, S, H, D)
//	              with "seq_major"; k, v may have Sk != S rows (F16)
//	Output:       F32 (F16 for F16 inputs), same layout
//	Attrs:        "scale" float64, "causal" bool, "seq_major" bool, "heads" int
//	              (H, for seq_major), "prior" int (causal at head dim 128, BF16: the
//	              keys cached before the queries' first, Sk = prior + S)
func flashAttnBF16CUDA(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	BH, S, D := q.Dim(0), int32(q.Dim(1)), q.Dim(q.Rank()-1)
	Sk := int32(k.Dim(1)) // key rows: S but for cross attention
	H, seqMajor := int32(1), int32(0)
	if sm, _ := ctx.Attrs["seq_major"].(bool); sm {
		// (B, S, H, D): a block per (query tile, batch-head) as before.
		H, seqMajor = int32(q.Dim(2)), 1
		BH, S = q.Dim(0)*q.Dim(2), int32(q.Dim(1))
	}
	if D != 64 && D != 128 && (D != 256 || q.DType() != dtype.BF16) {
		return fmt.Errorf("cuda flash_attention_bf16: %v head dim %d, want 64, 128 or (BF16) 256", q.DType(), D)
	}
	if !(q.DType() == dtype.BF16 && out.DType() == dtype.F32) && !(q.DType() == dtype.F16 && out.DType() == dtype.F16) {
		return fmt.Errorf("cuda flash_attention_bf16: want BF16 q, k, v with F32 out or F16 with F16, got %v, %v", q.DType(), out.DType())
	}
	if BH > 65535 {
		return fmt.Errorf("cuda flash_attention_bf16: %d batch-heads exceed the grid's y limit", BH)
	}
	scale := float32(ctx.Attrs["scale"].(float64))
	causal := int32(0)
	if ctx.Attrs["causal"].(bool) {
		causal = 1
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	name := fmt.Sprintf("flash_attn_bf16_d%d", D)
	if q.DType() == dtype.F16 {
		name = fmt.Sprintf("flash_attn_f16_d%d_h", D) // F16 in and out
	}
	threads := uint32(flashBF16Threads)
	if q.DType() == dtype.F16 || D == 128 {
		threads = flashMT2Threads // 4 warps x 32 rows
	}
	prior, _ := ctx.Attrs["prior"].(int)
	if prior > 0 {
		if causal == 0 || D != 128 || q.DType() != dtype.BF16 {
			return fmt.Errorf("cuda flash_attention_bf16: cached keys want causal BF16 attention at head dim 128")
		}
		name, causal = "flash_attn_bf16_d128_prior", int32(prior) // its last argument
	}
	hopper := prior == 0 && D == 128 && q.DType() == dtype.BF16 && useFlashHopper(out.Device().Ordinal())
	if hopper {
		name = "flash_attn_hopper_d128" // the same 128 rows and threads a block
	}
	fn, err := GetKernel(name)
	if err != nil {
		return err
	}
	qPtr, kPtr, vPtr, oPtr := q.Storage().CUDAPtr(), k.Storage().CUDAPtr(), v.Storage().CUDAPtr(), out.Storage().CUDAPtr()
	args := []unsafe.Pointer{
		unsafe.Pointer(&qPtr), unsafe.Pointer(&kPtr), unsafe.Pointer(&vPtr), unsafe.Pointer(&oPtr),
		unsafe.Pointer(&S), unsafe.Pointer(&Sk), unsafe.Pointer(&H), unsafe.Pointer(&seqMajor), unsafe.Pointer(&scale), unsafe.Pointer(&causal),
	}
	gridX := uint32((int(S) + flashBF16TileQ - 1) / flashBF16TileQ)
	if gridX == 0 {
		return nil
	}
	smem, attr := uint32(0), (*sync.Once)(nil)
	if hopper {
		smem, attr = flashHopperSmem, &flashHopperAttr
	} else if D == 256 {
		smem, attr = flashD256Smem, &flashD256Attr
	}
	if attr != nil {
		var aerr error
		attr.Do(func() { aerr = fn.SetMaxDynamicSharedMemory(int(smem)) })
		if aerr != nil {
			return aerr
		}
	}
	return cudart.LaunchKernel(fn, gridX, uint32(BH), 1, threads, 1, 1, smem, 0, args)
}

// flashHopperSmem is flash_attn_hopper_d128's dynamic shared memory: 128
// query rows and two buffers of 64 key and 64 value rows, (128 + 8) BF16 each.
const flashHopperSmem = (128 + 2*2*64) * (128 + 8) * 2

var (
	flashHopperAttr, flashD256Attr sync.Once
	flashHopperGPU                 sync.Map // device ordinal -> bool
)

// useFlashHopper reports whether GPU ord runs the head-dim-128 kernel of
// flash_attn_hopper.cu: compute capability 9.0 (H100 / H200), the only one it
// was measured on. LIGHT_FLASH_HOPPER=0 / 1 overrides it (to compare).
func useFlashHopper(ord int) bool {
	if v, ok := flashHopperGPU.Load(ord); ok {
		return v.(bool)
	}
	p, err := cudart.GetDeviceProperties(ord)
	on := err == nil && p.ComputeMajor == 9
	switch os.Getenv("LIGHT_FLASH_HOPPER") {
	case "0":
		on = false
	case "1":
		on = true
	}
	flashHopperGPU.Store(ord, on)
	return on
}
