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
	"github.com/sushvibez/light/tensor"
)

//go:embed ptx/sd.ptx
var sdPTX []byte

// The SD UNet's kernels (src/sd.cu); ops/sd_fused.go checks shapes and
// strides.
func init() {
	modules = append(modules, &lazyModule{name: "sd", data: sdPTX})
	registry.Register(registry.Key{Op: "sd_flash_attention", Dev: device.KindCUDA, DType: dtype.F32}, sdFlashCUDA)
}

// sdFlashSmem is sd_flash_f32_d<D>'s dynamic shared memory for key tiles of
// bk: Q 64 x (DP + 4) floats (DP = D rounded up to 16), one K / V tile bk x
// (DP + 4), P 64 x (bk + 16). bk is 64, or 32 in sd_flash_f32_d128_k32.
func sdFlashSmem(D, bk int) int {
	dp := (D + 15) / 16 * 16
	return ((64+bk)*(dp+4) + 64*(bk+16)) * 4
}

// sdFlashKernel is the sd_flash kernel for head dim D on GPU ord and its
// dynamic shared memory: at head dim 128, where 64-key tiles take 86 KiB,
// the 32-key one if the GPU allows less (Turing: 64 KiB).
func sdFlashKernel(D, ord int) (string, int) {
	name, smem := fmt.Sprintf("sd_flash_f32_d%d", D), sdFlashSmem(D, 64)
	if D == 128 && flashSmemFits("sd_flash_attention", smem, ord) != nil {
		name, smem = "sd_flash_f32_d128_k32", sdFlashSmem(D, 32)
	}
	return name, smem
}

var sdFlashAttr sync.Map // kernel names whose shared-memory limit is raised

// sdFlashCUDA: Inputs q (B, Sq, ·), k, v (B, Sk, ·) F32 with unit column
// stride, rows Attrs ldq / ldk / ldv floats apart (head h at columns
// h·D..); Output (B, Sq, H·D) contiguous. Attrs heads.
func sdFlashCUDA(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	H, _ := ctx.Attrs["heads"].(int)
	B, Sq, Sk := q.Dim(0), q.Dim(1), k.Dim(1)
	D := out.Dim(2) / H
	switch D {
	case 40, 64, 80, 128:
	default:
		return fmt.Errorf("cuda sd_flash_attention: head dim %d (want 40, 64, 80 or 128)", D)
	}
	if B*H > 65535 {
		return fmt.Errorf("cuda sd_flash_attention: %d batch-heads", B*H)
	}
	if Sq == 0 || Sk == 0 {
		return nil
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	name, smem := sdFlashKernel(D, out.Device().Ordinal())
	fn, err := GetKernel(name)
	if err != nil {
		return err
	}
	if smem > 48<<10 {
		if _, ok := sdFlashAttr.Load(name); !ok {
			if err := flashSmemFits("sd_flash_attention", smem, out.Device().Ordinal()); err != nil {
				return err
			}
			if err := fn.SetMaxDynamicSharedMemory(smem); err != nil {
				return err
			}
			sdFlashAttr.Store(name, true)
		}
	}
	qp, kp, vp, op := wanPtr(q), wanPtr(k), wanPtr(v), wanPtr(out)
	sq, sk, hh := int32(Sq), int32(Sk), int32(H)
	ldq, ldk, ldv := wanAttr(ctx, "ldq"), wanAttr(ctx, "ldk"), wanAttr(ctx, "ldv")
	sl := float32(math.Log2E / math.Sqrt(float64(D)))
	args := []unsafe.Pointer{unsafe.Pointer(&qp), unsafe.Pointer(&kp), unsafe.Pointer(&vp), unsafe.Pointer(&op),
		unsafe.Pointer(&sq), unsafe.Pointer(&sk), unsafe.Pointer(&hh),
		unsafe.Pointer(&ldq), unsafe.Pointer(&ldk), unsafe.Pointer(&ldv), unsafe.Pointer(&sl)}
	return cudart.LaunchKernel(fn, uint32((Sq+63)/64), uint32(B*H), 1, 256, 1, 1, uint32(smem), 0, args)
}

func init() {
	for op, fn := range map[string]registry.Kernel{
		"sd_group_norm": sdGroupNormCUDA,
		"sd_bias_res":   sdBiasResCUDA,
		"sd_bias_relu":  sdBiasReluCUDA,
		"sd_tok_res":    sdTokResCUDA,
		"sd_res_ln":     sdResLNCUDA,
		"sd_geglu":      sdGeGLUCUDA,
	} {
		registry.Register(registry.Key{Op: op, Dev: device.KindCUDA, DType: dtype.F32}, fn)
	}
}

// sdType is an operand type in a kernel's name (nil: F32).
func sdType(t *tensor.Tensor) string {
	if t != nil {
		switch t.DType() {
		case dtype.BF16:
			return "b16"
		case dtype.F16:
			return "h16"
		}
	}
	return "f32"
}

// sdName is the kernel op for operands of types a and b: "op_f32" for F32
// alone, else "op_a_b".
func sdName(op, a, b string) string {
	if a == "f32" && b == "f32" {
		return op + "_f32"
	}
	return op + "_" + a + "_" + b
}

func sdLaunch(name string, ord int, grid [3]uint32, block [3]uint32, args ...any) error {
	if err := cudart.SetDevice(ord); err != nil {
		return err
	}
	fn, err := GetKernel(name)
	if err != nil {
		return err
	}
	ps := make([]unsafe.Pointer, len(args))
	for i, a := range args {
		switch v := a.(type) {
		case uintptr:
			ps[i] = unsafe.Pointer(&v)
		case int32:
			ps[i] = unsafe.Pointer(&v)
		case int64:
			ps[i] = unsafe.Pointer(&v)
		case float32:
			ps[i] = unsafe.Pointer(&v)
		default:
			return fmt.Errorf("cuda %s: argument %d of type %T", name, i, a)
		}
	}
	return cudart.LaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, 0, ps)
}

// sdGroupNormCUDA: Inputs x (N, C, H, W), cb (N, C) or nil, gamma, beta (C),
// part (N·G·split·2) and stats (N·G·2) scratch; Output (N, C, H, W) or, with
// Attrs transposed, (N, H·W, C). Attrs groups, split, eps, silu.
func sdGroupNormCUDA(ctx *registry.Context) error {
	x, cb, gamma, beta, part, stats, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], ctx.Inputs[5], ctx.Output
	N, C, HW := x.Dim(0), x.Dim(1), x.Dim(2)*x.Dim(3)
	G, split := ctx.Attrs["groups"].(int), ctx.Attrs["split"].(int)
	eps := float32(ctx.Attrs["eps"].(float64))
	silu := int32(0)
	if ctx.Attrs["silu"].(bool) {
		silu = 1
	}
	ord := out.Device().Ordinal()
	xp, cbp, pp, sp := wanPtr(x), wanPtr(cb), wanPtr(part), wanPtr(stats)
	NG := N * G
	if err := sdLaunch("sd_gn_stats_"+sdType(x), ord, [3]uint32{uint32(NG), uint32(split), 1}, [3]uint32{256, 1, 1},
		xp, cbp, pp, int32(C), int32(G), int32(HW), int32(split)); err != nil {
		return err
	}
	if err := sdLaunch("sd_gn_finalize_"+sdType(x), ord, [3]uint32{uint32((NG + 127) / 128), 1, 1}, [3]uint32{128, 1, 1},
		xp, cbp, pp, sp, int32(NG), int32(C), int32(G), int32(HW), int32(split), eps); err != nil {
		return err
	}
	gp, bp, op := wanPtr(gamma), wanPtr(beta), wanPtr(out)
	if t, _ := ctx.Attrs["transposed"].(bool); t {
		return sdLaunch(sdName("sd_gn_apply_t", sdType(x), sdType(out)), ord, [3]uint32{uint32((HW + 31) / 32), uint32((C + 31) / 32), uint32(N)}, [3]uint32{32, 8, 1},
			xp, cbp, sp, gp, bp, op, int32(C), int32(G), int32(HW), silu)
	}
	total4 := int64(N * C * HW / 4)
	return sdLaunch(sdName("sd_gn_apply", sdType(x), sdType(out)), ord, [3]uint32{uint32((total4 + 255) / 256), 1, 1}, [3]uint32{256, 1, 1},
		xp, cbp, sp, gp, bp, op, total4, int32(C), int32(G), int32(HW), silu)
}

// sdBiasResCUDA: Inputs a (N, C, H, W), b1, b2 (C) or nil, res (as a) or
// nil; Output (as a).
func sdBiasResCUDA(ctx *registry.Context) error {
	a, out := ctx.Inputs[0], ctx.Output
	N, C, HW := a.Dim(0), a.Dim(1), a.Dim(2)*a.Dim(3)
	total4 := int64(N * C * HW / 4)
	return sdLaunch(sdName("sd_bias_res", sdType(a), sdType(ctx.Inputs[3])), out.Device().Ordinal(), [3]uint32{uint32((total4 + 255) / 256), 1, 1}, [3]uint32{256, 1, 1},
		wanPtr(a), wanPtr(ctx.Inputs[1]), wanPtr(ctx.Inputs[2]), wanPtr(ctx.Inputs[3]), wanPtr(out), total4, int32(C), int32(HW))
}

// sdBiasReluCUDA: Inputs a (N, C, H, W), b (C) or nil, res (as a) or nil;
// Output (as a).
func sdBiasReluCUDA(ctx *registry.Context) error {
	a, out := ctx.Inputs[0], ctx.Output
	N, C, HW := a.Dim(0), a.Dim(1), a.Dim(2)*a.Dim(3)
	total4 := int64(N * C * HW / 4)
	return sdLaunch("sd_bias_relu_"+sdType(a), out.Device().Ordinal(), [3]uint32{uint32((total4 + 255) / 256), 1, 1}, [3]uint32{256, 1, 1},
		wanPtr(a), wanPtr(ctx.Inputs[1]), wanPtr(ctx.Inputs[2]), wanPtr(out), total4, int32(C), int32(HW))
}

// sdTokResCUDA: Inputs h (N, H·W, C), bias (C) or nil, res (N, C, H, W);
// Output (N, C, H, W).
func sdTokResCUDA(ctx *registry.Context) error {
	h, out := ctx.Inputs[0], ctx.Output
	N, C, HW := out.Dim(0), out.Dim(1), out.Dim(2)*out.Dim(3)
	return sdLaunch("sd_tok_res_"+sdType(h), out.Device().Ordinal(), [3]uint32{uint32((HW + 31) / 32), uint32((C + 31) / 32), uint32(N)}, [3]uint32{32, 8, 1},
		wanPtr(h), wanPtr(ctx.Inputs[1]), wanPtr(ctx.Inputs[2]), wanPtr(out), int32(C), int32(HW))
}

// sdResLNCUDA: Inputs x (rows, C), h, hb (C), w, b (C), xo (rows, C), y
// (rows, C), each but x optional; Attrs eps.
func sdResLNCUDA(ctx *registry.Context) error {
	in := ctx.Inputs
	x := in[0]
	C := x.Dim(x.Rank() - 1)
	rows := x.NumElements() / C
	t := in[1]
	if t == nil {
		t = x
	}
	return sdLaunch(sdName("sd_res_ln", sdType(x), sdType(t)), x.Device().Ordinal(), [3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1},
		wanPtr(x), wanPtr(in[1]), wanPtr(in[2]), wanPtr(in[3]), wanPtr(in[4]), wanPtr(in[5]), wanPtr(in[6]),
		int32(rows), int32(C), float32(ctx.Attrs["eps"].(float64)))
}

// sdGeGLUCUDA: Inputs y (rows, 2I), bias (2I); Output (rows, I).
func sdGeGLUCUDA(ctx *registry.Context) error {
	y, out := ctx.Inputs[0], ctx.Output
	I := out.Dim(out.Rank() - 1)
	rows := int64(out.NumElements() / I)
	n := rows * int64(I/4)
	return sdLaunch("sd_geglu_"+sdType(y), out.Device().Ordinal(), [3]uint32{uint32((n + 255) / 256), 1, 1}, [3]uint32{256, 1, 1},
		wanPtr(y), wanPtr(ctx.Inputs[1]), wanPtr(out), rows, int32(I))
}
