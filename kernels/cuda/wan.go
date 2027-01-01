//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

//go:embed ptx/wan.ptx
var wanPTX []byte

// The Wan DiT's fused block kernels (src/wan.cu) and its F32 attention on
// the projections' (B, S, H, D) layout; ops/wan_fused.go checks shapes and
// makes the inputs contiguous. Keyed by the output dtype (F32 or BF16).
func init() {
	modules = append(modules, &lazyModule{name: "wan", data: wanPTX})
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		for op, fn := range map[string]registry.Kernel{
			"wan_res_ln":    wanResLNCUDA,
			"wan_qk":        wanQKCUDA,
			"wan_bias":      wanBiasCUDA,
			"wan_bias_gelu": wanBiasCUDA,
			"wan_chan_rms":  wanChanRMSCUDA,
		} {
			registry.Register(registry.Key{Op: op, Dev: device.KindCUDA, DType: dt}, fn)
		}
	}
	registry.Register(registry.Key{Op: "wan_attention", Dev: device.KindCUDA, DType: dtype.F32}, wanAttentionCUDA)
	registry.Register(registry.Key{Op: "wan_flash_attention", Dev: device.KindCUDA, DType: dtype.F32}, wanFlashCUDA)
}

// wanFlashSmem is wan_flash_f32's dynamic shared memory: Q and one K / V
// tile of 64 x (128 + 4) floats, P 64 x (64 + 16).
const wanFlashSmem = (2*64*132 + 64*80) * 4

var wanFlashAttr sync.Once

// wanFlashCUDA: wan_flash_f32 on contiguous F32 q (B, Sq, H, 128), k, v
// (B, Sk, H, 128) into out (B, Sq, H, 128).
func wanFlashCUDA(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	B, Sq, H, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	Sk := k.Dim(1)
	if D != 128 || B*H > 65535 {
		return fmt.Errorf("cuda wan_flash_attention: head dim %d (want 128), %d batch-heads", D, B*H)
	}
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("wan_flash_f32")
	if err != nil {
		return err
	}
	if flashSmemFits("wan_flash_attention", wanFlashSmem, out.Device().Ordinal()) != nil {
		// Too little shared memory a block (Turing): sd_flash's 32-key tiles,
		// the same attention on rows H·128 floats apart.
		o3, err := out.Reshape(B, Sq, H*D)
		if err != nil {
			return err
		}
		ld := H * D
		return sdFlashCUDA(&registry.Context{Inputs: []*tensor.Tensor{q, k, v}, Output: o3,
			Attrs: map[string]any{"heads": H, "ldq": ld, "ldk": ld, "ldv": ld}})
	}
	var aerr error
	wanFlashAttr.Do(func() { aerr = fn.SetMaxDynamicSharedMemory(wanFlashSmem) })
	if aerr != nil {
		return aerr
	}
	qp, kp, vp, op := wanPtr(q), wanPtr(k), wanPtr(v), wanPtr(out)
	sq, sk, hh := int32(Sq), int32(Sk), int32(H)
	sl := float32(math.Log2E / math.Sqrt(float64(D)))
	args := []unsafe.Pointer{unsafe.Pointer(&qp), unsafe.Pointer(&kp), unsafe.Pointer(&vp), unsafe.Pointer(&op),
		unsafe.Pointer(&sq), unsafe.Pointer(&sk), unsafe.Pointer(&hh), unsafe.Pointer(&sl)}
	if Sq == 0 || Sk == 0 {
		return nil
	}
	return cudart.LaunchKernel(fn, uint32((Sq+63)/64), uint32(B*H), 1, 256, 1, 1, wanFlashSmem, 0, args)
}

var smemOptin sync.Map // device ordinal -> device.CUDASharedMemOptin

// flashSmemFits is nil when a block of op may use smem bytes of dynamic
// shared memory on the GPU at ord, else an error naming both sizes
// (Turing allows 64 KiB per block: head dim 128 then takes
// sd_flash_f32_d128_k32's smaller tiles).
func flashSmemFits(op string, smem, ord int) error {
	v, ok := smemOptin.Load(ord)
	if !ok {
		n, err := device.CUDASharedMemOptin(ord)
		if err != nil {
			return nil
		}
		v, _ = smemOptin.LoadOrStore(ord, n)
	}
	optin := v.(int)
	if smem <= optin {
		return nil
	}
	return fmt.Errorf("cuda %s: needs %d bytes of shared memory per block; CUDA(%d) allows %d", op, smem, ord, optin)
}

// wanPtr is t's device address at its offset, 0 for a nil (optional) tensor.
func wanPtr(t *tensor.Tensor) uintptr {
	if t == nil {
		return 0
	}
	return t.Storage().CUDAPtr() + uintptr(t.Offset()*t.DType().Size())
}

func wanKernel(out *tensor.Tensor, base string) (*cudart.Function, error) {
	if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
		return nil, err
	}
	switch out.DType() {
	case dtype.F32:
		return GetKernel(base + "_f32")
	case dtype.BF16:
		return GetKernel(base + "_bf16")
	}
	return nil, fmt.Errorf("cuda %s: output %v, want F32 or BF16", base, out.DType())
}

func wanAttr(ctx *registry.Context, k string) int64 {
	v, _ := ctx.Attrs[k].(int)
	return int64(v)
}

func wanF32Attr(ctx *registry.Context, k string) float32 {
	v, _ := ctx.Attrs[k].(float64)
	return float32(v)
}

// wanResLNCUDA: Inputs x, y, bias, gate, w, b, scale, shift, xout (nil
// when unused); Output the norm. Attrs rows, cols, rpb, gate_stride,
// mod_stride, eps.
func wanResLNCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	fn, err := wanKernel(out, "wan_res_ln")
	if err != nil {
		return err
	}
	rows, cols, rpb, ms := wanAttr(ctx, "rows"), int32(wanAttr(ctx, "cols")), wanAttr(ctx, "rpb"), wanAttr(ctx, "mod_stride")
	gs := wanAttr(ctx, "gate_stride")
	eps := wanF32Attr(ctx, "eps")
	x, y, b, g, w, nb, sc, sh, xo, o := wanPtr(in[0]), wanPtr(in[1]), wanPtr(in[2]), wanPtr(in[3]), wanPtr(in[4]),
		wanPtr(in[5]), wanPtr(in[6]), wanPtr(in[7]), wanPtr(in[8]), wanPtr(out)
	args := []unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&b), unsafe.Pointer(&g),
		unsafe.Pointer(&xo), unsafe.Pointer(&w), unsafe.Pointer(&nb), unsafe.Pointer(&sc), unsafe.Pointer(&sh),
		unsafe.Pointer(&gs), unsafe.Pointer(&ms), unsafe.Pointer(&o), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&rpb),
		unsafe.Pointer(&eps)}
	if rows == 0 {
		return nil
	}
	return cudart.LaunchKernel(fn, uint32(rows), 1, 1, 256, 1, 1, 0, 0, args)
}

// wanQKCUDA: Inputs y, bias, gamma, cos, sin; Attrs rows, cols, dh, S, eps.
func wanQKCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	fn, err := wanKernel(out, "wan_qk")
	if err != nil {
		return err
	}
	rows, cols, dh, S := wanAttr(ctx, "rows"), int32(wanAttr(ctx, "cols")), int32(wanAttr(ctx, "dh")), wanAttr(ctx, "S")
	eps := wanF32Attr(ctx, "eps")
	y, b, g, c, s, o := wanPtr(in[0]), wanPtr(in[1]), wanPtr(in[2]), wanPtr(in[3]), wanPtr(in[4]), wanPtr(out)
	args := []unsafe.Pointer{unsafe.Pointer(&y), unsafe.Pointer(&b), unsafe.Pointer(&g), unsafe.Pointer(&c),
		unsafe.Pointer(&s), unsafe.Pointer(&o), unsafe.Pointer(&rows), unsafe.Pointer(&cols), unsafe.Pointer(&dh),
		unsafe.Pointer(&S), unsafe.Pointer(&eps)}
	if rows == 0 {
		return nil
	}
	return cudart.LaunchKernel(fn, uint32(rows), 1, 1, 256, 1, 1, 0, 0, args)
}

// wanBiasCUDA (wan_bias / wan_bias_gelu): Inputs y, bias; Attrs n, cols, gelu.
func wanBiasCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	base := "wan_bias"
	if g, _ := ctx.Attrs["gelu"].(bool); g {
		base = "wan_bias_gelu"
	}
	fn, err := wanKernel(out, base)
	if err != nil {
		return err
	}
	n, cols := wanAttr(ctx, "n"), int32(wanAttr(ctx, "cols"))
	y, b, o := wanPtr(in[0]), wanPtr(in[1]), wanPtr(out)
	args := []unsafe.Pointer{unsafe.Pointer(&y), unsafe.Pointer(&b), unsafe.Pointer(&o), unsafe.Pointer(&n), unsafe.Pointer(&cols)}
	if n == 0 {
		return nil
	}
	return Launch1D(fn, uint64(n+3)/4, args)
}

// wanChanRMSCUDA: Inputs x (N, C, S) F32, gamma (C); Attrs n, c, s, eps,
// silu.
func wanChanRMSCUDA(ctx *registry.Context) error {
	in, out := ctx.Inputs, ctx.Output
	fn, err := wanKernel(out, "wan_chan_rms")
	if err != nil {
		return err
	}
	N, S := wanAttr(ctx, "n"), wanAttr(ctx, "s")
	C := int32(wanAttr(ctx, "c"))
	eps := wanF32Attr(ctx, "eps")
	var silu int32
	if v, _ := ctx.Attrs["silu"].(bool); v {
		silu = 1
	}
	x, g, o := wanPtr(in[0]), wanPtr(in[1]), wanPtr(out)
	args := []unsafe.Pointer{unsafe.Pointer(&x), unsafe.Pointer(&g), unsafe.Pointer(&o), unsafe.Pointer(&S), unsafe.Pointer(&C),
		unsafe.Pointer(&eps), unsafe.Pointer(&silu)}
	if N == 0 || S == 0 {
		return nil
	}
	if N > 65535 {
		return fmt.Errorf("cuda wan_chan_rms: batch %d", N)
	}
	return cudart.LaunchKernel(fn, uint32((S+255)/256), uint32(N), 1, 256, 1, 1, 0, 0, args)
}

// wanAttentionCUDA: softmax(Q Kᵀ/√D) V for contiguous F32 q (B, Sq, H,
// D), k, v (B, Sk, H, D) into out (B, Sq, H, D), on the projections' own
// layout: per batch element and head, the score GEMM reads q / k rows H·D
// apart, an in-place exp(x − row max) keeps the row sums aside, the value
// GEMM writes the head's columns of out directly and the division by the
// sums follows on those (rows, D) results (as AttentionGEMMF32), in query
// chunks of at most attentionGEMMBudget bytes of scores.
func wanAttentionCUDA(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	for _, t := range []*tensor.Tensor{q, k, v, out} {
		if t.DType() != dtype.F32 || t.Rank() != 4 || !t.IsContiguous() {
			return fmt.Errorf("cuda wan_attention: want contiguous F32 (B, S, H, D), got %v %v", t.DType(), t.Shape())
		}
	}
	B, Sq, H, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	Sk := k.Dim(1)
	if !k.Shape().Equal(v.Shape()) || k.Dim(0) != B || k.Dim(2) != H || k.Dim(3) != D || !out.Shape().Equal(q.Shape()) {
		return fmt.Errorf("cuda wan_attention: shapes %v %v %v %v", q.Shape(), k.Shape(), v.Shape(), out.Shape())
	}
	ord := out.Device().Ordinal()
	if err := cudart.SetDevice(ord); err != nil {
		return err
	}
	h, err := cudart.GetBlasHandle(ord)
	if err != nil {
		return err
	}
	expFn, err := GetKernel("attn_exp_rows_f32")
	if err != nil {
		return err
	}
	scaleFn, err := GetKernel("wan_attn_scale_rows")
	if err != nil {
		return err
	}
	// One batch element at a time: cuBLAS picks a 3x slower kernel for the
	// score GEMM batched over two elements (L4, 7800 tokens).
	rows := int(attentionGEMMBudget / (int64(H) * int64(Sk) * 4))
	rows = max(1, min(rows, Sq))
	scores, err := tensor.Empty(dtype.F32, []int{H, rows, Sk}, out.Device())
	if err != nil {
		return err
	}
	sums, err := tensor.Empty(dtype.F32, []int{H * rows}, out.Device())
	if err != nil {
		return err
	}
	sp, sump := scores.Storage().CUDAPtr(), sums.Storage().CUDAPtr()
	ld := H * D
	scale := float32(1 / math.Sqrt(float64(D)))
	for b := range B {
		qp, kp, vp := wanPtr(q)+uintptr(b*Sq*ld*4), wanPtr(k)+uintptr(b*Sk*ld*4), wanPtr(v)+uintptr(b*Sk*ld*4)
		op := wanPtr(out) + uintptr(b*Sq*ld*4)
		for off := 0; off < Sq; off += rows {
			m := min(rows, Sq-off)
			// scores[h] (m, Sk) = scale · Q[off:off+m, h] · K[:, h]ᵀ, one GEMM per head
			for hh := range H {
				if err := cudart.SgemmStridedBatched(h, m, Sk, D,
					cudart.BatchedOperand{Ptr: qp + uintptr((off*ld+hh*D)*4), LD: ld, Stride: Sq * ld},
					cudart.BatchedOperand{Ptr: kp + uintptr(hh*D*4), LD: ld, Stride: Sk * ld, Trans: true},
					sp+uintptr(hh*m*Sk*4), m*Sk, scale, 1); err != nil {
					return err
				}
			}
			n, cols := uint64(H*m), uint64(Sk)
			args := []unsafe.Pointer{unsafe.Pointer(&sp), unsafe.Pointer(&sump), unsafe.Pointer(&n), unsafe.Pointer(&cols)}
			if err := cudart.LaunchKernel(expFn, uint32(n), 1, 1, 256, 1, 1, 256*4, 0, args); err != nil {
				return err
			}
			// out[off:off+m, h] (m, D) = e[h] · V[:, h]
			for hh := range H {
				if err := cudart.SgemmStridedBatchedLD(h, m, D, Sk,
					cudart.BatchedOperand{Ptr: sp + uintptr(hh*m*Sk*4), LD: Sk, Stride: m * Sk},
					cudart.BatchedOperand{Ptr: vp + uintptr(hh*D*4), LD: ld, Stride: Sk * ld},
					op+uintptr((off*ld+hh*D)*4), ld, Sq*ld, 1, 1); err != nil {
					return err
				}
			}
			bb, mm, hs, dd, sq, of := int64(1), int64(m), int32(H), int32(D), int64(Sq), int64(off)
			sargs := []unsafe.Pointer{unsafe.Pointer(&op), unsafe.Pointer(&sump), unsafe.Pointer(&bb), unsafe.Pointer(&mm),
				unsafe.Pointer(&hs), unsafe.Pointer(&dd), unsafe.Pointer(&sq), unsafe.Pointer(&of)}
			if err := Launch1D(scaleFn, uint64(H*m*D), sargs); err != nil {
				return err
			}
		}
	}
	// The scratch must outlive the queued GEMMs that read it (its storage is
	// freed when the tensors are collected).
	runtime.KeepAlive(scores)
	runtime.KeepAlive(sums)
	return nil
}
