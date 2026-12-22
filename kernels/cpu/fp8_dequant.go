package cpu

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		registry.Register(registry.Key{Op: "fp8_block_dequant", Dev: device.KindCPU, DType: dt}, fp8BlockDequantCPU)
	}
}

// f8Table is every F8E4M3 byte widened to F32.
var f8Table = func() (t [256]float32) {
	for i := range t {
		t[i] = dtype.Float8(i).ToF32()
	}
	return
}()

// fp8BlockDequantCPU is ops.DequantizeF8Block in one parallel pass:
// out[r, c] = f32(w[r, c]) · scale[r/bR, c/bC], rounded once to the output
// dtype — bit for bit the cast → multiply → cast sequence.
//
//	Inputs: w (R, C) F8E4M3 contiguous, scale (R/bR, C/bC) F32 contiguous
//	Output: (R, C) F32 or BF16
//	Attrs:  "block_r", "block_c" int
func fp8BlockDequantCPU(ctx *registry.Context) error {
	w, s, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	bR, _ := ctx.Attrs["block_r"].(int)
	bC, _ := ctx.Attrs["block_c"].(int)
	R, C := w.Dim(0), w.Dim(1)
	if bR <= 0 || bC <= 0 || R%bR != 0 || C%bC != 0 {
		return fmt.Errorf("cpu fp8_block_dequant: (%d, %d) not a multiple of block (%d, %d)", R, C, bR, bC)
	}
	gc := C / bC
	ws := w.Storage().CPUBytes()[w.Offset():]
	ss := asSlice[float32](s)[s.Offset():]
	bf16 := out.DType() == dtype.BF16
	var o32 []float32
	var o16 []uint16
	if bf16 {
		o16 = asSlice[uint16](out)
	} else {
		o32 = asSlice[float32](out)
	}
	parallel.For(R, 16, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			srow := ss[(r/bR)*gc : (r/bR)*gc+gc]
			wrow := ws[r*C : r*C+C]
			for g, sc := range srow {
				for c := g * bC; c < g*bC+bC; c++ {
					v := f8Table[wrow[c]] * sc
					if bf16 {
						o16[r*C+c] = uint16(dtype.BF16FromF32(v))
					} else {
						o32[r*C+c] = v
					}
				}
			}
		}
	})
	return nil
}

func init() {
	registry.Register(registry.Key{Op: "matmul_w8", Dev: device.KindCPU, DType: dtype.F8E4M3}, matmulW8CPU)
}

// matmulW8CPU is ops.MatMulF8W's kernel on the CPU: F32 x (M, K) times an
// F8E4M3 weight (N, K) with an F32 block scale (N/bR, K/bC), F32 out. Each
// weight row is widened through f8Table times its blocks' scales into a
// per-worker buffer and multiplied with rowsTimesX's register tiles: the
// widened values equal DequantizeF8Block's F32 output bit for bit (one
// F32 product each), with no weight-sized copy.
//
//	Inputs: x (M, K) F32, w (N, K) F8E4M3, scale F32, all contiguous
//	Attrs:  "block_r", "block_c" int
func matmulW8CPU(ctx *registry.Context) error {
	x, w, s, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	bR, _ := ctx.Attrs["block_r"].(int)
	bC, _ := ctx.Attrs["block_c"].(int)
	M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
	if bR <= 0 || bC <= 0 || N%bR != 0 || K%bC != 0 {
		return fmt.Errorf("cpu matmul_w8: (%d, %d) not a multiple of block (%d, %d)", N, K, bR, bC)
	}
	gc := K / bC
	ws := w.Storage().RawCPUBytes()[w.Offset():]
	ss := asSlice[float32](s)[s.Offset():]
	xs := asSlice[float32](x)[x.Offset():]
	rowsTimesX(xs, asSlice[float32](out), M, K, N, func(n int, dst []float32) {
		srow := ss[(n/bR)*gc : (n/bR)*gc+gc]
		wrow := ws[n*K : n*K+K]
		for g, sc := range srow {
			f8Row(wrow[g*bC:g*bC+bC], dst[g*bC:g*bC+bC], sc)
		}
	})
	return nil
}

// F8Row widens F8E4M3 codes into dst (len(codes) values) times sc, as
// the FP8 matmul does (see f8Row), for host-side gathers of FP8 tables.
func F8Row(codes []byte, dst []float32, sc float32) { f8Row(codes, dst, sc) }

// f8Row widens codes to dst · sc (sc == 1 skips the multiply, which is
// exact anyway). With F16C the codes go through F16 (f8RowF16C): the same
// F32 products, except that the NaN codes 0x7F / 0xFF come out finite
// (no checkpoint stores them).
func f8Row(codes []byte, dst []float32, sc float32) {
	dst = dst[:len(codes)]
	if n8 := len(codes) &^ 7; n8 > 0 && decodeF16C && decodeAVX2 && !math.IsInf(float64(sc*256), 0) {
		f8RowF16C(&codes[0], &dst[0], n8, sc*256)
		codes, dst = codes[n8:], dst[n8:]
		if len(codes) == 0 {
			return
		}
	}
	if sc == 1 {
		for i, c := range codes {
			dst[i] = f8Table[c]
		}
		return
	}
	for i, c := range codes {
		dst[i] = f8Table[c] * sc
	}
}
