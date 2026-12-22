package cpu

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/simd"
	"github.com/sushvibez/light/tensor"
)

func init() {
	registry.Register(registry.Key{Op: "geglu", Dev: device.KindCPU, DType: dtype.F32}, gegluCPU)
	registry.Register(registry.Key{Op: "geglu", Dev: device.KindCPU, DType: dtype.BF16}, gegluCPU)
	registry.Register(registry.Key{Op: "fp8_block_gemv", Dev: device.KindCPU, DType: dtype.F32}, matmulW8CPU)
	registry.Register(registry.Key{Op: "fp8_block_gemv", Dev: device.KindCPU, DType: dtype.BF16}, fp8BlockGEMVBF16CPU)
	for dt := range ggufDecoders {
		registry.Register(registry.Key{Op: "moe_gemm_q", Dev: device.KindCPU, DType: dt}, moeGemmQCPU)
	}
	registry.Register(registry.Key{Op: "adamw_update", Dev: device.KindCPU, DType: dtype.F32}, adamwUpdateCPU)
}

// gegluCPU is ops.GeGLU on the CPU: x (..., 2C) contiguous → (..., C) =
// hidden · GELU(gate) with the exact (erf) GELU, as diffusers' GEGLU and
// the composed path (GeluErf then Mul) compute it: the same values bit for
// bit, in one pass and without the two half-size temporaries. BF16 rounds
// GELU(gate) to BF16 before the product, as the composed BF16 ops do.
// (The CUDA kernel uses the tanh approximation.)
func gegluCPU(ctx *registry.Context) error {
	a, out := ctx.Inputs[0], ctx.Output
	twoC := a.Dim(-1)
	if twoC%2 != 0 || out.Dim(-1) != twoC/2 || !a.IsContiguous() {
		return fmt.Errorf("cpu geglu: input %v, output %v", a.Shape(), out.Shape())
	}
	C := twoC / 2
	rows := a.NumElements() / twoC
	switch a.DType() {
	case dtype.F32:
		xs := asSlice[float32](a)[a.Offset():]
		os := asSlice[float32](out)
		parallel.For(rows, max(1, parallel.Grain/(C+1)), func(lo, hi int) {
			for r := lo; r < hi; r++ {
				h, g, o := xs[r*twoC:r*twoC+C], xs[r*twoC+C:(r+1)*twoC], os[r*C:(r+1)*C]
				simd.GELUErf(o, g)
				for i := range o {
					o[i] = h[i] * o[i]
				}
			}
		})
	case dtype.BF16:
		xs := asSlice[uint16](a)[a.Offset():]
		os := asSlice[uint16](out)
		parallel.For(rows, max(1, parallel.Grain/(C+1)), func(lo, hi int) {
			for r := lo; r < hi; r++ {
				for i := range C {
					h := dtype.BFloat16(xs[r*twoC+i]).ToF32()
					g := dtype.BFloat16(xs[r*twoC+C+i]).ToF32()
					ge := dtype.BFloat16(dtype.BF16FromF32(simd.GELUErf1(g))).ToF32()
					os[r*C+i] = uint16(dtype.BF16FromF32(h * ge))
				}
			}
		})
	default:
		return fmt.Errorf("cpu geglu: dtype %v", a.DType())
	}
	return nil
}

// fp8BlockGEMVBF16CPU is ops.MatMulF8Block's small-M kernel for BF16
// activations on the CPU: x is widened to F32, multiplied by the FP8 weight
// widened row by row as matmul_w8 does (F32 accumulation, no BF16 copy of
// the weight), and the result rounded to BF16, as the CUDA GEMV does. F32
// activations use matmul_w8 itself.
func fp8BlockGEMVBF16CPU(ctx *registry.Context) error {
	x, w, s, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	M, K, N := x.Dim(0), x.Dim(1), w.Dim(0)
	xs := asSlice[uint16](x)[x.Offset():]
	xf := make([]float32, M*K)
	for i := range xf {
		xf[i] = dtype.BFloat16(xs[i]).ToF32()
	}
	xt, err := tensor.New(xf, []int{M, K}, device.CPU())
	if err != nil {
		return err
	}
	yt, err := tensor.Zeros(dtype.F32, []int{M, N}, device.CPU())
	if err != nil {
		return err
	}
	if err := matmulW8CPU(&registry.Context{Inputs: []*tensor.Tensor{xt, w, s}, Output: yt, Attrs: ctx.Attrs}); err != nil {
		return err
	}
	ys, os := asSlice[float32](yt), asSlice[uint16](out)
	for i, v := range ys {
		os[i] = uint16(dtype.BF16FromF32(v))
	}
	return nil
}

// moeGemmQCPU is ops.MoEGemmQ on the CPU: moe_gemm's contract (see
// moeGemmKernel) with GGUF-quantized expert weights (E, N, K). Each needed
// weight row is decoded once per expert, with matmul_q's decoders (the
// values quant.Dequantize forms), and dotted with every routed row of that
// expert: the same F32 results as dequantizing the whole stack and running
// moe_gemm, without the (E, N, K) F32 copy.
func moeGemmQCPU(ctx *registry.Context) error {
	in, w, pairs, experts, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Output
	dec, ok := ggufDecoders[w.DType()]
	if !ok {
		return fmt.Errorf("cpu moe_gemm_q: no decoder for %v", w.DType())
	}
	if in.DType() != dtype.F32 || !w.IsContiguous() {
		return fmt.Errorf("cpu moe_gemm_q: input %v, weight contiguous %v", in.DType(), w.IsContiguous())
	}
	var topkW []float32
	if len(ctx.Inputs) > 6 && ctx.Inputs[6] != nil {
		topkW = asSlice[float32](ctx.Inputs[6])
	}
	topk := ctx.Attrs["topk"].(int)
	rowPerPair := ctx.Attrs["row_per_pair"].(bool)
	N, K := w.Dim(1), w.Dim(2)
	raw := w.Storage().CPUBytes()[w.DType().ByteSize(w.Offset()):]
	rowBytes := w.DType().ByteSize(K)
	xs := asSlice[float32](in)[in.Offset():]
	os := asSlice[float32](out)
	pairS, expS := asSlice[int64](pairs), asSlice[int64](experts)
	sizeM := out.Dim(0)
	// Runs of equal experts (the pairs are sorted by expert).
	type run struct{ e, lo, hi int }
	var runs []run
	for i := 0; i < len(expS); {
		j := i
		for j < len(expS) && expS[j] == expS[i] {
			j++
		}
		runs = append(runs, run{int(expS[i]), i, j})
		i = j
	}
	_, fast := ggufAVX2[w.DType()]
	fast = fast && decodeAVX2
	parallel.For(len(runs)*N, max(1, 4096/(K+1)), func(lo, hi int) {
		bp := rowBuf(K)
		defer rowBufs.Put(bp)
		row := *bp
		var ds [2048]float32
		for idx := lo; idx < hi; idx++ {
			rn, n := runs[idx/N], idx%N
			r := raw[(rn.e*N+n)*rowBytes:]
			if !(fast && K/32 <= len(ds) && decodeRowAVX2(w.DType(), r, K, row, ds[:])) {
				for b := 0; b < K/dec.elems; b++ {
					dec.decode(r[b*dec.bytes:], row[b*dec.elems:])
				}
			}
			for i := rn.lo; i < rn.hi; i++ {
				p := int(pairS[i])
				if p < 0 || p >= sizeM {
					continue
				}
				xr := p
				if !rowPerPair {
					xr = p / topk
				}
				acc := simd.Dot(xs[xr*K:(xr+1)*K], row)
				if topkW != nil {
					acc *= topkW[p]
				}
				os[p*N+n] = acc
			}
		}
	})
	return nil
}

// adamwUpdateCPU is ops.AdamWUpdate on the CPU: training.AdamW's fused CPU
// step (each float32 operation rounded in order, no fused multiply-add).
func adamwUpdateCPU(ctx *registry.Context) error {
	g, m, v, p := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	h := ctx.Attrs["h"].([10]float32)
	b1, b2, omb1, omb2, bc1, bc2, eps, lr, decay := h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]
	wd := h[9] != 0
	ps, gs, ms, vs := asSlice[float32](p), asSlice[float32](g), asSlice[float32](m), asSlice[float32](v)
	parallel.For(p.NumElements(), parallel.Grain, func(lo, hi int) {
		for j := lo; j < hi; j++ {
			gj := gs[j]
			mj := float32(ms[j]*b1) + float32(gj*omb1)
			vj := float32(vs[j]*b2) + float32(float32(gj*gj)*omb2)
			ms[j], vs[j] = mj, vj
			den := float32(math.Sqrt(float64(vj/bc2))) + eps
			step := (mj / bc1) / den
			pj := ps[j]
			if wd {
				pj = float32(pj * decay)
			}
			ps[j] = pj - float32(step*lr)
		}
	})
	return nil
}
