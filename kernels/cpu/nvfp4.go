package cpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

func init() {
	for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
		registry.Register(registry.Key{Op: "moe_gemm_nvfp4", Dev: device.KindCPU, DType: dt}, moeGemmNVFP4CPU)
	}
}

// nvfp4Values is the E2M1 code table (sign in bit 3).
var nvfp4Values = [16]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}

// nvfp4Scales is every E4M3 byte's value.
var nvfp4Scales = func() (t [256]float32) {
	for i := range t {
		t[i] = dtype.Float8(i).ToF32()
	}
	return
}()

// moeGemmNVFP4CPU is ops.MoEGemmNVFP4 on the CPU. Inputs: x (rows, K) F32 or
// BF16, codes U8 (E, N, K/2), scales F8E4M3 (E, N, K/16), row scales F32 (E,
// N), sorted pairs and their experts (I64, M), three I32 scratch tensors the
// CUDA kernel uses, then the routing weights (F32, M) or none. Each output is
// a row's 16-value blocks, each block's products summed and then scaled, the
// row scale applied last, in F32.
func moeGemmNVFP4CPU(ctx *registry.Context) error {
	x, codes, scales, global, pairs, experts, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], ctx.Inputs[5], ctx.Output
	var topkW []float32
	if len(ctx.Inputs) > 9 && ctx.Inputs[9] != nil {
		topkW = asSlice[float32](ctx.Inputs[9])
	}
	topk := ctx.Attrs["topk"].(int)
	rowPerPair := ctx.Attrs["row_per_pair"].(bool)
	N, K := codes.Dim(1), 2*codes.Dim(2)
	cs, ss, gs := asSlice[uint8](codes), asSlice[uint8](scales), asSlice[float32](global)
	pairS, expS := asSlice[int64](pairs), asSlice[int64](experts)
	sizeM := out.Dim(0)
	rows := x.Dim(0)
	xf := make([]float32, rows*K)
	if x.DType() == dtype.BF16 {
		for i, v := range asSlice[uint16](x)[:rows*K] {
			xf[i] = dtype.BFloat16(v).ToF32()
		}
	} else {
		copy(xf, asSlice[float32](x))
	}
	store := f32Writer(out)
	parallel.For(len(pairS)*N, max(1, 8192/(K+1)), func(lo, hi int) {
		for idx := lo; idx < hi; idx++ {
			i, n := idx/N, idx%N
			p := int(pairS[i])
			if p < 0 || p >= sizeM {
				continue
			}
			r := p
			if !rowPerPair {
				r = p / topk
			}
			e := int(expS[i])
			row := e*N + n
			xr := xf[r*K : (r+1)*K]
			c := cs[row*K/2 : (row+1)*K/2]
			s := ss[row*K/16 : (row+1)*K/16]
			var acc float32
			for b := range K / 16 {
				var part float32
				xb, cb := xr[16*b:16*b+16], c[8*b:8*b+8]
				for j, v := range cb {
					part += nvfp4Values[v&15]*xb[2*j] + nvfp4Values[v>>4]*xb[2*j+1]
				}
				acc += part * nvfp4Scales[s[b]]
			}
			acc *= gs[row]
			if topkW != nil {
				acc *= topkW[p]
			}
			store(p*N+n, acc)
		}
	})
	return nil
}
