package cpu

import (
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/simd"
)

func init() {
	registry.Register(registry.Key{Op: "sdpa_fused", Dev: device.KindCPU, DType: dtype.F32}, sdpaFusedKernel)
}

// sdpaFusedRows is the query block one worker scores at a time: its
// (rows, Sk) scores stay in cache from the q·kᵀ tiles through the softmax
// into the probabilities × values tiles.
const sdpaFusedRows = 16

// sdpaFusedKernel is softmax(scale·q·kᵀ + mask)·v without the (BH, Sq, Sk)
// score tensor: query blocks of each head in parallel, every step on the
// block in cache. It gives the bits of nn.SDPA's materialised path on AVX2
// and on NEON (ops.SDPAFusedOK): the scores are MatTB's q_i · k_j, as the
// transposed
// path of matmulF32Fast and TBLanes give them; then the same F32 multiply,
// mask add and softmax (max, simd.ExpSum, divide); the probabilities x
// values is MatTB on vᵀ, which the batched matmul gives for 16 or more
// query rows and TBLanes on v (used here below 16) for fewer.
//
//	Inputs: q (BH, Sq, D), k, v (BH, Sk, D) contiguous; optional mask
//	        (B, NH, Sq, Sk) view (any strides, 0 on broadcast axes)
//	Attrs:  "heads" int (NH), "scale" float32, "mul" bool (false: no scale)
//	Output: (BH, Sq, D)
func sdpaFusedKernel(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	BH, Sq, D, Sk := q.Dim(0), q.Dim(1), q.Dim(2), k.Dim(1)
	NH := ctx.Attrs["heads"].(int)
	scale := ctx.Attrs["scale"].(float32)
	mul := ctx.Attrs["mul"].(bool)
	qS := asSlice[float32](q)[q.Offset():]
	kS := asSlice[float32](k)[k.Offset():]
	vS := asSlice[float32](v)[v.Offset():]
	oS := asSlice[float32](out)[out.Offset():]
	var mS []float32
	var mStr []int
	mOff := 0
	if len(ctx.Inputs) > 3 && ctx.Inputs[3] != nil {
		m := ctx.Inputs[3]
		mS, mStr, mOff = asSlice[float32](m), m.Strides().Slice(), m.Offset()
	}
	// vᵀ per head for the MatTB path (16 or more query rows).
	var vt []float32
	if Sq >= transposeRows {
		bt := getTransposed(BH * Sk * D)
		defer putTransposed(bt)
		vt = *bt
		parallel.For(BH, max(1, 32768/(Sk*D+1)), func(lo, hi int) {
			for b := lo; b < hi; b++ {
				src, dst := vS[b*Sk*D:(b+1)*Sk*D], vt[b*Sk*D:(b+1)*Sk*D]
				for t := range Sk {
					row := src[t*D : (t+1)*D]
					for d, x := range row {
						dst[d*Sk+t] = x
					}
				}
			}
		})
	}
	blocks := (Sq + sdpaFusedRows - 1) / sdpaFusedRows
	work := sdpaFusedRows * Sk * D * 2
	parallel.For(BH*blocks, max(1, 65536/(work+1)), func(lo, hi int) {
		sc := make([]float32, sdpaFusedRows*Sk)
		var lanes []float32
		if vt == nil {
			lanes = make([]float32, 8*D)
		}
		for t := lo; t < hi; t++ {
			b, i0 := t/blocks, (t%blocks)*sdpaFusedRows
			r := min(sdpaFusedRows, Sq-i0)
			qb := qS[(b*Sq+i0)*D:]
			kb := kS[b*Sk*D:]
			for j0 := 0; j0 < Sk; j0 += tileRows {
				j1 := min(j0+tileRows, Sk)
				simd.MatTB(qb, D, kb[j0*D:], D, sc[j0:], Sk, r, j1-j0, D)
			}
			bi, hd := b/NH, b%NH
			for i := range r {
				row := sc[i*Sk : (i+1)*Sk]
				if mul {
					simd.MulScalar(row, scale)
				}
				if mS != nil {
					mo := mOff + bi*mStr[0] + hd*mStr[1] + (i0+i)*mStr[2]
					if s3 := mStr[3]; s3 == 1 {
						simd.AddTo(row, mS[mo:mo+Sk])
					} else {
						for j := range row {
							row[j] += mS[mo+j*s3]
						}
					}
				}
				// A NaN score makes the whole row NaN either way, so the
				// vector max (NaN-blind) leaves the result unchanged.
				sum := simd.ExpSum(row, row, simd.Max(row))
				simd.DivScalar(row, sum)
			}
			ob := oS[(b*Sq+i0)*D:]
			if vt != nil {
				// vᵀ in blocks of 12 rows (12·Sk floats stay in cache while
				// the block's probability rows pass over them).
				vb := vt[b*Sk*D:]
				for j0 := 0; j0 < D; j0 += 12 {
					j1 := min(j0+12, D)
					simd.MatTB(sc, Sk, vb[j0*Sk:], Sk, ob[j0:], D, r, j1-j0, Sk)
				}
			} else {
				for i := range r {
					simd.TBLanes(sc[i*Sk:(i+1)*Sk], vS[b*Sk*D:], D, ob[i*D:(i+1)*D], D, Sk, lanes)
				}
			}
		}
	})
	return nil
}
