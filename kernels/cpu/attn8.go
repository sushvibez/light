package cpu

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/registry"
)

// The CPU side of ops.FlashAttention8SeqMajorInPlace: the arithmetic of
// kernels/cuda/src/attn8.cu and attn8.cuh in F32, in the same order where
// it decides a rounding (k's sums, the scales and codes, the online
// softmax's tiles of 64 keys, E4M3 sums per tile), so tests can hold the
// GPU to it and run models with it. It leaves q, k and v as they are.
func init() {
	registry.Register(registry.Key{Op: "flash_attention_8", Dev: device.KindCPU, DType: dtype.BF16}, attn8CPU)
}

const (
	attn8Chunk = 1024 // ops.Attn8Chunk
	attn8Tile  = 64
)

func attn8CPU(ctx *registry.Context) error {
	q, k, v, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	B, S, H, D := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	if D != 128 {
		return fmt.Errorf("cpu flash_attention_8: head dim %d, want 128", D)
	}
	fp8 := false
	switch pv, _ := ctx.Attrs["pv"].(string); pv {
	case "fp8":
		fp8 = true
	case "f16", "":
	default:
		return fmt.Errorf("cpu flash_attention_8: pv %q", pv)
	}
	qv, kv, vv := asSlice[uint16](q), asSlice[uint16](k), asSlice[uint16](v)
	o := asSlice[float32](out)
	sl2 := float32(ctx.Attrs["scale"].(float64) * math.Log2E)
	bf := func(x uint16) float32 { return dtype.BFloat16(x).ToF32() }
	idx := func(b, s, h int) int { return ((b*S+s)*H + h) * 128 }
	vmax, ps := float32(1), float32(1)
	if fp8 {
		vmax, ps = 448, 448
	}
	parallel.For(B*H, 1, func(lo, hi int) {
		qc, kc := make([]int8, S*128), make([]int8, S*128)
		qs, ks := make([]float32, S), make([]float32, S)
		vq := make([]float32, S*128)
		sc, p := make([]float32, attn8Tile), make([]float32, attn8Tile)
		var acc, tmp [128]float32
		for bh := lo; bh < hi; bh++ {
			b, h := bh/H, bh%H
			// attn8_stats, attn8_stats_final
			var sum, amax, kmean, vs [128]float32
			for s0 := 0; s0 < S; s0 += attn8Chunk {
				var ps, pm [128]float32
				for s := s0; s < min(S, s0+attn8Chunk); s++ {
					i := idx(b, s, h)
					for c := range 128 {
						ps[c] += bf(kv[i+c])
						pm[c] = max(pm[c], abs32(bf(vv[i+c])))
					}
				}
				for c := range 128 {
					sum[c] += ps[c]
					amax[c] = max(amax[c], pm[c])
				}
			}
			for c := range 128 {
				kmean[c] = sum[c] / float32(S)
				vs[c] = amax[c] / vmax
			}
			// attn8_quant
			quant := func(x []uint16, i int, mean *[128]float32, codes []int8) float32 {
				var f [128]float32
				a := float32(0)
				for c := range 128 {
					f[c] = bf(x[i+c])
					if mean != nil {
						f[c] -= mean[c]
					}
					a = max(a, abs32(f[c]))
				}
				inv := float32(0)
				if a > 0 {
					inv = 127 / a
				}
				for c := range 128 {
					codes[c] = int8(max(-127, min(127, math.RoundToEven(float64(f[c]*inv)))))
				}
				return a / 127
			}
			for s := range S {
				i := idx(b, s, h)
				qs[s] = quant(qv, i, nil, qc[s*128:])
				ks[s] = quant(kv, i, &kmean, kc[s*128:])
				for c := range 128 {
					y := float32(0)
					if vs[c] > 0 {
						y = bf(vv[i+c]) * (1 / vs[c])
					}
					if fp8 {
						y = dtype.Float8(e4m3Signed(y)).ToF32()
					} else {
						y = dtype.HalfFromF32(y).ToF32()
					}
					vq[s*128+c] = y
				}
			}
			// attn8.cuh's a8_body, a query row at a time.
			for r := range S {
				qsl := qs[r] * sl2
				m, l := float32(math.Inf(-1)), float32(0)
				acc = [128]float32{}
				qr := qc[r*128 : r*128+128]
				for k0 := 0; k0 < S; k0 += attn8Tile {
					n := min(attn8Tile, S-k0)
					mx := float32(math.Inf(-1))
					for j := range n {
						kr := kc[(k0+j)*128 : (k0+j)*128+128]
						dot := int32(0)
						for c := range 128 {
							dot += int32(qr[c]) * int32(kr[c])
						}
						sc[j] = float32(dot) * ks[k0+j] * qsl
						mx = max(mx, sc[j])
					}
					nm := max(m, mx)
					al := float32(math.Exp2(float64(m - nm)))
					m = nm
					rs := float32(0)
					for j := range n {
						p[j] = float32(math.Exp2(float64(sc[j] - nm)))
						rs += p[j]
					}
					l = l*al + rs
					for c := range acc {
						acc[c] *= al
					}
					tmp = [128]float32{}
					for j := range n {
						var pj float32
						if fp8 {
							pj = dtype.Float8(e4m3Code(p[j] * ps)).ToF32()
						} else {
							pj = dtype.HalfFromF32(p[j]).ToF32()
						}
						if pj == 0 {
							continue
						}
						row := vq[(k0+j)*128 : (k0+j)*128+128]
						for c := range tmp {
							tmp[c] += pj * row[c]
						}
					}
					for c := range acc {
						acc[c] += tmp[c]
					}
				}
				inv := float32(0)
				if l > 0 {
					inv = 1 / (l * ps)
				}
				or := o[idx(b, r, h) : idx(b, r, h)+128]
				for c := range or {
					or[c] = acc[c] * inv * vs[c]
				}
			}
		}
	})
	return nil
}
