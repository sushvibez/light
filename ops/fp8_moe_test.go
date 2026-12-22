package ops

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// TestMoEF8MatchesDequantized: the routed FP8 expert block equals an F64
// SwiGLU over the dequantized experts (block 16, a prefill and a decode
// routing, an expert used by no token), on every device present.
func TestMoEF8MatchesDequantized(t *testing.T) {
	const E, H, I, blk, topk = 4, 48, 32, 16, 2
	rng := rand.New(rand.NewPCG(8, 4))
	type mat struct {
		codes []byte
		scale []float32
		val   []float64 // dequantized
		n, k  int
	}
	mk := func(n, k int) mat {
		m := mat{codes: make([]byte, n*k), scale: make([]float32, (n/blk)*(k/blk)), val: make([]float64, n*k), n: n, k: k}
		for i := range m.scale {
			m.scale[i] = (0.5 + rng.Float32()) / 400
		}
		for r := range n {
			for c := range k {
				b := byte(rng.IntN(256))
				if b&0x7F == 0x7F {
					b ^= 1
				}
				m.codes[r*k+c] = b
				m.val[r*k+c] = float64(dtype.Float8(b).ToF32() * m.scale[(r/blk)*(k/blk)+c/blk])
			}
		}
		return m
	}
	gu, dn := make([]mat, E), make([]mat, E)
	for e := range E {
		gu[e], dn[e] = mk(2*I, H), mk(H, I)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	for _, T := range []int{5, 1} {
		x := make([]float32, T*H)
		for i := range x {
			x[i] = rng.Float32()*2 - 1
		}
		ids := make([]int64, T*topk)
		ws := make([]float32, T*topk)
		for tk := range T {
			a := int64(rng.IntN(E - 1)) // expert E-1 is never routed
			ids[tk*topk], ids[tk*topk+1] = a, (a+1+int64(rng.IntN(E-2)))%(E-1)
			w := rng.Float32()
			ws[tk*topk], ws[tk*topk+1] = w, 1-w
		}
		want := make([]float64, T*H)
		for tk := range T {
			for j := range topk {
				e := ids[tk*topk+j]
				h := make([]float64, I)
				for i := range I {
					var g, u float64
					for c := range H {
						g += gu[e].val[i*H+c] * float64(x[tk*H+c])
						u += gu[e].val[(I+i)*H+c] * float64(x[tk*H+c])
					}
					h[i] = g / (1 + math.Exp(-g)) * u
				}
				for o := range H {
					var y float64
					for i := range I {
						y += dn[e].val[o*I+i] * h[i]
					}
					want[tk*H+o] += float64(ws[tk*topk+j]) * y
				}
			}
		}
		var scale float64
		for _, v := range want {
			scale = max(scale, math.Abs(v))
		}
		for _, dev := range devs {
			f8 := func(m mat) F8Weight {
				w, err := tensor.FromBytes(m.codes, dtype.F8E4M3, []int{m.n, m.k}, dev)
				if err != nil {
					t.Fatal(err)
				}
				s, err := tensor.New(m.scale, []int{m.n / blk, m.k / blk}, dev)
				if err != nil {
					t.Fatal(err)
				}
				return F8Weight{W: w, Scale: s, BlockR: blk, BlockC: blk}
			}
			gw, dw := make([]F8Weight, E), make([]F8Weight, E)
			for e := range E {
				gw[e], dw[e] = f8(gu[e]), f8(dn[e])
			}
			xt, _ := tensor.New(x, []int{T, H}, dev)
			idT, _ := tensor.New(ids, []int{T, topk}, dev)
			wT, _ := tensor.New(ws, []int{T * topk}, dev)
			y, err := MoEF8(xt, gw, dw, &MoERouting{TopKIDs: idT, Weights: wT}, topk, SiLU, false)
			if err != nil {
				t.Fatalf("%v T=%d: %v", dev, T, err)
			}
			yc, _ := y.To(device.CPU())
			got := tensor.MustSlice[float32](yc)
			var worst float64
			for i, v := range want {
				worst = max(worst, math.Abs(float64(got[i])-v))
			}
			if worst > 1e-5*max(scale, 1e-3) {
				t.Errorf("%v T=%d: max |Δ| %.3g (max |y| %.3g)", dev, T, worst, scale)
			}
		}
	}
}
