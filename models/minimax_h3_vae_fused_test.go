package models

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The fused ViT decoder block (vitBlockFused, CUDA) gives vitBlock's
// unfused output bit for bit, at a small width and at the released one
// (32 heads of 64, a 2048 x 8192 MLP, a 7 x 16 x 16 latent tile and its
// 5 extra tokens), over three blocks in a row.
func TestMiniMaxH3VAEFusedBlock(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("needs CUDA")
	}
	if !ops.H3VAEFusedOn(dev) {
		t.Fatal("the fused decoder kernels are not registered on CUDA")
	}
	for _, c := range []struct{ heads, mult, f, h, w int }{{4, 4, 2, 4, 6}, {32, 4, 7, 16, 16}} {
		t.Run(fmt.Sprintf("%dx64 f%dh%dw%d", c.heads, c.f, c.h, c.w), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(3, uint64(c.heads)))
			cfg := MiniMaxH3VAEConfig{DecHeads: c.heads, DecHeadDim: 64, DecFFNMult: c.mult, DecRopeTheta: 100,
				DecRopeDimRatio: 0.75, DecNormEps: 1e-5, ClipLength: 17, TemporalDown: []int{1, 2, 2}, SpatialDown: []int{2, 2, 2, 2}}
			v := &MiniMaxH3VAE{Cfg: cfg}
			if v.ones, err = tensor.Ones(dtype.F32, []int{64}, dev); err != nil {
				t.Fatal(err)
			}
			D := c.heads * 64
			rnd := func(scale float32, dims ...int) *tensor.Tensor {
				n := 1
				for _, d := range dims {
					n *= d
				}
				x := make([]float32, n)
				for i := range x {
					x[i] = float32(rng.NormFloat64()) * scale
				}
				t0, err := tensor.New(x, dims, dev)
				if err != nil {
					t.Fatal(err)
				}
				return t0
			}
			lin := func(in, out int) *nn.Linear {
				l, err := nn.NewLinearPlaceholder(in, out, true, dev)
				if err != nil {
					t.Fatal(err)
				}
				w, err := ops.Cast(rnd(0.03, out, in), dtype.BF16)
				if err != nil {
					t.Fatal(err)
				}
				if err := l.SetWeight(w); err != nil {
					t.Fatal(err)
				}
				l.B, l.Mixed16 = rnd(0.5, out), true
				return l
			}
			var blocks []*h3ViTBlock
			for range 3 {
				blocks = append(blocks, &h3ViTBlock{Norm1: rnd(1, D), Norm2: rnd(1, D), Q: lin(D, D), K: lin(D, D), V: lin(D, D),
					Out: lin(D, D), Up: lin(D, D*c.mult), Gate: lin(D, D*c.mult), Down: lin(D*c.mult, D),
					Scale1: rnd(0.3, D), Scale2: rnd(0.3, D)})
			}
			cos, sin, err := v.vitRoPE(c.f, c.h, c.w, 5, dev)
			if err != nil {
				t.Fatal(err)
			}
			x0 := rnd(1, c.f*c.h*c.w+5, D)
			if !v.vitFusedOK(blocks[0], x0) {
				t.Fatal("vitFusedOK: false")
			}
			run := func(fused string) [][]byte {
				t.Setenv("LIGHT_H3VAE_FUSED", fused)
				x, outs := x0, [][]byte(nil)
				for i, b := range blocks {
					if x, err = v.vitBlock(b, x, cos, sin); err != nil {
						t.Fatalf("block %d: %v", i, err)
					}
					c, err := x.To(device.CPU())
					if err != nil {
						t.Fatal(err)
					}
					outs = append(outs, bytes.Clone(c.Storage().CPUBytes()[:4*c.NumElements()]))
				}
				return outs
			}
			want, got := run("0"), run("1")
			for i := range want {
				if !bytes.Equal(got[i], want[i]) {
					a, b := f32s(want[i]), f32s(got[i])
					var md float32
					nd := 0
					for j := range a {
						if a[j] != b[j] {
							nd++
							md = max(md, abs32(a[j]-b[j]))
						}
					}
					t.Errorf("block %d: %d of %d values differ from the unfused block's (max %.3g)", i, nd, len(a), md)
				}
			}
		})
	}
}

func f32s(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		u := uint32(b[4*i]) | uint32(b[4*i+1])<<8 | uint32(b[4*i+2])<<16 | uint32(b[4*i+3])<<24
		out[i] = math.Float32frombits(u)
	}
	return out
}
