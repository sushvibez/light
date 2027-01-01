//go:build darwin && arm64 && !nometal

package metal

import (
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// The Mamba-2 mixer's conv and scan (mamba2.metal), F32 as on the CPU:
// ops.Mamba2 casts a BF16 projection to F32 for every device but CUDA.

func init() {
	registry.Register(key("mamba2_conv", dtype.F32), mamba2ConvF32)
	registry.Register(key("mamba2_scan", dtype.F32), mamba2ScanF32)
}

const (
	m2Seg  = 64  // tokens a conv thread walks
	m2NMax = 128 // M2_NMAX in mamba2.metal: the scan's largest state size
	m2PMax = 256 // the scan's largest head dim (one thread per row)
)

// sameBytes reports whether a and b are views of one buffer at one offset.
func sameBytes(a, b *tensor.Tensor) bool {
	return a.Storage() == b.Storage() && a.Offset() == b.Offset()
}

// allF32 reports whether every tensor is F32 and contiguous.
func allF32(ts ...*tensor.Tensor) bool {
	for _, t := range ts {
		if t == nil || t.DType() != dtype.F32 || !t.IsContiguous() {
			return false
		}
	}
	return true
}

// mamba2ConvF32: ops.Mamba2.Conv.
//
//	Inputs: proj (B,T,W), w (C,K), bias (C,), state (B,C,K-1), final written (may be state)
//	Output: (B,T,C)
//	Attrs:  "off" int, the first conv channel of proj
func mamba2ConvF32(ctx *registry.Context) error {
	const op = "mamba2_conv"
	proj, w, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Output
	if !allF32(append([]*tensor.Tensor{out}, ctx.Inputs...)...) || proj.Rank() != 3 || w.Rank() != 2 || w.Dim(1) < 2 ||
		proj.Dim(1) == 0 { // no tokens: the state only shifts (and out has no buffer to bind)
		return onCPU(op, ctx)
	}
	B, T, W, C, K := proj.Dim(0), proj.Dim(1), proj.Dim(2), w.Dim(0), w.Dim(1)
	off, _ := ctx.Attrs["off"].(int)
	seg := m2Seg
	if sameBytes(ctx.Inputs[3], ctx.Inputs[4]) {
		seg = T // one thread per channel reads the state before it rewrites it
	}
	segs := (T + seg - 1) / seg
	n := B * segs * C
	if err := checkU32(op, n, B*T*W, B*T*C, B*C*K); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	args := make([]metaldev.Arg, 0, 7)
	for _, t := range ctx.Inputs[:5] {
		args = append(args, arg(t))
	}
	args = append(args, arg(out), words(uint32(B), uint32(T), uint32(C), uint32(W), uint32(K), uint32(off), uint32(seg), uint32(segs)))
	return run1D(d, "mamba2", "mamba2_conv", args, n)
}

// mamba2ScanF32: ops.Mamba2.Scan, one threadgroup per (batch, head), for
// state sizes up to 128 and head dims up to 256.
//
//	Inputs: xbc (B,T,C), proj (B,T,W), dtBias, negA, d (H,),
//	        state (B,H,P,N), final (B,H,P,N) written (may be state)
//	Output: (B,T,H*P)
//	Attrs:  "heads", "head_dim", "groups", "state" int
func mamba2ScanF32(ctx *registry.Context) error {
	const op = "mamba2_scan"
	H, _ := ctx.Attrs["heads"].(int)
	P, _ := ctx.Attrs["head_dim"].(int)
	G, _ := ctx.Attrs["groups"].(int)
	N, _ := ctx.Attrs["state"].(int)
	proj, out := ctx.Inputs[1], ctx.Output
	if !allF32(append([]*tensor.Tensor{out}, ctx.Inputs...)...) || proj.Rank() != 3 ||
		H <= 0 || P <= 0 || G <= 0 || N <= 0 || H%G != 0 || N > m2NMax || P > m2PMax || proj.Dim(1) == 0 {
		return onCPU(op, ctx)
	}
	B, T, W := proj.Dim(0), proj.Dim(1), proj.Dim(2)
	C := H*P + 2*G*N
	if err := checkU32(op, B*T*W, B*T*C, B*H*P*N); err != nil {
		return err
	}
	if B*H == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	args := make([]metaldev.Arg, 0, 9)
	for _, t := range ctx.Inputs[:7] {
		args = append(args, arg(t))
	}
	args = append(args, arg(out), words(uint32(T), uint32(H), uint32(P), uint32(G), uint32(N), uint32(W), 0, 0))
	return d.Run("mamba2", source("mamba2"), "mamba2_scan", args, [3]int{B * H, 1, 1}, [3]int{(P + 31) / 32 * 32, 1, 1})
}
