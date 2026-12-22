package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// F8Weight is a block-scaled F8E4M3 matrix as MatMulF8W takes it: W (N, K)
// codes, Scale (N / BlockR, K / BlockC) F32.
type F8Weight struct {
	W, Scale       *tensor.Tensor
	BlockR, BlockC int
}

// MoEF8 runs a routed gated-MLP expert block whose experts are block-scaled
// FP8 (fine-grained FP8 MoE checkpoints): x (T, H) F32 or BF16, per expert
// gateUp[e] (2I, H) — gate rows then up rows — and down[e] (H, I), the
// routing from the model's router, and act for the gate. Each expert the
// routing uses multiplies the rows routed to it through MatMulF8W (the codes
// are widened inside the matmul on the CPU and WebGPU, by the fused GEMV
// for decode on CUDA); nothing is expanded whole or kept widened. The
// weighted pairs are summed per token in routing order (MoECombine).
// Returns (T, H) at x's dtype.
func MoEF8(x *tensor.Tensor, gateUp, down []F8Weight, route *MoERouting, topk int,
	act func(*tensor.Tensor) (*tensor.Tensor, error), mixed16 bool) (*tensor.Tensor, error) {
	if x.Rank() != 2 || len(gateUp) == 0 || len(gateUp) != len(down) {
		return nil, fmt.Errorf("ops.MoEF8: x %v, %d gate-up / %d down experts", x.Shape(), len(gateUp), len(down))
	}
	T, H := x.Dim(0), x.Dim(1)
	ids, err := route.TopKIDs.To(device.CPU())
	if err == nil {
		ids, err = ids.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	ws, err := route.Weights.To(device.CPU())
	if err == nil {
		ws, err = ws.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	idv, wv := tensor.MustSlice[int64](ids), tensor.MustSlice[float32](ws)
	if len(idv) != T*topk || len(wv) != len(idv) {
		return nil, fmt.Errorf("ops.MoEF8: routing has %d / %d pairs, want %d", len(idv), len(wv), T*topk)
	}
	rows := map[int64][]int{} // expert → pair indices t·topk + j
	var used []int64
	for i, e := range idv {
		if e < 0 || int(e) >= len(gateUp) {
			return nil, fmt.Errorf("ops.MoEF8: expert %d out of range", e)
		}
		if _, ok := rows[e]; !ok {
			used = append(used, e)
		}
		rows[e] = append(rows[e], i)
	}
	dev := x.Device()
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	outs := make([]*tensor.Tensor, 0, len(used))
	inv := make([]int64, len(idv)) // pair → its row in the concatenated outputs
	r0 := 0
	for _, e := range used {
		gu, dn := gateUp[e], down[e]
		if gu.W == nil || dn.W == nil || gu.W.Dim(1) != H || dn.W.Dim(0) != H || gu.W.Dim(0) != 2*dn.W.Dim(1) {
			return nil, fmt.Errorf("ops.MoEF8: expert %d shapes gate-up %v, down %v for hidden %d", e, f8MoEShape(gu.W), f8MoEShape(dn.W), H)
		}
		I := dn.W.Dim(1)
		r := rows[e]
		tok := make([]int64, len(r))
		wt := make([]float32, len(r))
		for j, i := range r {
			tok[j], wt[j] = int64(i/topk), wv[i]
			inv[i] = int64(r0 + j)
		}
		r0 += len(r)
		ti, err := tensor.New(tok, []int{len(tok)}, dev)
		if err != nil {
			return nil, err
		}
		xs, err := IndexSelect(xc, ti) // (R, H)
		if err != nil {
			return nil, err
		}
		h, err := MatMulF8W(xs, gu.W, gu.Scale, gu.BlockR, gu.BlockC, mixed16) // (R, 2I)
		if err != nil {
			return nil, fmt.Errorf("ops.MoEF8: expert %d gate-up: %w", e, err)
		}
		g, err := h.Narrow(1, 0, I)
		if err == nil {
			g, err = g.Contiguous()
		}
		if err == nil {
			g, err = act(g)
		}
		if err != nil {
			return nil, err
		}
		u, err := h.Narrow(1, I, I)
		if err != nil {
			return nil, err
		}
		if h, err = Mul(g, u); err != nil { // (R, I)
			return nil, err
		}
		y, err := MatMulF8W(h, dn.W, dn.Scale, dn.BlockR, dn.BlockC, mixed16) // (R, H)
		if err != nil {
			return nil, fmt.Errorf("ops.MoEF8: expert %d down: %w", e, err)
		}
		wT, err := tensor.New(wt, []int{len(wt), 1}, dev)
		if err == nil && y.DType() != dtype.F32 {
			wT, err = Cast(wT, y.DType())
		}
		if err == nil {
			y, err = Mul(y, wT)
		}
		if err != nil {
			return nil, err
		}
		outs = append(outs, y)
	}
	cat := outs[0]
	if len(outs) > 1 {
		if cat, err = Concat(outs, 0); err != nil {
			return nil, err
		}
	}
	it, err := tensor.New(inv, []int{len(inv)}, dev)
	if err != nil {
		return nil, err
	}
	pair, err := IndexSelect(cat, it) // (T·topk, H) in pair order
	if err != nil {
		return nil, err
	}
	return MoECombine(pair, topk)
}

func f8MoEShape(t *tensor.Tensor) any {
	if t == nil {
		return nil
	}
	return t.Shape()
}
