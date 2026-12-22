package models

import (
	"fmt"
	"os"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Parler-TTS's decoder step (one frame) on CUDA with fused kernels, at F32
// as the rest: ops.RowLinearF32 folds each residual and LayerNorm into the
// linear after it (and the GELU into fc1), attention reads the KV buffers in
// place with ops.DecodeAttention, its position on the device. 11 launches a
// layer, into buffers the utterance's steps reuse: small tensors return to
// the allocator only at a collection, which a step's few host bytes rarely
// trigger. LIGHT_PARLER_UNFUSED=1 keeps the general path, which also runs
// the prompt.

// parlerBufs are fusedStep's buffers. Each kernel reads what the one before
// it wrote, in order on one stream, so one set serves every layer.
type parlerBufs struct {
	x       *tensor.Tensor    // (1, 1, D) the step's input
	h       [2]*tensor.Tensor // (1, D) the residual stream, alternating
	q, k, v *tensor.Tensor    // (1, NH, 1, HD)
	a       *tensor.Tensor    // (1, NH, 1, HD) attention output
	o       *tensor.Tensor    // (1, D) the residual to add next
	g       *tensor.Tensor    // (1, FFN)
	lg      *tensor.Tensor    // (1, NCB·V)
	part    *tensor.Tensor    // attention partials, grown with the KV capacity
}

// fusedStepOK reports whether fusedStep runs this model.
func (m *Parler) fusedStepOK() bool {
	d := m.Cfg.Decoder
	return os.Getenv("LIGHT_PARLER_UNFUSED") != "1" && ops.RowLinearF32OK(m.dev, d.HiddenSize) && ops.RowLinearF32OK(m.dev, d.FFNDim) &&
		ops.CanIncrementI64(m.dev)
}

func (m *Parler) newBufs() (*parlerBufs, error) {
	d := m.Cfg.Decoder
	D, NH := d.HiddenSize, d.NumHeads
	b := &parlerBufs{}
	var err error
	for _, t := range []struct {
		dst   **tensor.Tensor
		shape []int
	}{
		{&b.x, []int{1, 1, D}}, {&b.h[0], []int{1, D}}, {&b.h[1], []int{1, D}},
		{&b.q, []int{1, NH, 1, D / NH}}, {&b.k, []int{1, NH, 1, D / NH}}, {&b.v, []int{1, NH, 1, D / NH}}, {&b.a, []int{1, NH, 1, D / NH}},
		{&b.o, []int{1, D}}, {&b.g, []int{1, d.FFNDim}}, {&b.lg, []int{1, d.NumCodebooks * d.VocabSize}},
	} {
		if err == nil {
			*t.dst, err = tensor.Empty(dtype.F32, t.shape, m.dev)
		}
	}
	return b, err
}

func rowLN(n *nn.LayerNorm) *ops.RowLN { return &ops.RowLN{Gamma: n.Gamma, Beta: n.Beta, Eps: n.Eps} }

// fusedStep is forward and logits for one frame x (1, 1, D) after the
// prompt.
func (m *Parler) fusedStep(st *parlerState, x *tensor.Tensor) ([][]float32, error) {
	b := st.buf
	pos, err := st.kv.position(m.dev)
	if err != nil {
		return nil, err
	}
	// linear runs h = x + res, y_i = ln(h)·w_i into outs, and moves x on to h.
	var res *tensor.Tensor
	flip := 0
	linear := func(outs []*tensor.Tensor, ln *nn.LayerNorm, gelu bool, ws ...*tensor.Tensor) ([]*tensor.Tensor, error) {
		h, ys, err := ops.RowLinearF32Into(b.h[flip], outs, x, res, rowLN(ln), ws, gelu)
		if err != nil {
			return nil, err
		}
		if res != nil {
			flip ^= 1
		}
		x, res = h, nil
		return ys, nil
	}
	// out is the projection y = in·w that the next linear adds to x.
	out := func(in *tensor.Tensor, l *nn.Linear) error {
		_, y, err := ops.RowLinearF32Into(nil, []*tensor.Tensor{b.o}, in, nil, nil, []*tensor.Tensor{l.W}, false)
		if err == nil {
			res = y[0]
		}
		return err
	}
	attend := func(q, k, v, pos *tensor.Tensor) (*tensor.Tensor, error) {
		if n := ops.DecodeAttentionScratch(b.q, k.Dim(2)); b.part == nil || b.part.NumElements() < n {
			if b.part, err = tensor.Empty(dtype.F32, []int{n}, m.dev); err != nil {
				return nil, err
			}
		}
		return ops.DecodeAttentionInto(b.a, b.part, q, k, v, pos, m.scale, 0)
	}
	for i, l := range m.layers {
		ys, err := linear([]*tensor.Tensor{b.q, b.k, b.v}, l.selfLN, false, l.sq.W, l.sk.W, l.sv.W)
		if err != nil {
			return nil, fmt.Errorf("parler: layer %d: %w", i, err)
		}
		kBuf, vBuf, prior, err := st.kv.ensureBuf(i, b.k, 1)
		if err != nil {
			return nil, err
		}
		if err := ops.KVAppend(kBuf, vBuf, ys[1], ys[2], pos); err != nil {
			return nil, err
		}
		if err := st.kv.setView(i, prior+1); err != nil {
			return nil, err
		}
		a, err := attend(ys[0], kBuf, vBuf, pos)
		if err != nil {
			return nil, fmt.Errorf("parler: layer %d self attention: %w", i, err)
		}
		if err := out(a, l.so); err != nil {
			return nil, err
		}
		if ys, err = linear([]*tensor.Tensor{b.q}, l.crossLN, false, l.cq.W); err != nil {
			return nil, err
		}
		if a, err = attend(ys[0], st.crossK4[i], st.crossV4[i], st.crossLast); err != nil {
			return nil, fmt.Errorf("parler: layer %d cross attention: %w", i, err)
		}
		if err := out(a, l.co); err != nil {
			return nil, err
		}
		if ys, err = linear([]*tensor.Tensor{b.g}, l.finalLN, true, l.fc1.W); err != nil {
			return nil, err
		}
		if err := out(ys[0], l.fc2); err != nil {
			return nil, err
		}
	}
	lg, err := linear([]*tensor.Tensor{b.lg}, m.norm, false, m.heads.W)
	if err != nil {
		return nil, err
	}
	if err := st.kv.advance(1); err != nil {
		return nil, err
	}
	st.pos++
	return m.splitLogits(lg[0])
}
