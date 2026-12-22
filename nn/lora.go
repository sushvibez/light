package nn

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Merge returns one adapter equal to a + b: the ranks concatenate and each
// side's scale folds into its B rows, so several LoRAs on one layer cost
// one side path.
func (a *LoRA) Merge(b *LoRA) (*LoRA, error) {
	if a.AT.Dim(0) != b.AT.Dim(0) || a.BT.Dim(1) != b.BT.Dim(1) {
		return nil, fmt.Errorf("nn.LoRA.Merge: adapters (%d → %d) and (%d → %d)", a.AT.Dim(0), a.BT.Dim(1), b.AT.Dim(0), b.BT.Dim(1))
	}
	at, err := ops.Concat([]*tensor.Tensor{a.AT, b.AT}, 1)
	if err != nil {
		return nil, err
	}
	ba, err := ops.Affine(a.BT, a.Scale, 0)
	if err != nil {
		return nil, err
	}
	bb, err := ops.Affine(b.BT, b.Scale, 0)
	if err != nil {
		return nil, err
	}
	bt, err := ops.Concat([]*tensor.Tensor{ba, bb}, 0)
	if err != nil {
		return nil, err
	}
	return &LoRA{AT: at, BT: bt, Scale: 1}, nil
}

// AddLoRA installs ad on l, merging with an adapter already there (16-bit
// ones are kept apart: folding the scales would round them again).
func (l *Linear) AddLoRA(ad *LoRA) error {
	if l.LoRA == nil {
		l.LoRA = ad
		return nil
	}
	if l.LoRA.A16 != nil || ad.A16 != nil {
		last := l.LoRA
		for last.Next != nil {
			last = last.Next
		}
		last.Next = ad
		return nil
	}
	m, err := l.LoRA.Merge(ad)
	if err != nil {
		return err
	}
	l.LoRA = m
	return nil
}

// NewLoRA16 builds the adapter with BF16 factors A (r, in) and B (out, r),
// half of NewLoRA's memory, for layers whose weight is 16- or 8-bit
// storage. On CUDA its two products run as BF16 GEMMs with F32
// accumulation, the (x Aᵀ) between them rounded to BF16, as a 16-bit
// diffusers or ComfyUI run computes an adapter; elsewhere the factors are
// widened and the products are F32.
func NewLoRA16(a, b *tensor.Tensor, scale float64, dev device.Device) (*LoRA, error) {
	if a.Rank() != 2 || b.Rank() != 2 || a.Dim(0) != b.Dim(1) {
		return nil, fmt.Errorf("nn.NewLoRA16: A %v, B %v: want (r, in) and (out, r)", a.Shape(), b.Shape())
	}
	l := &LoRA{Scale: scale}
	for _, t := range []struct {
		src *tensor.Tensor
		dst **tensor.Tensor
	}{{a, &l.A16}, {b, &l.B16}} {
		c, err := ops.Cast(t.src, dtype.BF16)
		if err == nil {
			*t.dst, err = c.To(dev)
		}
		if err != nil {
			return nil, err
		}
	}
	return l, nil
}

// AddLoRAOutput is y + the side path for x (rows or any leading shape,
// with y the base product of x at the matching shape); y itself when l has
// no adapter. For callers that run l's GEMM themselves.
func (l *Linear) AddLoRAOutput(x, y *tensor.Tensor) (*tensor.Tensor, error) {
	if l.LoRA == nil {
		return y, nil
	}
	return l.LoRA.add(x, y)
}

func (a *LoRA) features() (in, out int) {
	if a.A16 != nil {
		return a.A16.Dim(1), a.B16.Dim(0)
	}
	return a.AT.Dim(0), a.BT.Dim(1)
}

// product is x Aᵀ Bᵀ in F32, for x (rows, in).
func (a *LoRA) product(x *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	if a.A16 != nil && device.IsCUDA(x.Device()) {
		for _, w := range []*tensor.Tensor{a.A16, a.B16} {
			if x.DType() != dtype.BF16 {
				if x, err = ops.Cast(x, dtype.BF16); err != nil {
					return nil, err
				}
			}
			wT, err := w.Transpose(0, 1)
			if err != nil {
				return nil, err
			}
			if x, err = ops.MatMulMixedF32Out(x, wT); err != nil {
				return nil, err
			}
		}
		return x, nil
	}
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			return nil, err
		}
	}
	if a.A16 != nil {
		if x, err = ops.MatMulW16(x, a.A16); err != nil {
			return nil, err
		}
		return ops.MatMulW16(x, a.B16)
	}
	if x, err = ops.MatMul(x, a.AT); err != nil {
		return nil, err
	}
	return ops.MatMul(x, a.BT)
}
