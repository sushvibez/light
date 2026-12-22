package nn

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Live LoRAs: adapters kept as side branches next to the layers they adapt,
// never folded into the base weight or into each other, each scaled by a
// LoRAMix shared by every branch of one adapter. Changing a mix between
// calls costs nothing (no re-merge, no new tensors), so several style
// LoRAs can be switched or cross-faded frame by frame; a mix of 0 skips
// the adapter's branches entirely. MergeLoRAs folds the current mix into
// the weights when the mix is final and speed matters more.

// LoRAMix is an adapter's live weight (diffusers' set_adapters weight): the
// branch adds Scale · W · (x Aᵀ) Bᵀ. One LoRAMix is shared by every layer
// the adapter touches; set W between calls.
type LoRAMix struct {
	Name string
	W    float64
}

// scale is the adapter's effective scale with its live mix.
func (a *LoRA) scale() float64 {
	if a.Mix != nil {
		return a.Scale * a.Mix.W
	}
	return a.Scale
}

// AttachLoRA appends ad to l's adapters as its own side branch (unlike
// AddLoRA, which merges F32 adapters into one and folds their scales).
// Give ad a Mix to make its weight live.
func (l *Linear) AttachLoRA(ad *LoRA) {
	if l.LoRA == nil {
		l.LoRA = ad
		return
	}
	last := l.LoRA
	for last.Next != nil {
		last = last.Next
	}
	last.Next = ad
}

// DetachLoRA removes the adapters whose live weight is mix.
func (l *Linear) DetachLoRA(mix *LoRAMix) {
	var head, tail *LoRA
	for a := l.LoRA; a != nil; {
		next := a.Next
		if a.Mix != mix {
			a.Next = nil
			if head == nil {
				head = a
			} else {
				tail.Next = a
			}
			tail = a
		}
		a = next
	}
	l.LoRA = head
}

// MergeLoRAs folds every adapter on l, at its current scale and mix, into
// W (W += Σ scale · B A, summed in F32 and rounded once to W's dtype) and
// removes them. Only plain float weights merge (quantized ones keep their
// side branches: an error).
func (l *Linear) MergeLoRAs() error {
	if l.LoRA == nil {
		return nil
	}
	if l.W == nil || l.W4 != nil || l.W.DType().IsQuantized() || l.W.DType() == dtype.F8E4M3 {
		return fmt.Errorf("nn.Linear.MergeLoRAs: weight %v cannot take a merged adapter", l.W.DType())
	}
	delta, err := loraDelta(l.LoRA, l.W.Device())
	if err != nil {
		return err
	}
	w, err := mergeDelta(l.W, delta, l.W.Shape().Dims())
	if err != nil {
		return err
	}
	l.W, l.LoRA = w, nil
	return nil
}

// loraDelta is Σ scale · B A (out, in) in F32 on dev over a's chain.
func loraDelta(a *LoRA, dev device.Device) (*tensor.Tensor, error) {
	var sum *tensor.Tensor
	for ; a != nil; a = a.Next {
		s := a.scale()
		if s == 0 {
			continue
		}
		var at, bt *tensor.Tensor // (in, r), (r, out)
		var err error
		if a.A16 != nil {
			if at, err = f32T(a.A16); err == nil {
				bt, err = f32T(a.B16)
			}
		} else {
			at, bt = a.AT, a.BT
		}
		if err != nil {
			return nil, err
		}
		if at, err = at.To(dev); err != nil {
			return nil, err
		}
		if bt, err = bt.To(dev); err != nil {
			return nil, err
		}
		d, err := ops.MatMul(at, bt) // (in, out) = (B A)ᵀ
		if err != nil {
			return nil, err
		}
		if d, err = d.Transpose(0, 1); err == nil {
			d, err = d.Contiguous()
		}
		if err == nil {
			d, err = ops.Affine(d, s, 0)
		}
		if err != nil {
			return nil, err
		}
		if sum == nil {
			sum = d
		} else if sum, err = ops.Add(sum, d); err != nil {
			return nil, err
		}
	}
	return sum, nil
}

// f32T is t (r, in) or (out, r) as F32, transposed and contiguous.
func f32T(t *tensor.Tensor) (*tensor.Tensor, error) {
	c, err := ops.Cast(t, dtype.F32)
	if err != nil {
		return nil, err
	}
	if c, err = c.Transpose(0, 1); err != nil {
		return nil, err
	}
	return c.Contiguous()
}

// mergeDelta is w + delta (delta F32, reshaped to dims), at w's dtype.
func mergeDelta(w, delta *tensor.Tensor, dims []int) (*tensor.Tensor, error) {
	if delta == nil {
		return w, nil
	}
	d, err := delta.Reshape(dims...)
	if err != nil {
		return nil, err
	}
	w32 := w
	if w.DType() != dtype.F32 {
		if w32, err = ops.Cast(w, dtype.F32); err != nil {
			return nil, err
		}
	}
	sum, err := ops.Add(w32, d)
	if err != nil {
		return nil, err
	}
	if w.DType() != dtype.F32 {
		return ops.Cast(sum, w.DType())
	}
	return sum, nil
}

// ConvLoRA is a LoRA on a Conv2d, as kohya / PEFT build it: a down
// convolution with the base layer's kernel, stride and padding, Down (r,
// in, kH, kW), then a 1 x 1 up convolution, Up (out, r, 1, 1); y +=
// Scale · Mix.W · up(down(x)). Both factors are held at F32 and the branch
// runs in F32 (added to the base output at its dtype). Next is a further
// adapter on the same layer.
type ConvLoRA struct {
	Down, Up *tensor.Tensor
	Scale    float64
	Mix      *LoRAMix
	Next     *ConvLoRA
}

// NewConvLoRA builds a conv adapter from down (r, in, kH, kW) and up (out,
// r) or (out, r, 1, 1), any float dtype, on dev.
func NewConvLoRA(down, up *tensor.Tensor, scale float64, dev device.Device) (*ConvLoRA, error) {
	if down.Rank() != 4 || (up.Rank() != 2 && up.Rank() != 4) || up.Dim(1) != down.Dim(0) ||
		(up.Rank() == 4 && (up.Dim(2) != 1 || up.Dim(3) != 1)) {
		return nil, fmt.Errorf("nn.NewConvLoRA: down %v, up %v: want (r, in, kH, kW) and (out, r, 1, 1)", down.Shape(), up.Shape())
	}
	prep := func(t *tensor.Tensor, dims ...int) (*tensor.Tensor, error) {
		var err error
		if t.DType() != dtype.F32 {
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		if t, err = t.Contiguous(); err != nil {
			return nil, err
		}
		if t, err = t.Reshape(dims...); err != nil {
			return nil, err
		}
		return t.To(dev)
	}
	d, err := prep(down, down.Shape().Dims()...)
	if err != nil {
		return nil, err
	}
	u, err := prep(up, up.Dim(0), up.Dim(1), 1, 1)
	if err != nil {
		return nil, err
	}
	return &ConvLoRA{Down: d, Up: u, Scale: scale}, nil
}

func (a *ConvLoRA) scale() float64 {
	if a.Mix != nil {
		return a.Scale * a.Mix.W
	}
	return a.Scale
}

// AttachLoRA appends ad to c's adapters as its own side branch.
func (c *Conv2d) AttachLoRA(ad *ConvLoRA) error {
	if ad.Down.Dim(1) != c.cin || ad.Down.Dim(2) != c.kH || ad.Down.Dim(3) != c.kW || ad.Up.Dim(0) != c.cout {
		return fmt.Errorf("nn.Conv2d.AttachLoRA: adapter down %v, up %v for a %d → %d %dx%d convolution",
			ad.Down.Shape(), ad.Up.Shape(), c.cin, c.cout, c.kH, c.kW)
	}
	if c.LoRA == nil {
		c.LoRA = ad
		return nil
	}
	last := c.LoRA
	for last.Next != nil {
		last = last.Next
	}
	last.Next = ad
	return nil
}

// DetachLoRA removes the adapters whose live weight is mix.
func (c *Conv2d) DetachLoRA(mix *LoRAMix) {
	var head, tail *ConvLoRA
	for a := c.LoRA; a != nil; {
		next := a.Next
		if a.Mix != mix {
			a.Next = nil
			if head == nil {
				head = a
			} else {
				tail.Next = a
			}
			tail = a
		}
		a = next
	}
	c.LoRA = head
}

// AddLoRAOutput is y + c's side branches for the input x (y: c's output
// for x, with or without its bias); y itself without adapters (or when
// every live weight is 0). For callers that run the convolution
// themselves.
func (c *Conv2d) AddLoRAOutput(x, y *tensor.Tensor) (*tensor.Tensor, error) {
	var sum *tensor.Tensor
	var x32 *tensor.Tensor
	for a := c.LoRA; a != nil; a = a.Next {
		s := a.scale()
		if s == 0 {
			continue
		}
		var err error
		if x32 == nil {
			x32 = x
			if x.DType() != dtype.F32 {
				if x32, err = ops.Cast(x, dtype.F32); err != nil {
					return nil, err
				}
			}
		}
		h, err := ops.Conv2d(x32, a.Down, nil, c.stride, c.padding)
		if err != nil {
			return nil, err
		}
		if h, err = ops.Conv2d(h, a.Up, nil, [2]int{1, 1}, [2]int{0, 0}); err != nil {
			return nil, err
		}
		if h, err = ops.Affine(h, s, 0); err != nil {
			return nil, err
		}
		if sum == nil {
			sum = h
		} else if sum, err = ops.Add(sum, h); err != nil {
			return nil, err
		}
	}
	if sum == nil {
		return y, nil
	}
	if y.DType() == dtype.F32 {
		return ops.Add(y, sum)
	}
	y32, err := ops.Cast(y, dtype.F32)
	if err != nil {
		return nil, err
	}
	if y32, err = ops.Add(y32, sum); err != nil {
		return nil, err
	}
	return ops.Cast(y32, y.DType())
}

// MergeLoRAs folds every adapter on c, at its current scale and mix, into
// Weight (W += Σ scale · Up · Down, the 1 x 1 up composed into the down
// kernel) and removes them.
func (c *Conv2d) MergeLoRAs() error {
	if c.LoRA == nil {
		return nil
	}
	var sum *tensor.Tensor
	dev := c.Weight.Device()
	for a := c.LoRA; a != nil; a = a.Next {
		s := a.scale()
		if s == 0 {
			continue
		}
		r := a.Down.Dim(0)
		down, err := a.Down.To(dev)
		if err == nil {
			down, err = down.Reshape(r, c.cin*c.kH*c.kW)
		}
		if err != nil {
			return err
		}
		up, err := a.Up.To(dev)
		if err == nil {
			up, err = up.Reshape(c.cout, r)
		}
		if err != nil {
			return err
		}
		d, err := ops.MatMul(up, down)
		if err == nil {
			d, err = ops.Affine(d, s, 0)
		}
		if err != nil {
			return err
		}
		if sum == nil {
			sum = d
		} else if sum, err = ops.Add(sum, d); err != nil {
			return err
		}
	}
	w, err := mergeDelta(c.Weight, sum, c.Weight.Shape().Dims())
	if err != nil {
		return err
	}
	c.Weight, c.LoRA = w, nil
	return nil
}

// Stride and Padding are the convolution's (for side branches that must
// follow them).
func (c *Conv2d) Stride() [2]int  { return c.stride }
func (c *Conv2d) Padding() [2]int { return c.padding }
