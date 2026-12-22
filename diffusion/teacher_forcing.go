package diffusion

import (
	"fmt"

	"github.com/sushvibez/light/tensor"
)

// teacherForcing replaces parts of a run with a reference's, for the
// real-weight checks (image_real_check_test.go): the conditioning the text
// side would give, and the latents each step starts from. That splits a
// difference from the reference into the text encoder's, the transformer's
// on one step, and what the steps add up. A nil *teacherForcing (every
// pipeline's default) changes nothing; only the package's tests set one.
type teacherForcing struct {
	// cond is the conditioning by the name each pipeline's Generate reads
	// ("embeds", "states", "cond", "direct", "neg"), in the layout and on
	// the device its own would have; the text encoder then does not run.
	cond map[string]*tensor.Tensor
	// tags are MiniMax-H3-Image's token tags beside cond["embeds"].
	tags []int
	// before, when set, gives the latents step i starts from, given the
	// pipeline's own x (same shape, dtype and device back).
	before func(i int, x *tensor.Tensor) (*tensor.Tensor, error)
}

// given is the forced conditioning called name, nil when there is none.
func (t *teacherForcing) given(name string) *tensor.Tensor {
	if t == nil {
		return nil
	}
	return t.cond[name]
}

// forced reports whether the conditioning is given (the encoder is skipped).
func (t *teacherForcing) forced() bool { return t != nil && len(t.cond) > 0 }

// need is given(name), an error when it is missing.
func (t *teacherForcing) need(name string) (*tensor.Tensor, error) {
	if c := t.given(name); c != nil {
		return c, nil
	}
	return nil, fmt.Errorf("teacher forcing: no %q conditioning given", name)
}

// start is the latents step i starts from: x, or the forced ones.
func (t *teacherForcing) start(i int, x *tensor.Tensor) (*tensor.Tensor, error) {
	if t == nil || t.before == nil {
		return x, nil
	}
	y, err := t.before(i, x)
	if err != nil {
		return nil, fmt.Errorf("teacher forcing step %d: %w", i, err)
	}
	if !y.Shape().Equal(x.Shape()) || y.DType() != x.DType() {
		return nil, fmt.Errorf("teacher forcing step %d: latents %v %v, the pipeline's %v %v", i, y.Shape(), y.DType(), x.Shape(), x.DType())
	}
	return y, nil
}
