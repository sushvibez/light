package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Mamba2 is the shape of a Mamba-2 mixer (Nemotron-H) with the input
// projection's output as one tensor, proj (B, T, Width()):
//
//	[ gate: Inner() | conv input: ConvDim() | dt: Heads ]
//
// Its output y is Conv, Scan and Norm in that order; the projections before
// and after are the model's. Every step computes in F32 whatever proj's dtype
// (F32 or BF16). The sequence can be fed in pieces of any length: the conv
// state (B, ConvDim(), K-1) and the SSM state (B, Heads, HeadDim, State)
// carry between them.
type Mamba2 struct {
	Heads, HeadDim int
	Groups         int // heads / Groups consecutive heads share one B and C; also the groups of Norm
	State          int // SSM state size per channel
}

// Inner is the number of channels the mixer works on.
func (m Mamba2) Inner() int { return m.Heads * m.HeadDim }

// ConvDim is the width of the conv's input: x, B and C.
func (m Mamba2) ConvDim() int { return m.Inner() + 2*m.Groups*m.State }

// Width is the width of the input projection.
func (m Mamba2) Width() int { return m.Inner() + m.ConvDim() + m.Heads }

func (m Mamba2) check(op string, proj *tensor.Tensor) error {
	if m.Heads <= 0 || m.HeadDim <= 0 || m.Groups <= 0 || m.State <= 0 || m.Heads%m.Groups != 0 {
		return fmt.Errorf("%s: invalid shape %+v", op, m)
	}
	if proj.Rank() != 3 || proj.Dim(2) != m.Width() || (proj.DType() != dtype.F32 && proj.DType() != dtype.BF16) {
		return fmt.Errorf("%s: proj must be (B, T, %d) F32 or BF16, got %v %v", op, m.Width(), proj.Shape(), proj.DType())
	}
	return nil
}

// mamba2In checks that x is a dims F32 tensor on dev and makes it contiguous.
func mamba2In(op, name string, x *tensor.Tensor, dev device.Device, dims ...int) (*tensor.Tensor, error) {
	if x == nil || x.DType() != dtype.F32 || !x.Device().SameAs(dev) || fmt.Sprint(x.Shape().Dims()) != fmt.Sprint(dims) {
		if x == nil {
			return nil, fmt.Errorf("%s: no %s", op, name)
		}
		return nil, fmt.Errorf("%s: %s must be %v F32 on %v, got %v %v on %v", op, name, dims, dev, x.Shape(), x.DType(), x.Device())
	}
	return ensureContig(x)
}

// mamba2State is the state to start from (zeros for nil) and the tensor the
// kernel writes the final one to: the same for inPlace, where a decode step
// keeps its state at a fixed address, which a captured graph needs.
func mamba2State(op string, state *tensor.Tensor, dev device.Device, inPlace bool, dims ...int) (in, final *tensor.Tensor, err error) {
	if state == nil {
		if in, err = tensor.Zeros(dtype.F32, dims, dev); err != nil {
			return nil, nil, err
		}
	} else {
		if in, err = mamba2In(op, "state", state, dev, dims...); err != nil {
			return nil, nil, err
		}
		if inPlace && in != state {
			return nil, nil, fmt.Errorf("%s: an in-place state must be contiguous", op)
		}
	}
	// WebGPU cannot bind one buffer as an input and the written state.
	if inPlace && state != nil && dev.Kind() != device.KindWebGPU {
		return in, in, nil
	}
	final, err = tensor.Empty(dtype.F32, dims, dev)
	return in, final, err
}

// keepInPlace hands back the state after a kernel wrote final.
func keepInPlace(state, final *tensor.Tensor, inPlace bool) (*tensor.Tensor, error) {
	if !inPlace || state == nil || final == state {
		return final, nil
	}
	return state, state.CopyFrom(final)
}

// mamba2Kernel looks up op on dev, with proj in F32 unless the device reads BF16.
func mamba2Kernel(op string, proj *tensor.Tensor) (registry.Kernel, *tensor.Tensor, error) {
	dev := proj.Device()
	kern, err := registry.Lookup(registry.Key{Op: op, Dev: dev.Kind(), DType: dtype.F32})
	if err != nil {
		return nil, nil, err
	}
	if proj.DType() != dtype.F32 && !device.IsCUDA(dev) {
		proj, err = Cast(proj, dtype.F32)
	} else {
		proj, err = ensureContig(proj)
	}
	return kern, proj, err
}

// Conv is the mixer's causal depthwise convolution with SiLU over proj's conv
// input: channel c at time t is silu(bias[c] + sum_j w[c, j] x[c, t-K+1+j]).
//
//	w (ConvDim(), K)   bias (ConvDim(),)   state (B, ConvDim(), K-1) or nil
//
// It returns the output (B, T, ConvDim()) and the new state. inPlace (one
// token) writes the new state over state.
func (m Mamba2) Conv(proj, w, bias, state *tensor.Tensor, inPlace bool) (out, final *tensor.Tensor, err error) {
	const op = "Mamba2.Conv"
	if err := m.check(op, proj); err != nil {
		return nil, nil, err
	}
	B, T, C, dev := proj.Dim(0), proj.Dim(1), m.ConvDim(), proj.Device()
	if w == nil || w.Rank() != 2 || w.Dim(1) < 2 {
		return nil, nil, fmt.Errorf("%s: want a (%d, K) weight with K > 1", op, C)
	}
	K := w.Dim(1)
	if w, err = mamba2In(op, "weight", w, dev, C, K); err != nil {
		return nil, nil, err
	}
	if bias, err = mamba2In(op, "bias", bias, dev, C); err != nil {
		return nil, nil, err
	}
	inPlace = inPlace && T == 1
	kern, p, err := mamba2Kernel("mamba2_conv", proj)
	if err != nil || (device.IsCUDA(dev) && K != 4) {
		return m.convComposed(proj, w, bias, state, inPlace)
	}
	in, final, err := mamba2State(op, state, dev, inPlace, B, C, K-1)
	if err != nil {
		return nil, nil, err
	}
	if out, err = tensor.Empty(dtype.F32, []int{B, T, C}, dev); err != nil {
		return nil, nil, err
	}
	if err := kern(&registry.Context{Inputs: []*tensor.Tensor{p, w, bias, in, final}, Output: out, Attrs: map[string]any{"off": m.Inner()}}); err != nil {
		return nil, nil, err
	}
	final, err = keepInPlace(state, final, inPlace)
	return out, final, err
}

// convComposed is Conv from the channels-first convolution.
func (m Mamba2) convComposed(proj, w, bias, state *tensor.Tensor, inPlace bool) (*tensor.Tensor, *tensor.Tensor, error) {
	x, err := proj.Narrow(2, m.Inner(), m.ConvDim())
	if err != nil {
		return nil, nil, err
	}
	if x.DType() != dtype.F32 {
		if x, err = ensureContig(x); err != nil {
			return nil, nil, err
		}
		if x, err = Cast(x, dtype.F32); err != nil {
			return nil, nil, err
		}
	}
	if x, err = x.Transpose(1, 2); err != nil {
		return nil, nil, err
	}
	out, final, err := causalConv1dDepthwise(x, w, state, false, inPlace && state != nil)
	if err != nil {
		return nil, nil, err
	}
	if out, err = out.Transpose(1, 2); err != nil {
		return nil, nil, err
	}
	if out, err = ensureContig(out); err != nil {
		return nil, nil, err
	}
	if out, err = Add(out, bias); err != nil {
		return nil, nil, err
	}
	out, err = SiLU(out)
	return out, final, err
}

// Scan is the selective state space recurrence over the conv's output xbc
// (B, T, ConvDim()), that is x (Heads, HeadDim), B and C (Groups, State) per
// token. Per head, with its group's B_t, C_t and the state S (HeadDim, State),
// zeros for nil:
//
//	dt_t = softplus(dt + dtBias)
//	S <- exp(negA dt_t) S + (dt_t x_t) B_t^T
//	y_t = S C_t + d x_t
//
// dtBias, negA (-exp(A_log)) and d are (Heads,). It returns y (B, T, Inner())
// and the final state (B, Heads, HeadDim, State); inPlace writes it over state.
//
// This is transformers' mamba2_chunk_scan and mamba2_selective_state_update as
// one function, without the former's lower bound on dt_t (time_step_min),
// which the latter, mamba_ssm and NVIDIA's own modeling file do not have. The
// recurrence is a percent of the projections' work at the real sizes, so it
// runs token by token inside one kernel; the result does not depend on where
// the sequence is cut.
func (m Mamba2) Scan(xbc, proj, dtBias, negA, d, state *tensor.Tensor, inPlace bool) (y, final *tensor.Tensor, err error) {
	const op = "Mamba2.Scan"
	if err := m.check(op, proj); err != nil {
		return nil, nil, err
	}
	B, T, dev := proj.Dim(0), proj.Dim(1), proj.Device()
	ins := []*tensor.Tensor{xbc, nil, dtBias, negA, d}
	if ins[0], err = mamba2In(op, "xbc", xbc, dev, B, T, m.ConvDim()); err != nil {
		return nil, nil, err
	}
	for i, name := range []string{"dtBias", "negA", "d"} {
		if ins[2+i], err = mamba2In(op, name, ins[2+i], dev, m.Heads); err != nil {
			return nil, nil, err
		}
	}
	var kern registry.Kernel
	if kern, ins[1], err = mamba2Kernel("mamba2_scan", proj); err != nil {
		return nil, nil, err
	}
	in, final, err := mamba2State(op, state, dev, inPlace, B, m.Heads, m.HeadDim, m.State)
	if err != nil {
		return nil, nil, err
	}
	if y, err = tensor.Empty(dtype.F32, []int{B, T, m.Inner()}, dev); err != nil {
		return nil, nil, err
	}
	if err := kern(&registry.Context{Inputs: append(ins, in, final), Output: y, Attrs: map[string]any{"heads": m.Heads, "head_dim": m.HeadDim, "groups": m.Groups, "state": m.State}}); err != nil {
		return nil, nil, err
	}
	final, err = keepInPlace(state, final, inPlace)
	return y, final, err
}

// Norm is the gated output norm: with v = y silu(gate), w v / sqrt(mean(v^2) +
// eps), the mean over each of Groups equal parts of the Inner() channels, as
// outDT (F32 or BF16). y (B, T, Inner()), w (Inner(),) F32.
func (m Mamba2) Norm(y, proj, w *tensor.Tensor, eps float64, outDT dtype.DType) (*tensor.Tensor, error) {
	const op = "Mamba2.Norm"
	if err := m.check(op, proj); err != nil {
		return nil, err
	}
	I, G := m.Inner(), m.Groups
	if I%G != 0 || (outDT != dtype.F32 && outDT != dtype.BF16) {
		return nil, fmt.Errorf("%s: %d channels in %d groups as %v", op, I, G, outDT)
	}
	B, T, dev := proj.Dim(0), proj.Dim(1), proj.Device()
	y, err := mamba2In(op, "y", y, dev, B, T, I)
	if err != nil {
		return nil, err
	}
	if w, err = mamba2In(op, "weight", w, dev, I); err != nil {
		return nil, err
	}
	if kern, p, err := mamba2Kernel("mamba2_norm", proj); err == nil {
		out, err := tensor.Empty(outDT, []int{B, T, I}, dev)
		if err != nil {
			return nil, err
		}
		return out, kern(&registry.Context{Inputs: []*tensor.Tensor{y, p, w}, Output: out, Attrs: map[string]any{"eps": eps, "groups": G}})
	}
	z, err := proj.Narrow(2, 0, I)
	if err != nil {
		return nil, err
	}
	if z, err = ensureContig(z); err != nil {
		return nil, err
	}
	if z.DType() != dtype.F32 {
		if z, err = Cast(z, dtype.F32); err != nil {
			return nil, err
		}
	}
	if z, err = SiLU(z); err != nil {
		return nil, err
	}
	if y, err = Mul(y, z); err != nil {
		return nil, err
	}
	if y, err = y.Reshape(B, T, G, I/G); err != nil {
		return nil, err
	}
	ones, err := tensor.Ones(dtype.F32, []int{I / G}, dev)
	if err != nil {
		return nil, err
	}
	if y, err = RMSNorm(y, ones, eps); err != nil {
		return nil, err
	}
	if y, err = y.Reshape(B, T, I); err != nil {
		return nil, err
	}
	if y, err = Mul(y, w); err != nil || outDT == dtype.F32 {
		return y, err
	}
	return Cast(y, outDT)
}
