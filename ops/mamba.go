package ops

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Mamba (Mamba-1, state-spaces/mamba) mixer pieces. The input projection's
// output is one tensor proj (B, T, 2·Inner): [ x: Inner | z: Inner ]. Every
// step computes in F32. The sequence can be fed in pieces: the conv state
// (B, Inner, K-1) and the SSM state (B, Inner, State) carry between them.
type Mamba struct {
	Inner int // intermediate_size E
	State int // ssm_state_size N
	Rank  int // time_step_rank R: x_proj's output is [dt: R | B: N | C: N]
}

func (m Mamba) check(op string, proj *tensor.Tensor) error {
	if m.Inner <= 0 || m.State <= 0 || m.Rank <= 0 {
		return fmt.Errorf("%s: invalid shape %+v", op, m)
	}
	if proj.Rank() != 3 || proj.Dim(2) != 2*m.Inner || (proj.DType() != dtype.F32 && proj.DType() != dtype.BF16) {
		return fmt.Errorf("%s: proj must be (B, T, %d) F32 or BF16, got %v %v", op, 2*m.Inner, proj.Shape(), proj.DType())
	}
	return nil
}

// Conv is the causal depthwise convolution with SiLU over proj's x half:
// channel c at time t is silu(bias[c] + sum_j w[c, j] x[c, t-K+1+j]), with
// w (Inner, K), bias (Inner,) (zeros when the checkpoint has none) and
// state (B, Inner, K-1) or nil for zeros. It returns (B, T, Inner) and the
// new state; inPlace (one token) writes it over state. It runs the Mamba-2
// conv kernel on the first Inner channels.
func (m Mamba) Conv(proj, w, bias, state *tensor.Tensor, inPlace bool) (out, final *tensor.Tensor, err error) {
	const op = "Mamba.Conv"
	if err := m.check(op, proj); err != nil {
		return nil, nil, err
	}
	B, T, E, dev := proj.Dim(0), proj.Dim(1), m.Inner, proj.Device()
	if w == nil || w.Rank() != 2 || w.Dim(0) != E || w.Dim(1) < 2 {
		return nil, nil, fmt.Errorf("%s: want a (%d, K) weight with K > 1", op, E)
	}
	K := w.Dim(1)
	if w, err = mamba2In(op, "weight", w, dev, E, K); err != nil {
		return nil, nil, err
	}
	if bias, err = mamba2In(op, "bias", bias, dev, E); err != nil {
		return nil, nil, err
	}
	if device.IsCUDA(dev) && K != 4 {
		return nil, nil, fmt.Errorf("%s: conv width %d on CUDA (4 only)", op, K)
	}
	inPlace = inPlace && T == 1
	kern, p, err := mamba2Kernel("mamba2_conv", proj)
	if err != nil {
		return nil, nil, err
	}
	in, final, err := mamba2State(op, state, dev, inPlace, B, E, K-1)
	if err != nil {
		return nil, nil, err
	}
	if out, err = tensor.Empty(dtype.F32, []int{B, T, E}, dev); err != nil {
		return nil, nil, err
	}
	if err := kern(&registry.Context{Inputs: []*tensor.Tensor{p, w, bias, in, final}, Output: out, Attrs: map[string]any{"off": 0}}); err != nil {
		return nil, nil, err
	}
	final, err = keepInPlace(state, final, inPlace)
	return out, final, err
}

// Scan is Mamba's selective scan with its gate. Per channel e and state n,
// with x (B, T, Inner) the conv output, dt (B, T, Inner) dt_proj's output
// without its bias, xdbc (B, T, Rank+2·State) x_proj's output (B_t, C_t
// after the first Rank columns), z proj's second half:
//
//	d_t = softplus(dt_t + dtBias)
//	h[e, n] <- exp(negA[e, n] d_t) h[e, n] + d_t B_t[n] x_t[e]
//	y_t[e] = (sum_n h[e, n] C_t[n] + d[e] x_t[e]) silu(z_t[e])
//
// with negA = -exp(A_log) (Inner, State) and dtBias, d (Inner,) packed as
// coef (Inner, State+2), row e = [negA[e, :] | dtBias[e] | d[e]] (MambaCoef;
// one buffer keeps the WebGPU shader within 8 storage bindings). It returns
// y (B, T, Inner) and the final state (B, Inner, State); inPlace writes it
// over state. This is transformers' slow mamba_selective_scan and
// mamba_selective_state_update in one recurrence.
func (m Mamba) Scan(x, dt, xdbc, proj, coef, state *tensor.Tensor, inPlace bool) (y, final *tensor.Tensor, err error) {
	const op = "Mamba.Scan"
	if err := m.check(op, proj); err != nil {
		return nil, nil, err
	}
	B, T, E, N, dev := proj.Dim(0), proj.Dim(1), m.Inner, m.State, proj.Device()
	ins := make([]*tensor.Tensor, 5)
	if ins[0], err = mamba2In(op, "x", x, dev, B, T, E); err != nil {
		return nil, nil, err
	}
	for i, t := range []*tensor.Tensor{dt, xdbc} {
		if t != nil && t.DType() != dtype.F32 {
			if t, err = Cast(t, dtype.F32); err != nil {
				return nil, nil, err
			}
		}
		dims := []int{B, T, E}
		name := "dt"
		if i == 1 {
			dims, name = []int{B, T, m.Rank + 2*N}, "xdbc"
		}
		if ins[1+i], err = mamba2In(op, name, t, dev, dims...); err != nil {
			return nil, nil, err
		}
	}
	var kern registry.Kernel
	if kern, ins[3], err = mamba2Kernel("mamba_scan", proj); err != nil {
		return nil, nil, err
	}
	if ins[4], err = mamba2In(op, "coef", coef, dev, E, N+2); err != nil {
		return nil, nil, err
	}
	inPlace = inPlace && T == 1
	in, final, err := mamba2State(op, state, dev, inPlace, B, E, N)
	if err != nil {
		return nil, nil, err
	}
	if y, err = tensor.Empty(dtype.F32, []int{B, T, E}, dev); err != nil {
		return nil, nil, err
	}
	if err := kern(&registry.Context{Inputs: append(ins, in, final), Output: y, Attrs: map[string]any{"rank": m.Rank, "state": N}}); err != nil {
		return nil, nil, err
	}
	final, err = keepInPlace(state, final, inPlace)
	return y, final, err
}

// MambaCoef packs Scan's per-channel parameters on the host: negA (E, N),
// dtBias and d (E,) (any float dtype) into coef (E, N+2) F32 on dev.
func MambaCoef(negA, dtBias, d *tensor.Tensor, dev device.Device) (*tensor.Tensor, error) {
	if negA.Rank() != 2 || dtBias.NumElements() != negA.Dim(0) || d.NumElements() != negA.Dim(0) {
		return nil, fmt.Errorf("MambaCoef: negA %v, dtBias %v, d %v", negA.Shape(), dtBias.Shape(), d.Shape())
	}
	E, N := negA.Dim(0), negA.Dim(1)
	host := func(t *tensor.Tensor) ([]float32, error) {
		t, err := t.To(device.CPU())
		if err != nil {
			return nil, err
		}
		if t.DType() != dtype.F32 {
			if t, err = Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		if t, err = ensureContig(t); err != nil {
			return nil, err
		}
		return tensor.MustSlice[float32](t), nil
	}
	a, err := host(negA)
	if err != nil {
		return nil, err
	}
	bias, err := host(dtBias)
	if err != nil {
		return nil, err
	}
	ds, err := host(d)
	if err != nil {
		return nil, err
	}
	out := make([]float32, 0, E*(N+2))
	for e := range E {
		out = append(out, a[e*N:(e+1)*N]...)
		out = append(out, bias[e], ds[e])
	}
	return tensor.New(out, []int{E, N + 2}, dev)
}
