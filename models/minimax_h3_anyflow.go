package models

import (
	"fmt"
	"math"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// NVIDIA's AnyFlow 2.0 adapters for MiniMax-H3 (dc-ai/AnyFlow2-LoRA-Collections,
// Apache-2.0; as safetensors in sfumato-ai/AnyFlow2-H3-safetensors): LoRAs on
// the blocks and the token refiner, and on each output head a LoRA on a
// "basis" projection that is the head repeated K times
// (Anyflow2CurvatureHead, NVlabs/AnyFlow
// anyflow/models/transformer_minimax_h3_anyflow2_model.py). For a step from
// model time t to r a head returns its K basis outputs averaged with the
// weights of triangular bases over the step's span in raw time. The weights
// sum to one and the bases share the head's weight and bias, so that is the
// head plus a LoRA whose B is the weighted sum of the K blocks of the basis
// LoRA's B: SetAnyFlowStep installs it before each step.

// AnyFlow's basis shifts (inference.yml continuous_basis_cfg), the same as
// the sampling shifts.
const (
	h3AnyFlowVideoShift = 12
	h3AnyFlowAudioShift = 3
)

type h3AnyFlowLoRA struct {
	a, b  *tensor.Tensor // (rank, in), (K·out, rank)
	alpha float64
}

// h3AnyFlowAdapter is an adapter's basis LoRAs by head ("proj_out",
// "audio_proj_out").
type h3AnyFlowAdapter map[string]h3AnyFlowLoRA

// takeH3AnyFlow moves an AnyFlow adapter's basis LoRAs out of ts; nil when it
// has none.
func takeH3AnyFlow(ts map[string]*tensor.Tensor) (h3AnyFlowAdapter, error) {
	af := h3AnyFlowAdapter{}
	for _, head := range []string{"proj_out", "audio_proj_out"} {
		var l h3AnyFlowLoRA
		for _, p := range []string{"", "transformer.", "transformer_ref."} {
			n := p + head + ".basis_proj."
			if a := ts[n+"lora_A.weight"]; a != nil {
				l.a, l.b = a, ts[n+"lora_B.weight"]
				delete(ts, n+"lora_A.weight")
				delete(ts, n+"lora_B.weight")
				if al := ts[n+"alpha"]; al != nil {
					v, err := h3Host(al)
					if err != nil || len(v) != 1 {
						return nil, fmt.Errorf("lora: %salpha %v", n, al.Shape())
					}
					l.alpha = float64(v[0])
					delete(ts, n+"alpha")
				}
			}
		}
		if l.a == nil {
			continue
		}
		if l.b == nil || l.a.Rank() != 2 || l.b.Rank() != 2 || l.b.Dim(1) != l.a.Dim(0) {
			return nil, fmt.Errorf("lora: %s.basis_proj: A %v, B %v", head, shapeOf(l.a), shapeOf(l.b))
		}
		af[head] = l
	}
	for k := range ts {
		if strings.Contains(k, ".basis_proj.") {
			return nil, fmt.Errorf("lora: %s: an AnyFlow basis tensor this does not read", k)
		}
	}
	switch len(af) {
	case 0:
		return nil, nil
	case 1:
		return nil, fmt.Errorf("lora: an AnyFlow adapter with a basis LoRA on one output head only")
	}
	return af, nil
}

func shapeOf(t *tensor.Tensor) any {
	if t == nil {
		return "missing"
	}
	return t.Shape()
}

// AnyFlow reports an AnyFlow 2.0 adapter, whose output heads need
// SetAnyFlowStep before each transformer evaluation.
func (a *MiniMaxH3LoRA) AnyFlow() bool { return a.anyflow != nil }

// h3AnyFlowHead is one output head's basis LoRA, ready to combine.
type h3AnyFlowHead struct {
	lin      *nn.Linear
	a        *tensor.Tensor // (rank, in), CPU F32
	b        []float32      // (K·out, rank)
	k, out   int
	rank     int
	shift    float64
	scale    float64
	lastT    [2]float32
	haveLast bool
}

type h3AnyFlow struct{ video, audio *h3AnyFlowHead }

func newH3AnyFlowHead(l h3AnyFlowLoRA, lin *nn.Linear, shift float64, strength float32, name string) (*h3AnyFlowHead, error) {
	if lin == nil {
		return nil, fmt.Errorf("lora: AnyFlow adapts %s, which this model does not have", name)
	}
	in, out := lin.InFeatures(), lin.OutFeatures()
	rank := l.a.Dim(0)
	if l.a.Dim(1) != in || l.b.Dim(0)%out != 0 || l.b.Dim(0) < out {
		return nil, fmt.Errorf("lora: %s.basis_proj: A %v, B %v for a (%d → %d) head", name, l.a.Shape(), l.b.Shape(), in, out)
	}
	a, err := h3HostTensor(l.a)
	if err != nil {
		return nil, err
	}
	b, err := h3Host(l.b)
	if err != nil {
		return nil, err
	}
	scale := float64(strength)
	if l.alpha != 0 {
		scale *= l.alpha / float64(rank)
	}
	return &h3AnyFlowHead{lin: lin, a: a, b: b, k: l.b.Dim(0) / out, out: out, rank: rank, shift: shift, scale: scale}, nil
}

// set installs the head's LoRA for a step from t to r.
func (h *h3AnyFlowHead) set(t, r float32) error {
	if h.haveLast && h.lastT == [2]float32{t, r} {
		return nil
	}
	c, err := h3AnyFlowCoeffs(h.k, h.shift, t, r)
	if err != nil {
		return err
	}
	n := h.out * h.rank
	beff := make([]float32, n)
	for k, w := range c {
		if w == 0 {
			continue
		}
		blk := h.b[k*n : (k+1)*n]
		for i, v := range blk {
			beff[i] += float32(w * v)
		}
	}
	bt, err := tensor.New(beff, []int{h.out, h.rank}, device.CPU())
	if err != nil {
		return err
	}
	var lr *nn.LoRA
	if !h.lin.WeightIsF32() && h.rank%2 == 0 && h.lin.InFeatures()%2 == 0 { // as applyH3LoRAs
		lr, err = nn.NewLoRA16(h.a, bt, h.scale, h.lin.WeightDevice())
	} else {
		lr, err = nn.NewLoRA(h.a, bt, h.scale, h.lin.WeightDevice())
	}
	if err != nil {
		return err
	}
	h.lin.LoRA = lr
	h.lastT, h.haveLast = [2]float32{t, r}, true
	return nil
}

// newAnyFlow builds the output heads of adapter a at strength.
func (m *MiniMaxH3Transformer) newAnyFlow(a h3AnyFlowAdapter, strength float32) (*h3AnyFlow, error) {
	v, err := newH3AnyFlowHead(a["proj_out"], m.ProjOut, h3AnyFlowVideoShift, strength, "proj_out")
	if err != nil {
		return nil, err
	}
	au, err := newH3AnyFlowHead(a["audio_proj_out"], m.AudioProjOut, h3AnyFlowAudioShift, strength, "audio_proj_out")
	if err != nil {
		return nil, err
	}
	return &h3AnyFlow{video: v, audio: au}, nil
}

// AnyFlow reports an applied AnyFlow adapter.
func (m *MiniMaxH3Transformer) AnyFlow() bool { return m.anyflow != nil }

// SetAnyFlowStep sets the output heads of an applied AnyFlow adapter for the
// next Forward: the video rows step from model time tv to rv, the audio rows
// from ta to ra (t < r; t = 1 − σ). Conditioning rows get the same heads;
// their outputs are not used.
func (m *MiniMaxH3Transformer) SetAnyFlowStep(tv, rv, ta, ra float32) error {
	if m.anyflow == nil {
		return fmt.Errorf("minimax-h3: no AnyFlow adapter is applied")
	}
	if err := m.anyflow.video.set(tv, rv); err != nil {
		return fmt.Errorf("minimax-h3: AnyFlow video head: %w", err)
	}
	if err := m.anyflow.audio.set(ta, ra); err != nil {
		return fmt.Errorf("minimax-h3: AnyFlow audio head: %w", err)
	}
	return nil
}

// h3AnyFlowCoeffs is Anyflow2CurvatureHead._coefficients for one interval:
// the K triangular bases (centres linspace(0, 1, K) in raw time, raw =
// (1 − t) / (1 + (shift − 1)·t)) averaged over [1 − raw(t), 1 − raw(r)]
// under the shift's measure, in closed form; the bases at the start when the
// interval is empty. The float32()/float64() around products keep arm64
// from fusing them into FMAs, so every platform rounds as torch does.
func h3AnyFlowCoeffs(K int, shift float64, t, r float32) ([]float32, error) {
	raw := func(mt float32) float64 { x := float64(mt); return (1 - x) / (1 + float64((shift-1)*x)) }
	start, end := 1-raw(t), 1-raw(r)
	const eps = 1e-5
	if !(start >= -eps && start <= 1+eps && end >= -eps && end <= 1+eps && start <= end+eps) {
		return nil, fmt.Errorf("interval from %g to %g is not descending raw time within [0, 1]", t, r)
	}
	clamp := func(v float64) float64 { return math.Min(math.Max(v, 0), 1) }
	start, end = clamp(start), clamp(end)
	out := make([]float32, K)
	if K == 1 {
		out[0] = 1
		return out, nil
	}
	centre := func(j int) float64 { return float64(j) / float64(K-1) }
	if end-start < 1e-6 {
		// _horizon_weights, in F32 as torch computes it (linspace's centres
		// from both ends).
		s, step := float32(start), float32(1)/float32(K-1)
		for j := range out {
			c := float32(float32(j) * step)
			if j >= K/2 {
				c = 1 - float32(float32(K-1-j)*step)
			}
			d := s - c
			if d < 0 {
				d = -d
			}
			out[j] = max(0, 1-float32(d*float32(K-1)))
		}
		return out, nil
	}
	spacing := 1 / float64(K-1)
	k := shift - 1
	seg := func(left, right, slope, v0 float64) float64 {
		length := math.Max(right-left, 0)
		zl := 1 + float64(k*(1-left))
		zr := zl - float64(k*length)
		mass := shift * length / (zl * zr)
		beta := k * length / zl
		var frac float64
		if math.Abs(beta) < 1e-3 {
			frac = 0.5 + beta/6 + beta*beta/12 + beta*beta*beta/20
		} else {
			frac = (beta + float64((1-beta)*math.Log1p(-beta))) / (beta * beta)
		}
		return mass * (v0 + float64(slope*length*frac))
	}
	delta := shift * (end - start) / ((1 + float64(k*(1-start))) * (1 + float64(k*(1-end))))
	for j := range out {
		c := centre(j)
		l, rr := math.Max(start, c-spacing), math.Min(end, c)
		rising := seg(l, rr, 1/spacing, 1+(l-c)/spacing)
		l, rr = math.Max(start, c), math.Min(end, c+spacing)
		falling := seg(l, rr, -1/spacing, 1-(l-c)/spacing)
		out[j] = float32((rising + falling) / delta)
	}
	return out, nil
}

// h3Host copies t to the host as F32 values.
func h3Host(t *tensor.Tensor) ([]float32, error) {
	h, err := h3HostTensor(t)
	if err != nil {
		return nil, err
	}
	return tensor.MustSlice[float32](h), nil
}

// h3HostTensor is t on the host, contiguous F32.
func h3HostTensor(t *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if h.DType() != dtype.F32 {
		if h, err = ops.Cast(h, dtype.F32); err != nil {
			return nil, err
		}
	}
	return h.Contiguous()
}
