package models

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// NeDO is the Neural Deformable Optimizer's network (zhojyu/nedo,
// nedo/nn/network.py LearnedOptimizer): a small graph network that, inside
// every solver iteration of a cloth time step, turns each vertex's energy
// gradient (with the last gradient and update) into an update direction, and
// the mean of its hidden states into a per-axis change of the log step size.
// The simulation around it is in nedo_sim.go.
//
// Layer names follow NeDO's state dict; the released checkpoint
// (checkpoints/2026-12-05.pt, 0.5 MB) is width 96, depth 1.
type NeDO struct {
	Width, Depth int
	// InitialScale is the first step size (config network.initial_scale).
	InitialScale float64

	dev            device.Device
	in0, in2       *nn.Linear // input_encoder: Linear(9, W), SiLU, Linear(W, W)
	blocks         []nedoBlock
	outW, outB     *tensor.Tensor // output_norm
	dir0, dir2     *nn.Linear     // direction_head: Linear, SiLU, Linear(W, 3), then tanh
	scale0, scale2 *nn.Linear     // scale_head: Linear, SiLU, Linear(W, 3)
}

// nedoBlock is MeanGraphBlock: x + projection(neighbour mean of norm1(x)),
// then x + mlp(norm2(x)) with an exact-GELU MLP of width 4W.
type nedoBlock struct {
	n1w, n1b, n2w, n2b *tensor.Tensor
	proj, mlp0, mlp2   *nn.Linear
}

const (
	nedoFeatures     = 9
	nedoLNEps        = 1e-5
	nedoMinLogScale  = -20.0
	nedoSoftClip     = 10.0
	nedoDefaultScale = 1e-4
)

// LoadNeDO loads a NeDO network: a training or inference checkpoint (.pt,
// the state dict under "network") or a .safetensors state dict whose
// "config" metadata may give {"network": {..., "initial_scale"}}. Width and
// depth come from the weights; the initial scale defaults to the released
// 1e-4 (a .pt's config is not read).
func LoadNeDO(path string, dev device.Device) (*NeDO, error) {
	var hf map[string]*tensor.Tensor
	scale := nedoDefaultScale
	var err error
	if strings.HasSuffix(strings.ToLower(path), ".safetensors") {
		var meta map[string]string
		hf, meta, err = safetensors.LoadFiles([]string{path}, device.CPU())
		if err != nil {
			return nil, err
		}
		if raw := meta["config"]; raw != "" {
			var c struct {
				Network struct {
					InitialScale float64 `json:"initial_scale"`
				} `json:"network"`
			}
			if err := json.Unmarshal([]byte(raw), &c); err != nil {
				return nil, fmt.Errorf("nedo config: %w", err)
			}
			if c.Network.InitialScale > 0 {
				scale = c.Network.InitialScale
			}
		}
	} else {
		if hf, err = pth.Load(path, "network", device.CPU()); err != nil {
			return nil, err
		}
	}
	w0, ok := hf["input_encoder.0.weight"]
	if !ok || w0.Rank() != 2 || w0.Dim(1) != nedoFeatures {
		return nil, fmt.Errorf("nedo: %s is not a NeDO LearnedOptimizer state dict", path)
	}
	m := &NeDO{Width: w0.Dim(0), InitialScale: scale, dev: dev}
	for {
		if _, ok := hf[fmt.Sprintf("blocks.%d.norm1.weight", m.Depth)]; !ok {
			break
		}
		m.Depth++
	}
	l := &idolLoader{hf: hf, dev: dev}
	m.in0, m.in2 = l.linear("input_encoder.0"), l.linear("input_encoder.2")
	for i := range m.Depth {
		p := fmt.Sprintf("blocks.%d.", i)
		m.blocks = append(m.blocks, nedoBlock{
			n1w: l.param(p + "norm1.weight"), n1b: l.param(p + "norm1.bias"),
			n2w: l.param(p + "norm2.weight"), n2b: l.param(p + "norm2.bias"),
			proj: l.linear(p + "projection"), mlp0: l.linear(p + "mlp.0"), mlp2: l.linear(p + "mlp.2"),
		})
	}
	m.outW, m.outB = l.param("output_norm.weight"), l.param("output_norm.bias")
	m.dir0, m.dir2 = l.linear("direction_head.0"), l.linear("direction_head.2")
	m.scale0, m.scale2 = l.linear("scale_head.0"), l.linear("scale_head.2")
	if l.err != nil {
		return nil, fmt.Errorf("nedo: %w", l.err)
	}
	return m, nil
}

// NeDOGraph is MeshGraph: for each vertex, the mean over its mesh
// neighbours and itself (the edges both ways plus self loops).
type NeDOGraph struct {
	V        int
	src, dst *tensor.Tensor // I64 (E,): message source and destination
	inv      *tensor.Tensor // (V, 1): 1 / incoming count
}

// NewNeDOGraph builds the graph of V vertices from undirected edges (pairs
// of vertex indices, each edge once) on dev.
func NewNeDOGraph(edges []int32, V int, dev device.Device) (*NeDOGraph, error) {
	E := len(edges) / 2
	src := make([]int64, 0, 2*E+V)
	dst := make([]int64, 0, 2*E+V)
	count := make([]float32, V)
	for e := range E {
		a, b := int64(edges[2*e]), int64(edges[2*e+1])
		if a < 0 || b < 0 || int(a) >= V || int(b) >= V {
			return nil, fmt.Errorf("nedo graph: edge (%d, %d) outside %d vertices", a, b, V)
		}
		src, dst = append(src, a, b), append(dst, b, a)
		count[a]++
		count[b]++
	}
	for v := range V {
		src, dst = append(src, int64(v)), append(dst, int64(v))
		count[v] = 1 / (count[v] + 1)
	}
	g := &NeDOGraph{V: V}
	var err error
	if g.src, err = nedoUpload(src, []int{len(src)}, dev); err != nil {
		return nil, err
	}
	if g.dst, err = nedoUpload(dst, []int{len(dst)}, dev); err != nil {
		return nil, err
	}
	if g.inv, err = nedoUpload(count, []int{V, 1}, dev); err != nil {
		return nil, err
	}
	return g, nil
}

func nedoUpload[T dtype.Numeric](v []T, dims []int, dev device.Device) (*tensor.Tensor, error) {
	t, err := tensor.New(v, dims, device.CPU())
	if err != nil {
		return nil, err
	}
	return t.To(dev)
}

// mean is embedding_bag(mode="mean") over the graph: (V, W) to (V, W).
func (g *NeDOGraph) mean(o *iop, x *tensor.Tensor) *tensor.Tensor {
	msg := o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(x, g.src) })
	sum := o.do(func() (*tensor.Tensor, error) {
		z, err := tensor.Zeros(dtype.F32, []int{g.V, x.Dim(1)}, x.Device())
		if err != nil {
			return nil, err
		}
		return ops.IndexAdd(z, g.dst, msg, 0)
	})
	return o.mul(sum, g.inv)
}

// Forward runs the network on V vertices' features (V × 9 values, the
// layout of node_features: gradient, last gradient, last update, each
// normalised and soft-clipped) and returns the update direction (V × 3, in
// (-1, 1)) and the log step-size controller (3 values, 2·tanh(s/2) − 1).
func (m *NeDO) Forward(features []float32, g *NeDOGraph) ([]float32, [3]float32, error) {
	var ctl [3]float32
	V := g.V
	if len(features) != V*nedoFeatures {
		return nil, ctl, fmt.Errorf("nedo: %d feature values for %d vertices", len(features), V)
	}
	x, err := nedoUpload(features, []int{V, nedoFeatures}, m.dev)
	if err != nil {
		return nil, ctl, err
	}
	o := &iop{}
	h := o.lin(m.in2, o.un(ops.SiLU, o.lin(m.in0, x)))
	for _, b := range m.blocks {
		h = o.add(h, o.lin(b.proj, g.mean(o, o.ln(h, b.n1w, b.n1b, nedoLNEps))))
		h = o.add(h, o.lin(b.mlp2, o.un(ops.GeluErf, o.lin(b.mlp0, o.ln(h, b.n2w, b.n2b, nedoLNEps)))))
	}
	n := o.ln(h, m.outW, m.outB, nedoLNEps)
	dir := o.un(ops.Tanh, o.lin(m.dir2, o.un(ops.SiLU, o.lin(m.dir0, n))))
	pool := o.do(func() (*tensor.Tensor, error) { return ops.Mean(n, ops.ReduceOptions{Axes: []int{0}, KeepDims: true}) })
	s := o.lin(m.scale2, o.un(ops.SiLU, o.lin(m.scale0, pool)))
	c := o.affine(o.un(ops.Tanh, o.affine(s, 0.5, 0)), 2, -1)
	if o.err != nil {
		return nil, ctl, fmt.Errorf("nedo forward: %w", o.err)
	}
	dh, err := nedoHost(dir)
	if err != nil {
		return nil, ctl, err
	}
	ch, err := nedoHost(c)
	if err != nil {
		return nil, ctl, err
	}
	copy(ctl[:], ch)
	return dh, ctl, nil
}

func nedoHost(t *tensor.Tensor) ([]float32, error) {
	c, err := t.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if c, err = c.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...), nil
}

// NeDONodeFeatures is node_features: the gradient with pinned rows zeroed
// (returned as raw, the next iteration's last gradient), it and the last
// gradient divided by the free vertices' gradient RMS, and the last update
// divided by the current step size exp(logScale) per axis, each
// soft-clipped to ±10 (10·tanh(v/10)). V × 9 values.
func NeDONodeFeatures(grad []float32, pinned []bool, lastGrad, lastUpdate []float32, logScale [3]float32) (feat, raw []float32) {
	V := len(pinned)
	raw = make([]float32, 3*V)
	var peak float32
	free := 0
	for v := range V {
		if pinned[v] {
			continue
		}
		free++
		for c := range 3 {
			r := grad[3*v+c]
			raw[3*v+c] = r
			peak = max(peak, float32(math.Abs(float64(r))))
		}
	}
	div := peak
	if !(peak > 0) {
		div = 1
	}
	var sq float64
	for _, r := range raw {
		s := r / div
		sq += float64(s) * float64(s)
	}
	const tiny = float32(1.1754943508222875e-38)
	ms := float32(sq / float64(max(3*free, 1)))
	rms := max(peak*float32(math.Sqrt(float64(max(ms, tiny)))), tiny)
	var us [3]float32
	for c := range 3 {
		us[c] = max(float32(math.Exp(float64(logScale[c]))), tiny)
	}
	clip := func(v float32) float32 { return float32(nedoSoftClip * math.Tanh(float64(v)/nedoSoftClip)) }
	feat = make([]float32, nedoFeatures*V)
	for v := range V {
		f := feat[nedoFeatures*v:]
		for c := range 3 {
			f[c] = clip(raw[3*v+c] / rms)
			if !pinned[v] {
				f[3+c] = clip(lastGrad[3*v+c] / rms)
				f[6+c] = clip(lastUpdate[3*v+c] / us[c])
			}
		}
	}
	return feat, raw
}
