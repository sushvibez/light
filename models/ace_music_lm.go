package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// ACE Music's looped language model (acemusic/lm/flash_loop.py and the
// PyTorch backend's lm_transformers.py): the released Qwen3.5-2B text tower
// run as layers 0-7, the shared core 8-15 `depth` times, then 16-23, each
// visit with its own cache slot. In front of every core visit's first layer:
//
//	first visit:  write = P(hidden)·scale; hidden = inject(table[position], write)
//	later visits: hidden = inject(hidden, write)
//	inject(s, w) = s·decay, minus its component along w (orthoinj), plus w
//
// The table is torch.randn(24576, width) with seed 42 over √width, as the
// release's PyTorch and vLLM runtimes build it (the checkpoint carries none).

const (
	aceLoopCoreStart = 8
	aceLoopCoreEnd   = 16
	aceLoopContext   = 24576
)

// AceMusicLM is the looped model; its embedded Qwen35 runs the logical
// layer list, so KV caches come from NewKVCache(lm.NumLayers()).
type AceMusicLM struct {
	*Qwen35
	Depth int

	proj         *nn.Linear     // (D, D)
	scale, decay *tensor.Tensor // (D,) in the activation dtype
	orthoEps     float64        // 0: additive injection
	table        *aceLoopTable
	write        *tensor.Tensor
	act          dtype.DType
}

type aceLoopConfig struct {
	Layout    []int   `json:"layout"`
	Depth     int     `json:"depth"`
	Injection string  `json:"injection"`
	OrthoEps  float64 `json:"ortho_eps"`
}

// LoadAceMusicLM loads a release LM folder (lm/, with loop/ inside) at the
// loop depth (0: the config's, 2 for the release).
func LoadAceMusicLM(dir string, dev device.Device, weightDT dtype.DType, depth int) (*AceMusicLM, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "loop", "config.json"))
	if err != nil {
		return nil, fmt.Errorf("ace music lm: %w", err)
	}
	var lc aceLoopConfig
	if err := json.Unmarshal(raw, &lc); err != nil {
		return nil, fmt.Errorf("ace music lm: loop config: %w", err)
	}
	if depth == 0 {
		depth = lc.Depth
	}
	if depth < 1 || depth > 3 {
		return nil, fmt.Errorf("ace music lm: loop depth %d (1-3)", depth)
	}
	if len(lc.Layout) != 3 || lc.Layout[0] != 8 || lc.Layout[1] != 8 || lc.Layout[2] != 8 {
		return nil, fmt.Errorf("ace music lm: loop layout %v (want [8 8 8])", lc.Layout)
	}
	m, err := LoadQwen35FromHF(dir, dev, weightDT)
	if err != nil {
		return nil, err
	}
	if len(m.Blocks) != 24 {
		return nil, fmt.Errorf("ace music lm: %d layers, the loop needs the 24-layer Qwen3.5-2B", len(m.Blocks))
	}
	lm := &AceMusicLM{Qwen35: m, Depth: depth, act: m.TokenEmb.Weight.DType()}
	if lc.Injection == "orthoinj" {
		if !(lc.OrthoEps > 0) || math.IsInf(lc.OrthoEps, 0) {
			return nil, fmt.Errorf("ace music lm: ortho_eps %v", lc.OrthoEps)
		}
		lm.orthoEps = lc.OrthoEps
	}
	w, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "loop", "weights.safetensors")}, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("ace music lm: loop weights: %w", err)
	}
	if len(w) != 3 || w["projection.weight"] == nil || w["log_a"] == nil || w["dt_bias"] == nil {
		return nil, fmt.Errorf("ace music lm: loop weights must be projection.weight, log_a, dt_bias")
	}
	D := m.Cfg.HiddenSize
	if p := w["projection.weight"]; p.Rank() != 2 || p.Dim(0) != D || p.Dim(1) != D || w["log_a"].NumElements() != D || w["dt_bias"].NumElements() != D {
		return nil, fmt.Errorf("ace music lm: loop weights do not match hidden size %d", D)
	}
	f32 := func(t *tensor.Tensor) ([]float32, error) {
		c, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return nil, err
		}
		return tensor.MustSlice[float32](c), nil
	}
	logA, err := f32(w["log_a"])
	if err != nil {
		return nil, err
	}
	dtBias, err := f32(w["dt_bias"])
	if err != nil {
		return nil, err
	}
	// step = softplus(dt_bias); scale = step; decay = exp(−step·exp(log_a)),
	// in float32, then the activation dtype.
	scale, decay := make([]float32, D), make([]float32, D)
	for i := range D {
		b := float64(dtBias[i])
		step := float32(math.Log1p(math.Exp(b)))
		if b > 20 {
			step = float32(b)
		}
		scale[i] = step
		decay[i] = float32(math.Exp(float64(-step * float32(math.Exp(float64(logA[i]))))))
	}
	vec := func(v []float32) (*tensor.Tensor, error) {
		t, err := tensor.New(v, []int{D}, device.CPU())
		if err != nil {
			return nil, err
		}
		if t, err = ops.Cast(t, lm.act); err != nil {
			return nil, err
		}
		return t.To(dev)
	}
	if lm.scale, err = vec(scale); err != nil {
		return nil, err
	}
	if lm.decay, err = vec(decay); err != nil {
		return nil, err
	}
	p, err := ops.Cast(w["projection.weight"], lm.act)
	if err != nil {
		return nil, err
	}
	if p, err = p.To(dev); err != nil {
		return nil, err
	}
	if lm.proj, err = nn.NewLinearTied(p, false, dev); err != nil {
		return nil, err
	}
	lm.table = newAceLoopTable(D)

	// The logical layer list: the same block objects at every visit.
	phys := m.Blocks
	logical := append([]*qwen35Block(nil), phys[:aceLoopCoreStart]...)
	linear := append([]bool(nil), m.Cfg.LinearLayers[:aceLoopCoreStart]...)
	for range depth {
		logical = append(logical, phys[aceLoopCoreStart:aceLoopCoreEnd]...)
		linear = append(linear, m.Cfg.LinearLayers[aceLoopCoreStart:aceLoopCoreEnd]...)
	}
	logical = append(logical, phys[aceLoopCoreEnd:]...)
	linear = append(linear, m.Cfg.LinearLayers[aceLoopCoreEnd:]...)
	m.Blocks, m.Cfg.LinearLayers, m.Cfg.NumLayers = logical, linear, len(logical)
	m.beforeBlock = lm.boundary
	return lm, nil
}

// boundary is the loop's injection in front of each core visit.
func (lm *AceMusicLM) boundary(i int, h *tensor.Tensor, prior int) (*tensor.Tensor, error) {
	if i < aceLoopCoreStart || (i-aceLoopCoreStart)%(aceLoopCoreEnd-aceLoopCoreStart) != 0 || i >= aceLoopCoreStart+lm.Depth*(aceLoopCoreEnd-aceLoopCoreStart) {
		return h, nil
	}
	var state *tensor.Tensor
	var err error
	if i == aceLoopCoreStart {
		B, T := h.Dim(0), h.Dim(1)
		if B != 1 {
			return nil, fmt.Errorf("ace music lm: batch %d (one sequence at a time)", B)
		}
		if prior+T > aceLoopContext {
			return nil, fmt.Errorf("ace music lm: position %d past the loop table (%d)", prior+T, aceLoopContext)
		}
		if lm.write, err = lm.proj.Forward(h); err != nil {
			return nil, err
		}
		if lm.write, err = ops.Mul(lm.write, lm.scale); err != nil {
			return nil, err
		}
		rows := append([]float32(nil), lm.table.slice(prior, T)...)
		if state, err = tensor.New(rows, []int{1, T, lm.Cfg.HiddenSize}, device.CPU()); err != nil {
			return nil, err
		}
		if state, err = ops.Cast(state, h.DType()); err != nil {
			return nil, err
		}
		if state, err = state.To(h.Device()); err != nil {
			return nil, err
		}
	} else {
		if lm.write == nil {
			return nil, fmt.Errorf("ace music lm: a later core visit without the first")
		}
		state = h
	}
	retained, err := ops.Mul(state, lm.decay)
	if err != nil {
		return nil, err
	}
	if lm.orthoEps > 0 {
		v, err := ops.Cast(retained, dtype.F32)
		if err != nil {
			return nil, err
		}
		a, err := ops.Cast(lm.write, dtype.F32)
		if err != nil {
			return nil, err
		}
		va, err := ops.Mul(v, a)
		if err != nil {
			return nil, err
		}
		num, err := ops.Sum(va, ops.ReduceOptions{Axes: []int{2}, KeepDims: true})
		if err != nil {
			return nil, err
		}
		aa, err := ops.Mul(a, a)
		if err != nil {
			return nil, err
		}
		den, err := ops.Sum(aa, ops.ReduceOptions{Axes: []int{2}, KeepDims: true})
		if err != nil {
			return nil, err
		}
		eps, err := tensor.New([]float32{float32(lm.orthoEps)}, []int{1}, den.Device())
		if err != nil {
			return nil, err
		}
		if den, err = ops.Add(den, eps); err != nil {
			return nil, err
		}
		coef, err := ops.Div(num, den)
		if err != nil {
			return nil, err
		}
		ca, err := ops.Mul(coef, a)
		if err != nil {
			return nil, err
		}
		if v, err = ops.Sub(v, ca); err != nil {
			return nil, err
		}
		if retained, err = ops.Cast(v, h.DType()); err != nil {
			return nil, err
		}
	}
	return ops.Add(retained, lm.write)
}
