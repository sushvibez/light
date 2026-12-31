package models

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// NVFP4 checkpoints from NVIDIA Model Optimizer (quant_method "modelopt",
// e.g. RadixArk/Qwen4-35B-A3B-NVFP4): each quantized linear has
//
//	weight          U8      (N, K/2)  two E2M1 codes a byte, the even column in the low nibble
//	weight_scale    F8E4M3  (N, K/16) one scale per 16 values of a row
//	weight_scale_2  F32     ()        the tensor's global scale
//	input_scale     F32     ()        a static activation scale for W4A4 kernels
//
// and W = e2m1 · weight_scale · weight_scale_2. Routed experts stay 4-bit
// (nn.SparseMoE.GateUpFP4 / DownFP4) with activations in 16 or 32 bits:
// input_scale is not used, as Basalt's decode does not use 4-bit
// activations either. Other quantized linears are widened at load.

// parseModelOpt reads a modelopt quantization_config: whether it is one, and
// an error for an algorithm the loaders do not take (NVFP4 with groups of
// 16, and FP8 per-tensor tables, are).
func parseModelOpt(raw json.RawMessage) (bool, error) {
	if len(raw) == 0 {
		return false, nil
	}
	var q struct {
		QuantMethod string `json:"quant_method"`
		QuantAlgo   string `json:"quant_algo"`
		Layers      map[string]struct {
			QuantAlgo string `json:"quant_algo"`
			GroupSize int    `json:"group_size"`
		} `json:"quantized_layers"`
		Groups map[string]struct {
			Weights struct {
				NumBits   int    `json:"num_bits"`
				Type      string `json:"type"`
				GroupSize *int   `json:"group_size"`
			} `json:"weights"`
		} `json:"config_groups"`
	}
	if json.Unmarshal(raw, &q) != nil || q.QuantMethod != "modelopt" {
		return false, nil
	}
	switch q.QuantAlgo {
	case "NVFP4", "MIXED_PRECISION", "":
	default:
		return true, fmt.Errorf("modelopt quant_algo %q not supported; NVFP4 is", q.QuantAlgo)
	}
	for name, l := range q.Layers {
		switch {
		case l.QuantAlgo == "NVFP4" && (l.GroupSize == 16 || l.GroupSize == 0):
		case l.QuantAlgo == "FP8" && strings.Contains(name, "ngram_embedding"):
		default:
			return true, fmt.Errorf("modelopt: %s is %s (group %d); NVFP4 in groups of 16 is supported", name, l.QuantAlgo, l.GroupSize)
		}
	}
	for name, g := range q.Groups {
		w := g.Weights
		if !(w.NumBits == 4 && w.Type == "float" && (w.GroupSize == nil || *w.GroupSize == 16)) && !(w.NumBits == 8 && w.Type == "float") {
			return true, fmt.Errorf("modelopt: config group %s has %d-bit %s weights", name, w.NumBits, w.Type)
		}
	}
	return true, nil
}

// nvfp4Module reports whether mod is stored as NVFP4.
func nvfp4Module(hf map[string]*tensor.Tensor, mod string) bool {
	return hf[mod+".weight_scale_2"] != nil && hf[mod+".weight_scale"] != nil
}

// nvfp4Part is one quantized matrix on the host, as the checkpoint has it.
// codes and scales may point into a memory-mapped checkpoint file, which is
// unmapped once no tensor on it is left: src keeps the tensors they come
// from alive (runtime.KeepAlive(p.src) after the last use of the bytes).
type nvfp4Part struct {
	codes, scales []byte // (N, K/2), (N, K/16)
	global        float32
	N, K          int
	src           []*tensor.Tensor
}

// takeNVFP4 removes mod's tensors from hf and returns them.
func takeNVFP4(hf map[string]*tensor.Tensor, mod string) (nvfp4Part, error) {
	w, s, g := hf[mod+".weight"], hf[mod+".weight_scale"], hf[mod+".weight_scale_2"]
	if w == nil || s == nil || g == nil || w.Rank() != 2 || s.Rank() != 2 || w.DType() != dtype.U8 && w.DType() != dtype.I8 ||
		s.DType() != dtype.F8E4M3 || g.NumElements() != 1 || 2*w.Dim(1)%16 != 0 || s.Dim(0) != w.Dim(0) || s.Dim(1) != 2*w.Dim(1)/16 {
		return nvfp4Part{}, fmt.Errorf("%s: want NVFP4 weight (N, K/2) U8, weight_scale (N, K/16) F8E4M3 and a weight_scale_2, got %v %v / %v %v",
			mod, dtypeOf(w), shapeOrNil(w), dtypeOf(s), shapeOrNil(s))
	}
	for _, n := range []string{".weight", ".weight_scale", ".weight_scale_2", ".input_scale"} {
		delete(hf, mod+n)
	}
	gv, err := scalarF32(g)
	if err != nil {
		return nvfp4Part{}, fmt.Errorf("%s.weight_scale_2: %w", mod, err)
	}
	return nvfp4Part{codes: hostBytes(w), scales: hostBytes(s), global: gv, N: w.Dim(0), K: 2 * w.Dim(1), src: []*tensor.Tensor{w, s}}, nil
}

func dtypeOf(t *tensor.Tensor) any {
	if t == nil {
		return "missing"
	}
	return t.DType()
}

func shapeOrNil(t *tensor.Tensor) any {
	if t == nil {
		return nil
	}
	return t.Shape()
}

// hostBytes are a host tensor's bytes (a copy when it is not contiguous).
//
// The bytes are read in place and may be a file mapping that t's storage
// releases: callers keep t alive (runtime.KeepAlive, or nvfp4Part.src)
// while they use them.
func hostBytes(t *tensor.Tensor) []byte {
	if !t.IsContiguous() {
		c, err := t.Contiguous()
		if err != nil {
			panic(err)
		}
		t = c
	}
	es := t.DType().Size()
	b := t.Storage().CPUBytes()
	return b[t.Offset()*es : (t.Offset()+t.NumElements())*es]
}

// widenNVFP4 is part at dt (N, K) on the host, each value e2m1 · scale ·
// global rounded once.
func widenNVFP4(p nvfp4Part, dt dtype.DType) (*tensor.Tensor, error) {
	out := make([]float32, p.N*p.K)
	for r := range p.N {
		for k := 0; k < p.K; k += 2 {
			b := p.codes[r*p.K/2+k/2]
			s := float64(dtype.Float8(p.scales[r*p.K/16+k/16]).ToF32()) * float64(p.global)
			out[r*p.K+k] = float32(float64(ops.E2M1[b&15]) * s)
			out[r*p.K+k+1] = float32(float64(ops.E2M1[b>>4]) * s)
		}
	}
	runtime.KeepAlive(p.src)
	t, err := tensor.New(out, []int{p.N, p.K}, device.CPU())
	if err != nil || dt == dtype.F32 {
		return t, err
	}
	return ops.Cast(t, dt)
}

// stackNVFP4 stacks per-expert row groups (each expert: its parts' rows in
// order, e.g. gate then up) into one host NVFP4Weight (E, N, K).
func stackNVFP4(parts [][]nvfp4Part) (ops.NVFP4Weight, error) {
	E := len(parts)
	N, K := 0, parts[0][0].K
	for _, p := range parts[0] {
		N += p.N
	}
	codes, scales, global := make([]byte, 0, E*N*K/2), make([]byte, 0, E*N*K/16), make([]byte, 0, 4*E*N)
	for e, ps := range parts {
		n := 0
		for _, p := range ps {
			if p.K != K {
				return ops.NVFP4Weight{}, fmt.Errorf("expert %d: widths %d and %d", e, p.K, K)
			}
			n += p.N
			codes = append(codes, p.codes...)
			scales = append(scales, p.scales...)
			runtime.KeepAlive(p.src)
			for range p.N {
				global = binary.LittleEndian.AppendUint32(global, math.Float32bits(p.global))
			}
		}
		if n != N {
			return ops.NVFP4Weight{}, fmt.Errorf("expert %d: %d rows, expert 0 %d", e, n, N)
		}
	}
	var w ops.NVFP4Weight
	var err error
	if w.Codes, err = tensor.FromBytes(codes, dtype.U8, []int{E, N, K / 2}, device.CPU()); err != nil {
		return w, err
	}
	if w.Scales, err = tensor.FromBytes(scales, dtype.F8E4M3, []int{E, N, K / 16}, device.CPU()); err != nil {
		return w, err
	}
	w.Global, err = tensor.FromBytes(global, dtype.F32, []int{E, N}, device.CPU())
	return w, err
}

// loadQwen35ExpertsNVFP4 installs a layer's per-expert NVFP4 experts
// (experts.{e}.{gate,up,down}_proj) as nn.SparseMoE.GateUpFP4 / DownFP4,
// placed by placeNVFP4.
func loadQwen35ExpertsNVFP4(moe *nn.SparseMoE, hf map[string]*tensor.Tensor, p string, dev device.Device) error {
	E := moe.Gate.OutFeatures()
	gu, dn := make([][]nvfp4Part, E), make([][]nvfp4Part, E)
	for e := range E {
		pe := p + "experts." + strconv.Itoa(e) + "."
		g, err := takeNVFP4(hf, pe+"gate_proj")
		if err != nil {
			return err
		}
		u, err := takeNVFP4(hf, pe+"up_proj")
		if err != nil {
			return err
		}
		d, err := takeNVFP4(hf, pe+"down_proj")
		if err != nil {
			return err
		}
		gu[e], dn[e] = []nvfp4Part{g, u}, []nvfp4Part{d}
	}
	gw, err := stackNVFP4(gu)
	if err != nil {
		return fmt.Errorf("%sexperts gate/up: %w", p, err)
	}
	dw, err := stackNVFP4(dn)
	if err != nil {
		return fmt.Errorf("%sexperts down: %w", p, err)
	}
	if gw.Codes.Dim(2)*2 != moe.Gate.InFeatures() || dw.Codes.Dim(1) != moe.Gate.InFeatures() || gw.Codes.Dim(1) != 2*dw.Codes.Dim(2)*2 {
		return fmt.Errorf("%sexperts: gate/up %v, down %v for hidden %d", p, gw.Codes.Shape(), dw.Codes.Shape(), moe.Gate.InFeatures())
	}
	if gw, err = placeNVFP4(gw, dev); err != nil {
		return fmt.Errorf("%sexperts gate/up: %w", p, err)
	}
	if dw, err = placeNVFP4(dw, dev); err != nil {
		return fmt.Errorf("%sexperts down: %w", p, err)
	}
	moe.GateUpFP4, moe.DownFP4 = &gw, &dw
	moe.StreamSlots = 0 // the 4-bit stack is resident (or mapped from pinned RAM), not streamed
	return nil
}

// NVFP4HostBytes counts the NVFP4 expert bytes left in pinned host memory
// because the device had no room (see placeNVFP4).
var NVFP4HostBytes atomic.Int64

// nvfp4Reserve is the device memory placeNVFP4 leaves free for everything
// loaded after the experts and for the KV cache: LIGHT_NVFP4_RESERVE_GB,
// default 4.
func nvfp4Reserve() int64 {
	gb := 4.0
	if v, err := strconv.ParseFloat(os.Getenv("LIGHT_NVFP4_RESERVE_GB"), 64); err == nil && v >= 0 {
		gb = v
	}
	return int64(gb * (1 << 30))
}

// placeNVFP4 moves a host stack to dev: into device memory while that
// leaves nvfp4Reserve free, else (CUDA) into pinned host memory that the
// kernels read over the bus (LIGHT_NVFP4_HOST=1 puts every stack there).
func placeNVFP4(w ops.NVFP4Weight, dev device.Device) (ops.NVFP4Weight, error) {
	if !device.IsCUDA(dev) {
		return w.To(dev)
	}
	host := os.Getenv("LIGHT_NVFP4_HOST") == "1"
	if !host {
		if free, ok := cudaFreeBytes(dev); ok && free-w.Bytes() < nvfp4Reserve() {
			host = true
		}
	}
	if !host {
		out, err := w.To(dev)
		if err == nil {
			return out, nil
		}
		if !strings.Contains(strings.ToLower(err.Error()), "memory") {
			return out, err
		}
	}
	out, err := pinnedNVFP4(w, dev)
	if err == nil {
		NVFP4HostBytes.Add(w.Bytes())
	}
	return out, err
}
