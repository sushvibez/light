package ops

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/shape"
	"github.com/sushvibez/light/tensor"
)

// NVFP4Weight is a stack of E matrices (N, K) in NVIDIA's NVFP4 format, as
// Model Optimizer writes it (one matrix per weight / weight_scale /
// weight_scale_2 triple):
//
//	Codes  U8      (E, N, K/2)  two E2M1 values a byte, the even column in the low nibble
//	Scales F8E4M3  (E, N, K/16) one unsigned E4M3 scale per 16 consecutive values of a row
//	Global F32     (E, N)       the matrix's weight_scale_2, per row so that stacked
//	                            matrices (gate rows over up rows) keep their own
//
// and value(e, n, k) = e2m1(code) · scale(e, n, k/16) · global(e, n). E2M1 is
// a sign bit (bit 3) over the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6. K must be
// a multiple of 16. The codes stay 4-bit on every device: CUDA multiplies them
// in registers (decode) or widens a tile at a time into BF16 for the tensor
// cores (prefill), the CPU and WebGPU kernels widen each value as they read it.
type NVFP4Weight struct {
	Codes, Scales, Global *tensor.Tensor
}

// Dims are the stack's expert count, rows and columns.
func (w NVFP4Weight) Dims() (E, N, K int) {
	if w.Codes == nil || w.Codes.Rank() != 3 {
		return 0, 0, 0
	}
	return w.Codes.Dim(0), w.Codes.Dim(1), 2 * w.Codes.Dim(2)
}

// Bytes is what the stack holds: codes, scales and row scales.
func (w NVFP4Weight) Bytes() int64 {
	E, N, K := w.Dims()
	return int64(E) * int64(N) * (int64(K)/2 + int64(K)/16 + 4)
}

// Validate checks the three tensors against each other.
func (w NVFP4Weight) Validate() error {
	E, N, K := w.Dims()
	if E == 0 || w.Scales == nil || w.Global == nil {
		return fmt.Errorf("nvfp4: codes, scales and row scales are needed, codes %v", shapeOf(w.Codes))
	}
	if w.Codes.DType() != dtype.U8 || w.Scales.DType() != dtype.F8E4M3 || w.Global.DType() != dtype.F32 {
		return fmt.Errorf("nvfp4: dtypes %v / %v / %v, want U8 / F8E4M3 / F32", w.Codes.DType(), w.Scales.DType(), w.Global.DType())
	}
	if K%16 != 0 || !w.Scales.Shape().Equal(shape.New(E, N, K/16)) || !w.Global.Shape().Equal(shape.New(E, N)) {
		return fmt.Errorf("nvfp4: codes %v, scales %v, row scales %v", w.Codes.Shape(), w.Scales.Shape(), w.Global.Shape())
	}
	d := w.Codes.Device()
	if !w.Scales.Device().SameAs(d) || !w.Global.Device().SameAs(d) {
		return fmt.Errorf("nvfp4: codes on %v, scales on %v, row scales on %v", d, w.Scales.Device(), w.Global.Device())
	}
	return nil
}

// To moves the stack to dev.
func (w NVFP4Weight) To(dev device.Device) (NVFP4Weight, error) {
	var out NVFP4Weight
	var err error
	if out.Codes, err = w.Codes.To(dev); err != nil {
		return out, err
	}
	if out.Scales, err = w.Scales.To(dev); err != nil {
		return out, err
	}
	out.Global, err = w.Global.To(dev)
	return out, err
}

// E2M1 is the value of each of the 16 NVFP4 codes.
var E2M1 = [16]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}

// DequantNVFP4 widens the stack to F32 (E, N, K) on the host, in F64 before
// the one rounding: the reference the kernels are tested against.
func DequantNVFP4(w NVFP4Weight) (*tensor.Tensor, error) {
	if err := w.Validate(); err != nil {
		return nil, err
	}
	E, N, K := w.Dims()
	codes, scales, global, err := nvfp4HostBytes(w)
	if err != nil {
		return nil, err
	}
	out := make([]float32, E*N*K)
	for r := range E * N {
		g := float64(math.Float32frombits(binary.LittleEndian.Uint32(global[4*r:])))
		for k := 0; k < K; k += 2 {
			b := codes[r*K/2+k/2]
			s := float64(dtype.Float8(scales[r*K/16+k/16]).ToF32()) * g
			out[r*K+k] = float32(float64(E2M1[b&15]) * s)
			out[r*K+k+1] = float32(float64(E2M1[b>>4]) * s)
		}
	}
	runtime.KeepAlive(w) // the bytes may be its tensors' file mappings
	return tensor.New(out, []int{E, N, K}, device.CPU())
}

// nvfp4HostBytes are the stack's three buffers on the host, read in place
// for host tensors: keep w alive while they are used.
func nvfp4HostBytes(w NVFP4Weight) (codes, scales, global []byte, err error) {
	get := func(t *tensor.Tensor) ([]byte, error) {
		h, err := t.To(device.CPU())
		if err != nil {
			return nil, err
		}
		if h, err = h.Contiguous(); err != nil {
			return nil, err
		}
		b := h.Storage().CPUBytes()
		off := h.Offset() * h.DType().Size()
		return b[off : off+h.NumElements()*h.DType().Size()], nil
	}
	if codes, err = get(w.Codes); err != nil {
		return
	}
	if scales, err = get(w.Scales); err != nil {
		return
	}
	global, err = get(w.Global)
	return
}

// MoEGemmNVFP4 is MoEGemm with NVFP4 expert weights:
//
//	out[p, :] = w(p) · x[row(p), :] @ dequant(weights[expert(p)])ᵀ
//
// x is F32 or BF16 (rows, K), one row per token (T·topk = M pairs) or one per
// pair; the output is (M, N) at x's dtype, F32 accumulation. The routing stays
// on the device (graph-safe on CUDA). A device without a kernel for x's dtype
// runs its F32 kernel on a widened copy.
func MoEGemmNVFP4(x *tensor.Tensor, w NVFP4Weight, routing *MoERouting, topkWeights *tensor.Tensor, topk int) (*tensor.Tensor, error) {
	if err := w.Validate(); err != nil {
		return nil, fmt.Errorf("moe_gemm_nvfp4: %w", err)
	}
	if x.Rank() != 2 || (x.DType() != dtype.F32 && x.DType() != dtype.BF16) {
		return nil, fmt.Errorf("moe_gemm_nvfp4: x must be F32 or BF16 (rows, K), got %v %v", x.DType(), x.Shape())
	}
	E, N, K := w.Dims()
	if x.Dim(1) != K {
		return nil, fmt.Errorf("moe_gemm_nvfp4: x K %d != weights K %d", x.Dim(1), K)
	}
	dev := x.Device()
	if !dev.SameAs(w.Codes.Device()) || !dev.SameAs(routing.SortedPairs.Device()) {
		return nil, fmt.Errorf("moe_gemm_nvfp4: x on %v, weights on %v, routing on %v", dev, w.Codes.Device(), routing.SortedPairs.Device())
	}
	key := registry.Key{Op: "moe_gemm_nvfp4", Dev: dev.Kind(), DType: x.DType()}
	if _, err := registry.Lookup(key); err != nil && x.DType() != dtype.F32 {
		xf, err := Cast(x, dtype.F32)
		if err != nil {
			return nil, err
		}
		y, err := MoEGemmNVFP4(xf, w, routing, topkWeights, topk)
		if err != nil {
			return nil, err
		}
		return Cast(y, x.DType())
	}
	M := routing.SortedPairs.Dim(0)
	if routing.SortedExpts.Dim(0) != M || routing.SortedPairs.DType() != dtype.I64 || routing.SortedExpts.DType() != dtype.I64 {
		return nil, fmt.Errorf("moe_gemm_nvfp4: routing must hold M I64 pair ids and M I64 expert ids")
	}
	var rowPerPair bool
	switch x.Dim(0) {
	case M:
		rowPerPair = true
	case M / topk:
	default:
		return nil, fmt.Errorf("moe_gemm_nvfp4: x rows %d must be M=%d (per pair) or M/topk=%d (per token)", x.Dim(0), M, M/topk)
	}
	if topkWeights != nil && (topkWeights.DType() != dtype.F32 || topkWeights.NumElements() != M || !topkWeights.Device().SameAs(dev)) {
		return nil, fmt.Errorf("moe_gemm_nvfp4: topkWeights must be F32 with %d elements on %v", M, dev)
	}
	ins := []*tensor.Tensor{x, w.Codes, w.Scales, w.Global, routing.SortedPairs, routing.SortedExpts}
	for i, t := range ins {
		c, err := ensureContig(t)
		if err != nil {
			return nil, err
		}
		ins[i] = c
	}
	counts, err := tensor.Zeros(dtype.I32, []int{E}, dev)
	if err != nil {
		return nil, err
	}
	offsets, err := tensor.Zeros(dtype.I32, []int{E + 1}, dev)
	if err != nil {
		return nil, err
	}
	tiles, err := tensor.Zeros(dtype.I32, []int{E + 1}, dev)
	if err != nil {
		return nil, err
	}
	ins = append(ins, counts, offsets, tiles)
	if topkWeights != nil {
		tw, err := ensureContig(topkWeights)
		if err != nil {
			return nil, err
		}
		ins = append(ins, tw)
	}
	out, err := tensor.Zeros(x.DType(), []int{M, N}, dev)
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(key)
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{
		Inputs: ins,
		Output: out,
		Attrs:  map[string]any{"topk": topk, "row_per_pair": rowPerPair},
	}); err != nil {
		return nil, err
	}
	return out, nil
}

// MoENVFP4 runs a routed gated-MLP expert block whose experts are NVFP4: x
// (T, H) F32 or BF16, gateUp (E, 2I, H) with the gate rows over the up rows,
// down (E, H, I), the routing from the model's router and act for the gate.
// The same two grouped GEMMs as SparseMoE's dense experts, with the codes
// widened inside them; nothing leaves the device. Returns (T, H) at x's dtype.
func MoENVFP4(x *tensor.Tensor, gateUp, down NVFP4Weight, route *MoERouting, topk int,
	act func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	_, I2, H := gateUp.Dims()
	_, Hd, I := down.Dims()
	if I2 != 2*I || Hd != H || x.Rank() != 2 || x.Dim(1) != H {
		return nil, fmt.Errorf("ops.MoENVFP4: x %v, gate-up %v, down %v", x.Shape(), shapeOf(gateUp.Codes), shapeOf(down.Codes))
	}
	gu, err := MoEGemmNVFP4(x, gateUp, route, nil, topk) // (M, 2I)
	if err != nil {
		return nil, err
	}
	g, err := gu.Narrow(1, 0, I)
	if err == nil {
		g, err = g.Contiguous()
	}
	if err == nil {
		g, err = act(g)
	}
	if err != nil {
		return nil, err
	}
	u, err := gu.Narrow(1, I, I)
	if err != nil {
		return nil, err
	}
	h, err := Mul(g, u) // (M, I)
	if err != nil {
		return nil, err
	}
	y, err := MoEGemmNVFP4(h, down, route, route.Weights, topk) // (M, H), routing-weighted
	if err != nil {
		return nil, err
	}
	return MoECombine(y, topk)
}

// NVFP4FusedMaxPairs is the most routed pairs MoENVFP4SiLU runs through the
// fused decode kernels.
const NVFP4FusedMaxPairs = 64

// MoENVFP4Fused reports whether MoENVFP4SiLU fuses M routed pairs of x's
// dtype dt on dev: it then needs only the routing's TopKIDs and Weights
// (MoERouteTopK), not the sorted pairs.
func MoENVFP4Fused(dev device.Device, M int, dt dtype.DType) bool {
	if M > NVFP4FusedMaxPairs || M == 0 {
		return false
	}
	_, e1 := registry.Lookup(registry.Key{Op: "moe_nvfp4_swiglu", Dev: dev.Kind(), DType: dt})
	_, e2 := registry.Lookup(registry.Key{Op: "moe_nvfp4_down_sum", Dev: dev.Kind(), DType: dt})
	return e1 == nil && e2 == nil
}

// MoENVFP4SiLU is MoENVFP4 with SiLU as the gate's activation. Where
// MoENVFP4Fused holds it is two launches: the gate and up rows of each pair
// with silu(gate) · up, then each token's down rows over its slots, times
// their routing weights and summed. The dot products and roundings are the
// unfused ops'. Otherwise it is MoENVFP4 (the routing must have its sorted
// pairs then).
func MoENVFP4SiLU(x *tensor.Tensor, gateUp, down NVFP4Weight, route *MoERouting, topk int) (*tensor.Tensor, error) {
	_, I2, H := gateUp.Dims()
	_, Hd, I := down.Dims()
	if I2 != 2*I || Hd != H || x.Rank() != 2 || x.Dim(1) != H {
		return nil, fmt.Errorf("ops.MoENVFP4SiLU: x %v, gate-up %v, down %v", x.Shape(), shapeOf(gateUp.Codes), shapeOf(down.Codes))
	}
	T, dev := x.Dim(0), x.Device()
	if !MoENVFP4Fused(dev, T*topk, x.DType()) {
		if route.SortedPairs == nil {
			return nil, fmt.Errorf("ops.MoENVFP4SiLU: %d pairs do not fuse on %v and the routing is not sorted", T*topk, dev)
		}
		return MoENVFP4(x, gateUp, down, route, topk, SiLU)
	}
	if err := gateUp.Validate(); err != nil {
		return nil, err
	}
	if err := down.Validate(); err != nil {
		return nil, err
	}
	if !dev.SameAs(gateUp.Codes.Device()) || !dev.SameAs(down.Codes.Device()) || !dev.SameAs(route.TopKIDs.Device()) {
		return nil, fmt.Errorf("ops.MoENVFP4SiLU: x on %v, weights on %v / %v, routing on %v", dev, gateUp.Codes.Device(), down.Codes.Device(), route.TopKIDs.Device())
	}
	if route.TopKIDs.NumElements() != T*topk || route.Weights.NumElements() != T*topk || route.TopKIDs.DType() != dtype.I64 || route.Weights.DType() != dtype.F32 {
		return nil, fmt.Errorf("ops.MoENVFP4SiLU: routing of %d ids / %d weights for %d pairs", route.TopKIDs.NumElements(), route.Weights.NumElements(), T*topk)
	}
	ins := []*tensor.Tensor{x, gateUp.Codes, gateUp.Scales, gateUp.Global, route.TopKIDs}
	for i, t := range ins {
		c, err := ensureContig(t)
		if err != nil {
			return nil, err
		}
		ins[i] = c
	}
	h, err := tensor.Empty(x.DType(), []int{T * topk, I}, dev)
	if err != nil {
		return nil, err
	}
	k, err := registry.Lookup(registry.Key{Op: "moe_nvfp4_swiglu", Dev: dev.Kind(), DType: x.DType()})
	if err != nil {
		return nil, err
	}
	if err := k(&registry.Context{Inputs: ins, Output: h, Attrs: map[string]any{"topk": topk}}); err != nil {
		return nil, err
	}
	w, err := ensureContig(route.Weights)
	if err != nil {
		return nil, err
	}
	ins = []*tensor.Tensor{h, down.Codes, down.Scales, down.Global, ins[4], w}
	for i, t := range ins[1:4] {
		if ins[i+1], err = ensureContig(t); err != nil {
			return nil, err
		}
	}
	out, err := tensor.Empty(x.DType(), []int{T, H}, dev)
	if err != nil {
		return nil, err
	}
	if k, err = registry.Lookup(registry.Key{Op: "moe_nvfp4_down_sum", Dev: dev.Kind(), DType: x.DType()}); err != nil {
		return nil, err
	}
	if err := k(&registry.Context{Inputs: ins, Output: out, Attrs: map[string]any{"topk": topk}}); err != nil {
		return nil, err
	}
	return out, nil
}

// QuantizeNVFP4 rounds w (E, N, K) F32 on the host to NVFP4 with one global
// scale a matrix (global[e], positive; 0 picks amax / (6 · 448)) by Model
// Optimizer's rule: per 16 values the E4M3 scale amax / 6 / global, then each
// value to the nearest E2M1 code (ties to the even code). For tests and
// converters.
func QuantizeNVFP4(w *tensor.Tensor, global []float32) (NVFP4Weight, error) {
	if w.Rank() != 3 || w.DType() != dtype.F32 || w.Dim(2)%16 != 0 {
		return NVFP4Weight{}, fmt.Errorf("QuantizeNVFP4: want F32 (E, N, K) with K a multiple of 16, got %v %v", w.DType(), w.Shape())
	}
	E, N, K := w.Dim(0), w.Dim(1), w.Dim(2)
	if len(global) != E {
		return NVFP4Weight{}, fmt.Errorf("QuantizeNVFP4: %d global scales for %d matrices", len(global), E)
	}
	h, err := w.To(device.CPU())
	if err == nil {
		h, err = h.Contiguous()
	}
	if err != nil {
		return NVFP4Weight{}, err
	}
	src := tensor.MustSlice[float32](h)
	codes, scales, gl := make([]byte, E*N*K/2), make([]byte, E*N*K/16), make([]float32, E*N)
	for e := range E {
		g := global[e]
		if g <= 0 {
			var amax float32
			for _, v := range src[e*N*K : (e+1)*N*K] {
				amax = max(amax, float32(math.Abs(float64(v))))
			}
			if g = amax / (6 * 448); g == 0 {
				g = 1
			}
		}
		for n := range N {
			r := e*N + n
			gl[r] = g
			for b := range K / 16 {
				blk := src[r*K+b*16 : r*K+b*16+16]
				var amax float32
				for _, v := range blk {
					amax = max(amax, float32(math.Abs(float64(v))))
				}
				sc := dtype.F8FromF32(amax / 6 / g)
				scales[r*K/16+b] = byte(sc)
				s := float64(sc.ToF32()) * float64(g)
				for j, v := range blk {
					c := byte(0)
					if s > 0 {
						c = nearestE2M1(float64(v) / s)
					}
					at := r*K/2 + b*8 + j/2
					if j%2 == 0 {
						codes[at] |= c
					} else {
						codes[at] |= c << 4
					}
				}
			}
		}
	}
	var out NVFP4Weight
	if out.Codes, err = tensor.FromBytes(codes, dtype.U8, []int{E, N, K / 2}, device.CPU()); err != nil {
		return out, err
	}
	if out.Scales, err = tensor.FromBytes(scales, dtype.F8E4M3, []int{E, N, K / 16}, device.CPU()); err != nil {
		return out, err
	}
	out.Global, err = tensor.New(gl, []int{E, N}, device.CPU())
	return out, err
}

// nearestE2M1 is the code of the E2M1 value nearest v (ties to the even
// mantissa, as round-to-nearest-even does), saturating at ±6.
func nearestE2M1(v float64) byte {
	sign := byte(0)
	if v < 0 || (v == 0 && math.Signbit(v)) {
		sign, v = 8, -v
	}
	best, bd := byte(0), math.Inf(1)
	for c := byte(0); c < 8; c++ {
		d := math.Abs(v - float64(E2M1[c]))
		if d < bd || d == bd && c%2 == 0 {
			best, bd = c, d
		}
	}
	return sign | best
}
