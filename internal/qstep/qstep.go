// Package qstep is the seam between the fused decode step of the Qwen 3.5 /
// Qwen4 family (models/qwen_step.go) and its CUDA kernels
// (kernels/cuda/src/step.cu): the kernels' argument structs, field for field,
// and the launch function that kernels/cuda sets. Addresses are device ones.
package qstep

import "unsafe"

// Launch runs the kernel name over grid blocks of threads threads, with
// shared bytes of dynamic shared memory. args point to the argument values.
// It is nil in builds without CUDA.
var Launch func(name string, grid [3]int, threads, shared int, args ...unsafe.Pointer) error

// What a row of a GEMV goes through (Seg.Op).
const (
	OpNone   = 0
	OpGate   = 1 // silu(v * c)
	OpInject = 2 // 2 * sigmoid(v * c)
)

// MaxSegs is the most weights of one GEMV.
const MaxSegs = 5

// Seg is one weight (N, K) of a GEMV: BF16, or int8 with an F32 scale a row.
type Seg struct {
	W, Scale uintptr
	N, Op    int32
}

// Segs is StSegs.
type Segs [MaxSegs]Seg

// Delta is StDelta.
type Delta struct {
	P, ConvW, Conv, Rec, DtBias, NegA, Norm, Out, Save uintptr
	T, Cols, Hk, Hv, Dk, Dv, Taps, Tiled, SiLU         int32
	Eps                                                float32
}

// Attn is StAttn.
type Attn struct {
	P, Pos, QNorm, KNorm, IQNorm, IKNorm                uintptr
	Q, K, V, IQ, Raw, Keys, Score, Pick, Len, Part, Out uintptr
	T, Cols, NH, KH, HD, Cap, Rot, Gated, Splits        int32
	IH, IDim, Ratio, Budget, NKeys                      int32
	Base, Eps, Scale                                    float32
}

// SplitKeys is how many keys a block of step_attn_partial takes, ScoreKeys
// the same for step_index_score.
const SplitKeys, ScoreKeys = 64, 64

// MoE is StMoE.
type MoE struct {
	X, P, IDs, W, HS, SG, H, Out                       uintptr
	GUCodes, GUScales, GURow, DnCodes, DnScales, DnRow uintptr
	SDown, SDownScale                                  uintptr
	T, Hidden, I, Is, E, TopK, Norm, SDownI8           int32
}

// PLE is StPLE.
type PLE struct {
	P, Hid, NKey, NQuery, NConv, V, In uintptr
	Taps                               [4]uintptr
	State                              uintptr
	T, S, D, NTaps, Skip, Held, Adv    int32
	Eps                                float32
}
