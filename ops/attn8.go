package ops

import (
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Attn8PV is the number format of FlashAttention8's P·V product.
type Attn8PV int

const (
	// Attn8Auto is FP8 where the device multiplies it (CUDA compute
	// capability 8.9 and newer), else F16.
	Attn8Auto Attn8PV = iota
	// Attn8F16 rounds the probabilities and the scaled values to F16.
	Attn8F16
	// Attn8FP8 rounds the probabilities (times 448) and the scaled values
	// to E4M3.
	Attn8FP8
)

func (p Attn8PV) String() string {
	switch p {
	case Attn8F16:
		return "f16"
	case Attn8FP8:
		return "fp8"
	}
	return ""
}

// Attn8Chunk is how many tokens each partial sum of k's mean covers (the
// kernels sum in this order on every device).
const Attn8Chunk = 1024

// Attn8ScratchLen is how many F32 values FlashAttention8SeqMajorInPlace's
// scratch holds for (B, S, H, 128) operands: the tokens' scales of q and of
// k (B·H, Spad each, Spad = S rounded up to 64), k's mean and v's scale per
// channel (B·H, 128 each), then partial sums (ceil(S / Attn8Chunk), B·H,
// 256), in that order.
func Attn8ScratchLen(B, S, H int) int {
	BH, spad, chunks := B*H, (S+63)/64*64, (S+Attn8Chunk-1)/Attn8Chunk
	return 2*BH*spad + 2*BH*128 + chunks*BH*256
}

// NewAttn8Scratch is a scratch for FlashAttention8SeqMajorInPlace on
// operands shaped like q, on q's device.
func NewAttn8Scratch(q *tensor.Tensor) (*tensor.Tensor, error) {
	if q.Rank() != 4 {
		return nil, fmt.Errorf("NewAttn8Scratch: want (B, S, H, D), got %v", q.Shape())
	}
	return tensor.Empty(dtype.F32, []int{Attn8ScratchLen(q.Dim(0), q.Dim(1), q.Dim(2))}, q.Device())
}

// FlashAttention8On reports whether FlashAttention8SeqMajorInPlace runs on
// dev (CUDA of compute capability 7.5 or newer; the CPU has its reference
// arithmetic, slowly).
func FlashAttention8On(dev device.Device) bool {
	_, err := registry.Lookup(registry.Key{Op: "flash_attention_8", Dev: dev.Kind(), DType: dtype.BF16})
	return err == nil
}

// FlashAttention8SeqMajorInPlace is SageAttention-style 8-bit attention,
// softmax(q·kᵀ/√128)·v without a mask, into out: q, k, v are BF16
// (B, S, H, 128) in the projections' layout and out is F32 of the same
// shape. q and k become INT8 with a scale per token (k less its mean over
// the tokens first, which leaves every softmax row as it was), QKᵀ is an
// exact INT32 product, the softmax is F32, and P·V multiplies P and
// v / (a scale per channel) in F16 or in E4M3 (pv) with F32 sums.
//
// It rewrites q, k and v in place (their contents are unspecified
// afterwards: callers pass buffers they are done with) and uses ws, a
// scratch of at least Attn8ScratchLen(B, S, H) F32 values (NewAttn8Scratch).
// kernels/cuda/src/attn8.cu runs it; kernels/cpu/attn8.go is the same
// arithmetic for tests.
func FlashAttention8SeqMajorInPlace(out, q, k, v, ws *tensor.Tensor, pv Attn8PV) error {
	if q.Rank() != 4 || q.Dim(3) != 128 || q.NumElements() == 0 {
		return fmt.Errorf("FlashAttention8SeqMajorInPlace: want BF16 (B, S, H, 128), got %v %v", q.DType(), q.Shape())
	}
	for _, t := range []*tensor.Tensor{q, k, v} {
		if !t.Shape().Equal(q.Shape()) || !plain(t, dtype.BF16, q.NumElements()) || !t.Device().SameAs(q.Device()) {
			return fmt.Errorf("FlashAttention8SeqMajorInPlace: want BF16 q, k, v of one shape on one device, got %v %v on %v", t.DType(), t.Shape(), t.Device())
		}
	}
	if !plain(out, dtype.F32, q.NumElements()) || !out.Shape().Equal(q.Shape()) || !out.Device().SameAs(q.Device()) {
		return fmt.Errorf("FlashAttention8SeqMajorInPlace: out %v %v on %v", out.DType(), out.Shape(), out.Device())
	}
	if n := Attn8ScratchLen(q.Dim(0), q.Dim(1), q.Dim(2)); ws == nil || ws.DType() != dtype.F32 || !ws.IsContiguous() || ws.Offset() != 0 ||
		ws.NumElements() < n || !ws.Device().SameAs(q.Device()) {
		return fmt.Errorf("FlashAttention8SeqMajorInPlace: want a scratch of %d F32 values on %v", n, q.Device())
	}
	if q.Dim(0)*q.Dim(2) > 65535 {
		return fmt.Errorf("FlashAttention8SeqMajorInPlace: %d batch-heads, at most 65535", q.Dim(0)*q.Dim(2))
	}
	kern, err := registry.Lookup(registry.Key{Op: "flash_attention_8", Dev: q.Device().Kind(), DType: dtype.BF16})
	if err != nil {
		return err
	}
	return kern(&registry.Context{Inputs: []*tensor.Tensor{q, k, v, ws}, Output: out,
		Attrs: map[string]any{"scale": 1.0 / math.Sqrt(128), "pv": pv.String()}})
}
