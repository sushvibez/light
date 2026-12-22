package models

import (
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// Long prompts. Materialised attention scores are heads · T · S values and
// the logits T · V, so a prompt run in one forward needs memory quadratic in
// its length: 32 heads over 16k tokens are 17 GB of BF16 scores (before the
// scaled, masked and softmaxed copies), over 64k tokens 275 GB. Prefill
// bounds both: the prompt goes through the KV cache in chunks, each with at
// most prefillScoreBudget scores per layer, and the LM head runs on the last
// position only.

// prefillScoreBudget is the most attention scores (heads · T · S) one layer
// materialises during Prefill: 2 GB in BF16, and within the int32 element
// counts GPU kernels are launched with.
const prefillScoreBudget = 1 << 30

// On CUDA each chunk's budget comes from the device memory free when it
// starts, with the allocator's cached blocks (which any allocation reuses):
// what the weights, the cache and the other buffers hold is not the scores'.
// A score takes prefillScoreBytes of it: the BF16 scores, their scaled,
// masked and softmaxed copies and the mask live side by side until a
// collection returns them (of F32 scores, half as many copies fit). The card
// keeps prefillMargin back, and an empty one gives at most 1/32 of its bytes
// (16 GB: 2^29 scores, 1 GB in BF16), as when the card's total alone sized
// the budget: then a 64k-token prompt on Qwen4-35B-A3B NVFP4 (23 GB of
// weights on a 32 GB card) ran out of memory in a chunk of 2048 tokens after
// 28k. With next to nothing free the chunks shrink to PrefillChunk's least.
const (
	prefillScoreBytes = 12
	prefillScoreMin   = 1 << 16
)

// prefillMargin is the device memory a chunk leaves free: 1/16 of the card,
// at least 512 MB.
func prefillMargin(total int) int { return max(total/16, 512<<20) }

// deviceMemory is the available (free and cached by the allocator) and total
// bytes of a CUDA dev, ok false for other devices. A variable for the tests.
var deviceMemory = func(dev device.Device) (avail, total int, ok bool) {
	if !device.IsCUDA(dev) {
		return 0, 0, false
	}
	f, t, err := device.CUDAMemInfo(dev.Ordinal())
	if err != nil || t == 0 {
		return 0, 0, false
	}
	return int(f) + int(storage.CUDAPoolCachedBytes()), int(t), true
}

// scoreBudget is the score budget of the next chunk of a prefill on dev.
func scoreBudget(dev device.Device) int {
	if avail, total, ok := deviceMemory(dev); ok {
		return budgetFor(avail, total)
	}
	return prefillScoreBudget
}

// budgetFor is the score budget with avail of a card's total bytes available.
func budgetFor(avail, total int) int {
	return max(prefillScoreMin, min(prefillScoreBudget, total/32, (avail-prefillMargin(total))/prefillScoreBytes))
}

// prefillChunkEnv is $LIGHT_PREFILL_CHUNK, a fixed chunk length in tokens
// (0: automatic; past the prompt length: one forward).
func prefillChunkEnv() int {
	n, _ := strconv.Atoi(os.Getenv("LIGHT_PREFILL_CHUNK"))
	return max(n, 0)
}

// PrefillChunk is the number of tokens the next forward of a prefill takes
// with prior positions cached and left to go: all of them when their
// heads · T · S scores fit budget, else a power of two (so the buffers
// of successive chunks share allocator size classes) of at least 64.
func PrefillChunk(heads, prior, left, budget int) int {
	if n := prefillChunkEnv(); n > 0 {
		return min(n, left)
	}
	if heads*left*(prior+left) <= budget {
		return left
	}
	n := 4096
	for n > 64 && heads*n*(prior+n) > budget {
		n /= 2
	}
	return min(n, left)
}

// longPrefiller is implemented by models whose prompt may be split: a
// forward over T > 1 tokens on a non-empty cache gives what those positions
// get in one forward over the whole prompt.
type longPrefiller interface {
	// prefillHeads is the number of attention heads per layer, or 0 when the
	// prompt must run in one forward.
	prefillHeads() int
	// wholePrefill reports whether a T-token prompt runs in one forward
	// without materialising its scores.
	wholePrefill(T int, dev device.Device) bool
	// setLastOnly makes forwards return the last position's logits only.
	setLastOnly(bool)
}

// flashChunker is a longPrefiller whose slices of a prompt attend to the
// cached keys without materialised scores.
type flashChunker interface {
	// flashChunk is the number of tokens the next forward takes with prior
	// positions cached and left to go, or 0 for PrefillChunk's.
	flashChunk(prior, left int, dev device.Device) int
}

// Prefill runs the prompt through m into cache and returns the last
// position's F32 logits (1, V) on dev. Models that cannot be split run in
// one forward, as ForwardWithCache does.
func Prefill(m CausalLM, prompt []int64, cache *KVCache, dev device.Device) (*tensor.Tensor, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("models.Prefill: empty prompt")
	}
	heads := 0
	lp, ok := m.(longPrefiller)
	if ok {
		heads = lp.prefillHeads()
		lp.setLastOnly(true)
		defer lp.setLastOnly(false)
	}
	defer profilePrefill(len(prompt), cache, dev)()
	var logits *tensor.Tensor
	for off := 0; off < len(prompt); {
		n := len(prompt) - off
		if heads > 0 && !(off == 0 && lp.wholePrefill(n, dev)) {
			chunk := 0
			if fc, ok := m.(flashChunker); ok {
				chunk = fc.flashChunk(off, n, dev)
			}
			if chunk == 0 {
				chunk = PrefillChunk(heads, off, n, scoreBudget(dev)) // what the chunks before left free
			}
			n = chunk
		}
		x, err := tensor.New(prompt[off:off+n], []int{1, n}, dev)
		if err != nil {
			return nil, err
		}
		if logits, err = m.ForwardWithCache(x, cache); err != nil {
			return nil, fmt.Errorf("tokens %d to %d of %d: %w", off, off+n, len(prompt), err)
		}
		off += n
	}
	V := m.VocabSize()
	flat, err := logits.Reshape(logits.NumElements()/V, V)
	if err != nil {
		return nil, err
	}
	row, err := flat.Narrow(0, flat.Dim(0)-1, 1)
	if err != nil {
		return nil, err
	}
	return row.Contiguous()
}

// lastPosition is the final position of h (B, T, D), as (B, 1, D).
func lastPosition(h *tensor.Tensor) (*tensor.Tensor, error) {
	if h.Dim(1) == 1 {
		return h, nil
	}
	return narrowContig(h, 1, h.Dim(1)-1, 1)
}

// chunkMask is the additive causal mask of T new tokens on prior cached
// ones, (T, prior+T), from the (T, T) causal mask on its device: every
// cached key is visible, so only zeros go before it. A long prefill needs
// one per chunk, and filling and uploading T · (prior+T) host floats each
// time would cost about as much as the chunk's attention.
func chunkMask(causal *tensor.Tensor, prior int) (*tensor.Tensor, error) {
	zeros, err := tensor.Zeros(causal.DType(), []int{causal.Dim(0), prior}, causal.Device())
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{zeros, causal}, 1)
}

func (m *Llama) setLastOnly(on bool) { m.lastOnly = on }

// prefillHeads: LongRoPE picks its factor table by the whole prompt's
// length, so an early chunk would rotate with the wrong one.
func (m *Llama) prefillHeads() int {
	if m.diffBlock > 0 || m.keyValid > 0 || m.mrope != nil {
		return 0
	}
	for _, rs := range []*RopeScaling{m.Cfg.RopeScaling, m.Cfg.SlidingRopeScaling} {
		if rs != nil && rs.Type == "longrope" {
			return 0
		}
	}
	return m.Cfg.NumHeads
}

// flashPrefillMin is the prompt length from which flash attention replaces
// materialised scores, and flashRows the positions that the layers without
// attention scores (the feed-forward, Gated DeltaNet) then run at a time.
const (
	flashPrefillMin = 1024
	flashRows       = 4096
)

// flashCard is the compute capability's major number and the memory of a CUDA
// card, ok false for other devices. A variable for the tests.
var flashCard = func(dev device.Device) (major, total int, ok bool) {
	if !device.IsCUDA(dev) {
		return 0, 0, false
	}
	major, _, err := device.CUDAComputeCapability(dev.Ordinal())
	if err != nil {
		return 0, 0, false
	}
	_, bytes, err := device.CUDAMemInfo(dev.Ordinal())
	return major, int(bytes), err == nil
}

// flashPrefillOff is LIGHT_FLASH_PREFILL=0.
func flashPrefillOff() bool { return os.Getenv("LIGHT_FLASH_PREFILL") == "0" }

// flashPrefill reports whether dev takes the causal attention of a T-token
// prompt, over heads of size headDim with scores scaled by scale, through
// ops.FlashAttentionBF16: BF16 weights and the plain 1/√d scale. It holds no
// scores, so the prompt needs no chunks. LIGHT_FLASH_PREFILL=0 or a
// LIGHT_PREFILL_CHUNK turns it off.
func flashPrefill(T int, dev device.Device, weights dtype.DType, heads, headDim int, scale float64) bool {
	if T < flashPrefillMin || flashPrefillOff() || prefillChunkEnv() != 0 ||
		weights != dtype.BF16 || math.Abs(scale*math.Sqrt(float64(headDim))-1) >= 0.004 {
		return false
	}
	major, total, ok := flashCard(dev)
	return ok && flashFits(T, heads*headDim, major, total)
}

// wholePrefill: flash attention at head dim 64 and 128, 14x faster than
// chunks at 128k tokens (Llama-3.2-1B, RTX 5090).
func (m *Llama) wholePrefill(T int, dev device.Device) bool {
	HD := m.Cfg.HeadDim
	return (HD == 64 || HD == 128) && m.Cfg.SlidingWindow == 0 && m.prefillHeads() > 0 &&
		flashPrefill(T, dev, m.Cfg.WeightDType, m.Cfg.NumHeads, HD, float64(m.scaleVal))
}

// flashFits reports whether a card of compute capability major.x with total
// bytes of memory takes a T-token flash prefill: the kernel is built for 8.0
// (BF16 tensor cores: Ampere and newer), and the queries, the keys and values
// repeated per query head and the output, about 8 BF16 tensors of T · width,
// may use a third of the card.
func flashFits(T, width, major, total int) bool {
	return major >= 8 && 8*2*T*width <= total/3
}

// byRows is f over the hidden states h (B, T, D), at most rows positions at a
// time and in order: the projections of a whole long prompt would be several
// times the size of its hidden states.
func byRows(h *tensor.Tensor, rows int, f func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	T := h.Dim(1)
	if T <= rows {
		return f(h)
	}
	var parts []*tensor.Tensor
	for off := 0; off < T; off += rows {
		part, err := narrowContig(h, 1, off, min(rows, T-off))
		if err != nil {
			return nil, err
		}
		if part, err = f(part); err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	return ops.Concat(parts, 1)
}

// flashAttend is the causal attention of a whole-prompt prefill, q (B, NH, T,
// HD) over k, v (B, KH, T, HD), without materialised scores, at q's dtype, as
// (B·NH, T, HD).
func flashAttend(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	B, NH, T, HD := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	KH := k.Dim(1)
	var err error
	if k, err = k.Contiguous(); err != nil { // views of the cache's capacity buffers
		return nil, err
	}
	if v, err = v.Contiguous(); err != nil {
		return nil, err
	}
	if k, err = repeatKV(k, NH/KH, B, KH, T, HD); err != nil {
		return nil, err
	}
	if v, err = repeatKV(v, NH/KH, B, KH, T, HD); err != nil {
		return nil, err
	}
	out, err := ops.FlashAttentionBF16(q, k, v, true)
	if err != nil {
		return nil, err
	}
	if out, err = ops.Cast(out, q.DType()); err != nil {
		return nil, err
	}
	return autograd.Reshape(out, B*NH, T, HD)
}

// flashRepeatBytes is how much of the keys and values flashAttendCached
// repeats per query head at a time (a KV head's worth at least).
const flashRepeatBytes = 512 << 20

// flashAttendCached is flashAttend for a slice of a prompt: q (B, NH, T, 128)
// over the keys and values of the cached positions and its own, k and v (B,
// KH, S, 128), as (B*NH, T, 128).
func flashAttendCached(q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	B, NH, T, HD := q.Dim(0), q.Dim(1), q.Dim(2), q.Dim(3)
	KH, S := k.Dim(1), k.Dim(2)
	g := NH / KH
	step := min(KH, max(1, flashRepeatBytes/(2*2*B*g*S*HD)))
	var parts []*tensor.Tensor
	for h := 0; h < KH; h += step {
		n := min(step, KH-h)
		qs, err := narrowContig(q, 1, h*g, n*g)
		if err != nil {
			return nil, err
		}
		kv := [2]*tensor.Tensor{k, v}
		for i := range kv {
			if kv[i], err = narrowContig(kv[i], 1, h, n); err != nil {
				return nil, err
			}
			if kv[i], err = repeatKV(kv[i], g, B, n, S, HD); err != nil {
				return nil, err
			}
		}
		out, err := ops.FlashAttentionBF16Prior(qs, kv[0], kv[1])
		if err != nil {
			return nil, err
		}
		if out, err = ops.Cast(out, q.DType()); err != nil {
			return nil, err
		}
		parts = append(parts, out)
	}
	out := parts[0]
	if len(parts) > 1 {
		var err error
		if out, err = ops.Concat(parts, 1); err != nil {
			return nil, err
		}
	}
	return autograd.Reshape(out, B*NH, T, HD)
}

func (m *Qwen35) setLastOnly(on bool) { m.lastOnly = on }

func (m *Qwen35) prefillHeads() int {
	if m.mrope != nil {
		return 0
	}
	return m.Cfg.NumHeads
}

// wholePrefill: flash attention in the full-attention layers of a text prompt,
// 2.7x faster than chunks at 128k tokens (Qwen3.5-0.8B, RTX 5060 Ti).
func (m *Qwen35) wholePrefill(T int, dev device.Device) bool {
	HD := m.Cfg.HeadDim
	if q := m.Cfg.Qwen4; q != nil && q.sparse(T) {
		return false // each query has a mask of its own
	}
	return (HD == 64 || HD == 128 || HD == 256) && m.prefillHeads() > 0 &&
		flashPrefill(T, dev, m.Cfg.WeightDType, m.Cfg.NumHeads, HD, m.attnScaleVal)
}
