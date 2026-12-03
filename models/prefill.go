package models

import (
	"fmt"
	"math"
	"os"
	"strconv"

	"light/autograd"
	"light/device"
	"light/dtype"
	"light/internal/cudart"
	"light/ops"
	"light/tensor"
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
// counts GPU kernels are launched with. The scaled, masked and softmaxed
// copies live beside them, so a CUDA card under 32 GB gets 1/32 of its bytes
// (16 GB: 2^29 scores, 1 GB in BF16).
const prefillScoreBudget = 1 << 30

func scoreBudget(dev device.Device) int {
	if device.IsCUDA(dev) {
		if _, total, err := cudart.MemInfo(); err == nil && total > 0 {
			return budgetFor(int(total))
		}
	}
	return prefillScoreBudget
}

// budgetFor is the score budget of a card with total bytes of memory.
func budgetFor(total int) int { return max(1<<27, min(prefillScoreBudget, total/32)) }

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

// Prefill runs the prompt through m into cache and returns the last
// position's F32 logits (1, V) on dev. Models that cannot be split run in
// one forward, as ForwardWithCache does.
func Prefill(m CausalLM, prompt []int64, cache *KVCache, dev device.Device) (*tensor.Tensor, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("models.Prefill: empty prompt")
	}
	heads, budget := 0, scoreBudget(dev)
	lp, ok := m.(longPrefiller)
	if ok {
		heads = lp.prefillHeads()
		lp.setLastOnly(true)
		defer lp.setLastOnly(false)
	}
	var logits *tensor.Tensor
	for off := 0; off < len(prompt); {
		n := len(prompt) - off
		if heads > 0 && !(off == 0 && lp.wholePrefill(n, dev)) {
			n = PrefillChunk(heads, off, n, budget)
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
// materialised scores, and flashFFRows the rows its feed-forward runs at a
// time.
const (
	flashPrefillMin = 1024
	flashFFRows     = 4096
)

// wholePrefill: a long prompt's causal attention runs through
// ops.FlashAttentionBF16 (BF16 weights, head dim 64 or 128, the plain 1/√d
// scale), which holds no scores, so the prompt needs no chunks: 14x faster
// than chunks at 128k tokens (Llama-3.2-1B, RTX 5090). LIGHT_FLASH_PREFILL=0
// or a LIGHT_PREFILL_CHUNK turns it off.
func (m *Llama) wholePrefill(T int, dev device.Device) bool {
	HD := m.Cfg.HeadDim
	if T < flashPrefillMin || !device.IsCUDA(dev) || os.Getenv("LIGHT_FLASH_PREFILL") == "0" || prefillChunkEnv() != 0 ||
		m.Cfg.WeightDType != dtype.BF16 || (HD != 64 && HD != 128) || m.Cfg.SlidingWindow != 0 || m.prefillHeads() == 0 ||
		math.Abs(float64(m.scaleVal)*math.Sqrt(float64(HD))-1) >= 0.004 {
		return false
	}
	major, _, err := device.CUDAComputeCapability(dev.Ordinal())
	if err != nil {
		return false
	}
	_, total, err := device.CUDAMemInfo(dev.Ordinal())
	return err == nil && flashFits(T, m.Cfg.NumHeads*HD, major, int(total))
}

// flashFits reports whether a card of compute capability major.x with total
// bytes of memory takes a T-token flash prefill: the kernel is built for 8.0
// (BF16 tensor cores: Ampere and newer), and the queries, the keys and values
// repeated per query head and the output, about 8 BF16 tensors of T · width,
// may use a third of the card.
func flashFits(T, width, major, total int) bool {
	return major >= 8 && 8*2*T*width <= total/3
}

// feedForwardRows is feedForward over at most rows positions at a time: the
// gate and up projections of a whole long prompt would be several times the
// size of its hidden states.
func (m *Llama) feedForwardRows(blk *llamaBlock, h *tensor.Tensor, rows int) (*tensor.Tensor, error) {
	T := h.Dim(1)
	if T <= rows {
		return m.feedForward(blk, h)
	}
	var parts []*tensor.Tensor
	for off := 0; off < T; off += rows {
		part, err := narrowContig(h, 1, off, min(rows, T-off))
		if err != nil {
			return nil, err
		}
		if part, err = m.feedForward(blk, part); err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	return ops.Concat(parts, 1)
}

// flashAttend is attend for a whole-prompt prefill: causal attention of q
// (B, NH, T, HD) over k, v (B, KH, T, HD) without materialised scores, at
// q's dtype, as (B·NH, T, HD).
func (m *Llama) flashAttend(q, k, v *tensor.Tensor, B, T int) (*tensor.Tensor, error) {
	NH, KH, HD := m.Cfg.NumHeads, m.Cfg.NumKVHeads, m.Cfg.HeadDim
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

func (m *Qwen35) setLastOnly(on bool) { m.lastOnly = on }

func (m *Qwen35) prefillHeads() int {
	if m.mrope != nil {
		return 0
	}
	return m.Cfg.NumHeads
}

func (m *Qwen35) wholePrefill(int, device.Device) bool { return false }
