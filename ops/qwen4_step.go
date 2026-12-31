package ops

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Device-side bookkeeping of Qwen4's decode step (models/qwen4_step.go): the
// integer work that the eager step does on the host from the position (which
// blocks of the indexer are complete, which rows to gather) and the hashed
// n-gram lookup, here read from device tensors so that one step issues the
// same launches at every position and captures into a CUDA graph. CUDA has
// kernels (src/qwen4.cu); the CPU computes the same in Go. Other devices have
// neither: the models keep their host-side path there.

// BlockStep is the bookkeeping of the indexer at position pos[0] (I64 (1,))
// with blocks of r tokens over n blocks of capacity: the rows (r,) I64 of the
// block that holds pos, its first position (1,) and its index (1,), and an
// F32 mask (n,) that is 0 on the blocks complete at pos (index < (pos+1)/r)
// and -inf on the others.
func BlockStep(pos *tensor.Tensor, r, n int) (rows, start, block, mask *tensor.Tensor, err error) {
	dev := pos.Device()
	if err := checkPos(pos, dev); err != nil {
		return nil, nil, nil, nil, fmt.Errorf("BlockStep: %w", err)
	}
	if r <= 0 || n <= 0 {
		return nil, nil, nil, nil, fmt.Errorf("BlockStep: blocks of %d, %d of them", r, n)
	}
	if rows, err = tensor.Empty(dtype.I64, []int{r}, dev); err != nil {
		return
	}
	if start, err = tensor.Empty(dtype.I64, []int{1}, dev); err != nil {
		return
	}
	if block, err = tensor.Empty(dtype.I64, []int{1}, dev); err != nil {
		return
	}
	if mask, err = tensor.Empty(dtype.F32, []int{n}, dev); err != nil {
		return
	}
	if pos, err = ensureContig(pos); err != nil {
		return
	}
	if k, lerr := registry.Lookup(registry.Key{Op: "block_step", Dev: dev.Kind(), DType: dtype.I64}); lerr == nil {
		err = k(&registry.Context{Inputs: []*tensor.Tensor{pos, rows, start, block}, Output: mask, Attrs: map[string]any{"r": r}})
		return
	}
	if !device.IsCPU(dev) {
		return nil, nil, nil, nil, fmt.Errorf("BlockStep: no kernel on %v", dev)
	}
	p := hostI64(pos)[0]
	b := p / int64(r)
	rs := hostI64(rows)
	for i := range rs {
		rs[i] = b*int64(r) + int64(i)
	}
	hostI64(start)[0], hostI64(block)[0] = b*int64(r), b
	m := hostF32(mask)
	done := (p + 1) / int64(r)
	for i := range m {
		if int64(i) < done {
			m[i] = 0
		} else {
			m[i] = float32(math.Inf(-1))
		}
	}
	return rows, start, block, mask, nil
}

// SparseBlockRows are the rows to gather for one sparse decode query at
// pos[0], from a key / value view of heads × n blocks of r positions (head h's
// block b at row h·n + b): per head the k blocks of pick (I64, k values) and
// then the query's own unfinished block, (heads·(k+1),) I64. last (1,) I64 is
// the index of the last position to attend to in the gathered k·r + r: the
// own block holds (pos+1) mod r of them.
func SparseBlockRows(pick, pos *tensor.Tensor, r, n, heads int) (rows, last *tensor.Tensor, err error) {
	dev := pos.Device()
	if err := checkPos(pos, dev); err != nil {
		return nil, nil, fmt.Errorf("SparseBlockRows: %w", err)
	}
	if pick.DType() != dtype.I64 || !pick.Device().SameAs(dev) {
		return nil, nil, fmt.Errorf("SparseBlockRows: picks %v on %v", pick.DType(), pick.Device())
	}
	k := pick.NumElements()
	if rows, err = tensor.Empty(dtype.I64, []int{heads * (k + 1)}, dev); err != nil {
		return
	}
	if last, err = tensor.Empty(dtype.I64, []int{1}, dev); err != nil {
		return
	}
	if pick, err = ensureContig(pick); err != nil {
		return
	}
	if pos, err = ensureContig(pos); err != nil {
		return
	}
	if kern, lerr := registry.Lookup(registry.Key{Op: "sparse_block_rows", Dev: dev.Kind(), DType: dtype.I64}); lerr == nil {
		err = kern(&registry.Context{Inputs: []*tensor.Tensor{pick, pos, last}, Output: rows, Attrs: map[string]any{"r": r, "n": n, "heads": heads}})
		return
	}
	if !device.IsCPU(dev) {
		return nil, nil, fmt.Errorf("SparseBlockRows: no kernel on %v", dev)
	}
	p, ps, rs := hostI64(pos)[0], hostI64(pick), hostI64(rows)
	own := min((p+1)/int64(r), int64(n-1))
	for h := range heads {
		for j := range k {
			rs[h*(k+1)+j] = int64(h*n) + ps[j]
		}
		rs[h*(k+1)+k] = int64(h*n) + own
	}
	hostI64(last)[0] = int64(k*r) + (p+1)%int64(r) - 1
	return rows, last, nil
}

// NgramTable is a hashed n-gram embedding table as Qwen4's per-layer
// embeddings have it (models/qwen4_ngram.go): the n-grams of size 2 to Size
// ending at a token are mixed with multipliers, each order hashed into
// PerOrder heads of a prime number of buckets, and the heads' rows (Dim
// values each, BF16, or F8E4M3 times Scale and rounded to BF16) concatenated.
// A token equal to EOS, and everything before it or before the text, counts
// as EOS.
type NgramTable struct {
	Size, PerOrder, Dim int
	EOS                 int64
	Mult                []int64 // Size multipliers
	Primes, Starts      []int64 // per head: its buckets and its first row
	RowsPerShard        int64
	FP8                 bool
	Scale               float32

	// The CPU reads the shards (rows, Dim) as they are; CUDA reads Consts
	// (I64: Mult, then Primes, then Starts) and Ptrs (I64: each shard's
	// address, device or mapped host memory) on its device.
	Shards       []*tensor.Tensor
	Consts, Ptrs *tensor.Tensor
}

// Heads is the number of rows a token takes.
func (g *NgramTable) Heads() int { return len(g.Primes) }

// NgramEmbed writes the tokens tok (T values, I64) at their positions pos
// (T,) I64 of the history hist (capacity,) I64 and returns the embeddings of
// the n-grams that end at them, (1, T, heads·Dim) at act (BF16 or F32): the
// tokens before each are read from hist (written earlier, or by this call
// for the tokens before it), so every input is on the device.
func NgramEmbed(g *NgramTable, hist, tok, pos *tensor.Tensor, act dtype.DType) (*tensor.Tensor, error) {
	dev, T := hist.Device(), pos.NumElements()
	if hist.DType() != dtype.I64 || tok.DType() != dtype.I64 || pos.DType() != dtype.I64 || tok.NumElements() != T || T == 0 {
		return nil, fmt.Errorf("NgramEmbed: history %v, %d tokens %v, %d positions %v", hist.DType(), tok.NumElements(), tok.DType(), T, pos.DType())
	}
	if !tok.Device().SameAs(dev) || !pos.Device().SameAs(dev) {
		return nil, fmt.Errorf("NgramEmbed: history on %v, tokens on %v, positions on %v", dev, tok.Device(), pos.Device())
	}
	if act != dtype.BF16 && act != dtype.F32 {
		return nil, fmt.Errorf("NgramEmbed: activations %v", act)
	}
	if !hist.IsContiguous() || hist.Offset() != 0 {
		return nil, fmt.Errorf("NgramEmbed: the history must be contiguous")
	}
	heads := g.Heads()
	if heads == 0 || len(g.Mult) != g.Size || len(g.Starts) != heads || heads != (g.Size-1)*g.PerOrder {
		return nil, fmt.Errorf("NgramEmbed: %d heads for n-grams up to %d, %d a order", heads, g.Size, g.PerOrder)
	}
	var err error
	if tok, err = ensureContig(tok); err != nil {
		return nil, err
	}
	if pos, err = ensureContig(pos); err != nil {
		return nil, err
	}
	out, err := tensor.Empty(act, []int{1, T, heads * g.Dim}, dev)
	if err != nil {
		return nil, err
	}
	if k, lerr := registry.Lookup(registry.Key{Op: "ngram_embed", Dev: dev.Kind(), DType: act}); lerr == nil {
		if g.Consts == nil || g.Ptrs == nil || !g.Consts.Device().SameAs(dev) || !g.Ptrs.Device().SameAs(dev) {
			return nil, fmt.Errorf("NgramEmbed: the table is not on %v", dev)
		}
		return out, k(&registry.Context{Inputs: []*tensor.Tensor{hist, tok, pos, g.Consts, g.Ptrs}, Output: out, Attrs: map[string]any{
			"size": g.Size, "per_order": g.PerOrder, "dim": g.Dim, "eos": g.EOS, "rows_per_shard": g.RowsPerShard, "fp8": g.FP8, "scale": g.Scale}})
	}
	if !device.IsCPU(dev) {
		return nil, fmt.Errorf("NgramEmbed: no kernel on %v", dev)
	}
	h, ts, ps := hostI64(hist), hostI64(tok), hostI64(pos)
	for j, p := range ps {
		if p < 0 || p >= int64(len(h)) {
			return nil, fmt.Errorf("NgramEmbed: position %d outside a history of %d", p, len(h))
		}
		h[p] = ts[j]
	}
	ids := make([]int64, T*heads)
	for j, p := range ps {
		g.rowIDs(ids[j*heads:(j+1)*heads], h[p], func(s int) int64 {
			if p-int64(s) < 0 {
				return g.EOS
			}
			return h[p-int64(s)]
		})
	}
	return out, g.gatherCPU(ids, out)
}

// rowIDs are the table rows of the token cur, with before(s) the token s
// places before it.
func (g *NgramTable) rowIDs(dst []int64, cur int64, before func(s int) int64) {
	mixed, cut := cur*g.Mult[0], false
	for s := 1; s < g.Size; s++ {
		t := before(s)
		if cut = cut || t == g.EOS; cut { // no n-gram reaches over an end-of-text
			t = g.EOS
		}
		mixed ^= t * g.Mult[s]
		for h := (s - 1) * g.PerOrder; h < s*g.PerOrder; h++ {
			r := mixed % g.Primes[h]
			if r < 0 {
				r += g.Primes[h]
			}
			dst[h] = r + g.Starts[h]
		}
	}
}

func (g *NgramTable) gatherCPU(ids []int64, out *tensor.Tensor) error {
	if len(g.Shards) == 0 {
		return fmt.Errorf("NgramEmbed: no table on the host")
	}
	es, dim := out.DType().Size(), g.Dim
	dst := out.Storage().CPUBytes()[out.Offset()*es:]
	for k, id := range ids {
		sh, r := id/g.RowsPerShard, int(id%g.RowsPerShard)
		if sh < 0 || int(sh) >= len(g.Shards) {
			return fmt.Errorf("NgramEmbed: row %d beyond the table", id)
		}
		s := g.Shards[sh]
		src := s.Storage().CPUBytes()[s.Offset()*s.DType().Size():]
		o := dst[k*dim*es:]
		for i := range dim {
			var bits uint32
			if g.FP8 {
				bits = math.Float32bits(roundBF16(dtype.Float8(src[r*dim+i]).ToF32() * g.Scale))
			} else {
				bits = uint32(binary.LittleEndian.Uint16(src[2*(r*dim+i):])) << 16
			}
			if es == 2 {
				binary.LittleEndian.PutUint16(o[2*i:], uint16(bits>>16))
			} else {
				binary.LittleEndian.PutUint32(o[4*i:], bits)
			}
		}
	}
	runtime.KeepAlive(g) // g.Shards may be file mappings
	return nil
}

// roundBF16 rounds v to the nearest BF16 (ties to even) and back.
func roundBF16(v float32) float32 {
	bits := math.Float32bits(v)
	bits += 0x7FFF + (bits>>16)&1
	return math.Float32frombits(bits &^ 0xFFFF)
}

// hostI64 / hostF32 view a contiguous CPU tensor's elements in place.
func hostI64(t *tensor.Tensor) []int64 {
	b := t.Storage().CPUBytes()[t.Offset()*8:]
	return unsafe.Slice((*int64)(unsafe.Pointer(unsafe.SliceData(b))), t.NumElements())
}

func hostF32(t *tensor.Tensor) []float32 {
	b := t.Storage().CPUBytes()[t.Offset()*4:]
	return unsafe.Slice((*float32)(unsafe.Pointer(unsafe.SliceData(b))), t.NumElements())
}
