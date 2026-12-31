package models

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/big"
	"runtime"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/kernels/cpu"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// qwen4Ngram is the n-gram table of one per-layer embedding: each position is
// hashed with the one and the two tokens before it, each n-gram into
// heads_per_ngram rows of a prime number of buckets, and the rows are
// concatenated. The table (160 M rows, 41 GB in BF16 for Qwen4-35B-A3B) stays
// in the mapped checkpoint; a forward reads 16 rows of 128 values a token.
type qwen4Ngram struct {
	size, perOrder int   // ngram_size, heads_per_ngram
	eos            int64 // stands for what is before the text or behind an end-of-text
	mult           []int64
	primes, starts []int64 // per head: its buckets and its first row
	total          int64   // rows in use (the stored table is padded)

	shards []*tensor.Tensor // (shardRows, dim) each, BF16 or F8E4M3
	dim    int
	scale  float32 // of F8E4M3 rows; the product is rounded to BF16

	// dev describes the table for ops.NgramEmbed (the device step), nil until
	// placeQwen4Ngrams maps it; devShards are its copies on the device or in
	// pinned host memory.
	dev       *ops.NgramTable
	devShards []*tensor.Tensor
}

// newQwen4Ngram derives the hash of the index-th embedding from the config.
func newQwen4Ngram(c *Qwen4Config, vocab, index int) *qwen4Ngram {
	heads := (c.NgramSize - 1) * c.NgramHeads
	g := &qwen4Ngram{size: c.NgramSize, perOrder: c.NgramHeads, eos: c.EOS, dim: c.PLEDim / heads}
	// The first index*heads primes belong to the embeddings before this one.
	p := c.NgramBase - 1
	for h := range (index + 1) * heads {
		for p++; !big.NewInt(p).ProbablyPrime(0); p++ { // exact below 2^64
		}
		if h >= index*heads {
			g.primes = append(g.primes, p)
			g.starts = append(g.starts, g.total)
			g.total += p
		}
	}
	const gamma = 0x9E3779B97F4A7C15
	half := max(uint64(math.MaxInt64)/uint64(max(vocab, 1))/2, 1)
	for i := range c.NgramSize {
		v := uint64(c.Seed+10007*int64(index)) + gamma*uint64(i+1)
		v += gamma // splitmix64
		v = (v ^ v>>30) * 0xBF58476D1CE4E5B9
		v = (v ^ v>>27) * 0x94D049BB133111EB
		v ^= v >> 31
		g.mult = append(g.mult, int64(2*(v%half)+1))
	}
	return g
}

// ids are the table rows of the tokens after prior: heads a token.
func (g *qwen4Ngram) ids(prior, tokens []int64) []int64 {
	heads := len(g.primes)
	out := make([]int64, len(tokens)*heads)
	at := func(i int) int64 { // i counts from the first of tokens
		switch {
		case i >= 0:
			return tokens[i]
		case len(prior)+i >= 0:
			return prior[len(prior)+i]
		}
		return g.eos
	}
	for i := range tokens {
		mixed, cut := tokens[i]*g.mult[0], false
		for s := 1; s < g.size; s++ {
			t := at(i - s)
			if cut = cut || t == g.eos; cut { // no n-gram reaches over an end-of-text
				t = g.eos
			}
			mixed ^= t * g.mult[s]
			for h := (s - 1) * g.perOrder; h < s*g.perOrder; h++ {
				r := mixed % g.primes[h]
				if r < 0 {
					r += g.primes[h]
				}
				out[i*heads+h] = r + g.starts[h]
			}
		}
	}
	return out
}

// rows gathers the embeddings of T tokens from their ids as (1, T, heads *
// dim) on the host, at act. Rows are read side by side: in a cold mapping each
// is a page of its own from the disk.
func (g *qwen4Ngram) rows(ids []int64, act dtype.DType) (*tensor.Tensor, error) {
	if len(g.shards) == 0 {
		return nil, fmt.Errorf("qwen4: no n-gram table loaded")
	}
	per := int64(g.shards[0].Dim(0))
	data := make([][]byte, len(g.shards))
	for i, s := range g.shards {
		data[i] = s.Storage().CPUBytes()[s.Offset()*s.DType().Size():]
	}
	fp8 := g.shards[0].DType() == dtype.F8E4M3
	heads, dim := len(g.primes), g.dim
	es := act.Size()
	out := make([]byte, len(ids)*dim*es)
	put := func(dst []byte, i int, bits uint32) { // bits of an F32 that is a BF16 number
		if es == 2 {
			binary.LittleEndian.PutUint16(dst[2*i:], uint16(bits>>16))
		} else {
			binary.LittleEndian.PutUint32(dst[4*i:], bits)
		}
	}
	gather := func(from, to int) {
		buf := make([]float32, dim)
		for k := from; k < to; k++ {
			src, r := data[ids[k]/per], int(ids[k]%per)
			dst := out[k*dim*es:]
			if fp8 {
				cpu.F8Row(src[r*dim:(r+1)*dim], buf, g.scale)
				for i, v := range buf {
					put(dst, i, math.Float32bits(bf16RoundF32(v)))
				}
				continue
			}
			row := src[2*r*dim : 2*(r+1)*dim]
			if es == 2 {
				copy(dst, row)
				continue
			}
			for i := range dim {
				put(dst, i, uint32(binary.LittleEndian.Uint16(row[2*i:]))<<16)
			}
		}
	}
	workers := min(runtime.GOMAXPROCS(0), len(ids)/heads+1)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			gather(w*len(ids)/workers, (w+1)*len(ids)/workers)
		}()
	}
	wg.Wait()
	runtime.KeepAlive(g.shards)
	return tensor.FromBytes(out, act, []int{1, len(ids) / heads, heads * dim}, device.CPU())
}

// load takes the table under p ("...ngram_embedding.") and the hash constants
// beside it, which must be the ones derived from the config.
func (g *qwen4Ngram) load(hf map[string]*tensor.Tensor, p string, parts int) error {
	stored := func(name string, want []int64) error {
		t := hf[p+name]
		if t == nil {
			return nil // derived anyway
		}
		delete(hf, p+name)
		got, err := tensor.ToSlice[int64](t)
		if err != nil {
			return fmt.Errorf("%s%s: %w", p, name, err)
		}
		for i := range want {
			if len(got) != len(want) || got[i] != want[i] {
				return fmt.Errorf("%s%s is %v, the config gives %v", p, name, got, want)
			}
		}
		return nil
	}
	if err := stored("layer_multipliers", g.mult); err != nil {
		return err
	}
	if err := stored("ngram_heads_vocab_sizes", g.primes); err != nil {
		return err
	}
	if err := stored("ngram_heads_offsets", g.starts); err != nil {
		return err
	}
	rows := int64(0)
	for i := range parts {
		name := fmt.Sprintf("%sngram_embedding.shard_%d.weight", p, i)
		t := hf[name]
		if t == nil {
			return fmt.Errorf("LoadQwen35FromHF: missing tensor %q", name)
		}
		delete(hf, name)
		if t.Rank() != 2 || t.Dim(1) != g.dim || !t.IsContiguous() || t.DType() != dtype.BF16 && t.DType() != dtype.F8E4M3 ||
			i > 0 && (t.DType() != g.shards[0].DType() || t.Dim(0) != g.shards[0].Dim(0)) {
			return fmt.Errorf("%s: %v %v, want BF16 or F8E4M3 rows of %d, as many in every shard", name, t.DType(), t.Shape(), g.dim)
		}
		g.shards = append(g.shards, t)
		rows += int64(t.Dim(0))
	}
	if rows < g.total {
		return fmt.Errorf("%sngram_embedding: %d rows for %d buckets", p, rows, g.total)
	}
	if g.shards[0].DType() == dtype.F8E4M3 {
		name := p + "ngram_embedding.weight_scale"
		t := hf[name]
		if t == nil || t.DType() != dtype.BF16 && t.DType() != dtype.F32 || t.NumElements() != 1 {
			return fmt.Errorf("LoadQwen35FromHF: %s: want one BF16 or F32 scale for the FP8 table", name)
		}
		delete(hf, name)
		delete(hf, p+"ngram_embedding.input_scale") // a Model Optimizer FP8 table's, unused by a lookup
		b := t.Storage().CPUBytes()[t.Offset()*t.DType().Size():]
		if t.DType() == dtype.F32 {
			g.scale = math.Float32frombits(binary.LittleEndian.Uint32(b))
		} else {
			g.scale = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b)) << 16)
		}
		runtime.KeepAlive(t) // deleted from hf above; b may be its mapped bytes
	}
	return nil
}
