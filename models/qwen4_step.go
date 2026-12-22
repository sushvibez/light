package models

import (
	"errors"
	"fmt"
	"log"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen4's decode step on the device. The eager step reads its token ids back
// to the host (for the n-gram hash), gathers the n-gram rows there and uploads
// them, writes the indexer's keys at host offsets, and picks the sparse
// attention's blocks on the host from scores it reads back: four kinds of
// host round trip a token, which a CUDA graph cannot replay. The device step
// keeps everything there:
//
//   - the token ids in a history on the device (qwen4State.hist), which the
//     n-gram lookup (ops.NgramEmbed) writes and reads; the table is in device
//     memory, or in pinned host memory that the kernel reads over the bus;
//   - the indexer's raw key appended at the device position (ops.KVAppend), and
//     the key of the block that holds it recomputed at every step from its rows
//     (ops.BlockStep's rows; a block's key is read only once it is complete);
//   - the sparse attention's blocks picked by ops.TopK over all the blocks of
//     the capacity, the incomplete ones masked, and gathered by the rows
//     ops.SparseBlockRows makes, with the attention length on the device.
//
// The launches are then the same at every position except where the budget
// starts to bind (DecodeGraph re-captures there, see decodeGraphKey), and the
// step captures. It runs on CUDA (LIGHT_QWEN4_DEVICE_STEP=0 turns it off) for
// single tokens on a prefilled cache and for speculative passes; prompts, and
// the CPU and WebGPU, keep the host path (tests run the device step on the CPU
// through q4ForceDevice).

// qwen4DeviceOff is LIGHT_QWEN4_DEVICE_STEP=0.
func qwen4DeviceOff() bool { return os.Getenv("LIGHT_QWEN4_DEVICE_STEP") == "0" }

// qwen4DeviceOK reports why the model cannot take the device step on dev
// (nil: it can).
func (m *Qwen35) qwen4DeviceOK(dev device.Device) error {
	if qwen4DeviceOff() {
		return errors.New("LIGHT_QWEN4_DEVICE_STEP=0")
	}
	if !device.IsCUDA(dev) && !(m.q4ForceDevice && device.IsCPU(dev)) {
		return fmt.Errorf("qwen4: the device step runs on CUDA, not %v", dev)
	}
	for i, b := range m.Blocks {
		if b.q4 != nil && b.q4.ple != nil && b.q4.ple.table.dev == nil {
			return fmt.Errorf("layer %d: the n-gram table is not mapped for %v (LIGHT_QWEN4_NGRAM)", i, dev)
		}
	}
	return nil
}

// qwen4OnDevice reports whether a forward over cache takes the device step:
// a text continuation of a prefilled prompt.
func (m *Qwen35) qwen4OnDevice(dev device.Device, cache *KVCache) bool {
	if m.Cfg.Qwen4 == nil || cache == nil || cache.Len == 0 || m.mrope != nil {
		return false
	}
	if st, _ := cache.State.(*qwen4State); st == nil || st.mrope {
		return false
	}
	return m.qwen4DeviceOK(dev) == nil
}

// beginQwen4Device starts a device step over the tokens tok (1, T) at the
// positions pos (T,), one (1,) tensor each in each.
func (m *Qwen35) beginQwen4Device(tok, pos *tensor.Tensor, each []*tensor.Tensor, cache *KVCache) error {
	st := cache.State.(*qwen4State)
	prior, T, r := cache.Len, tok.NumElements(), m.Cfg.Qwen4.IndexRatio
	if err := m.qwen4History(st, cache, prior+T); err != nil {
		return err
	}
	// The host learns these tokens only if it is told (decodeGraphPrepare) or
	// reads them back (hostTokens).
	st.tokens = st.tokens[:min(len(st.tokens), prior)]
	for s := range st.blocks {
		st.blocks[s] = st.blocks[s][:min(len(st.blocks[s]), (prior+r-1)/r)]
	}
	st.devN = max(st.devN, prior+T)
	m.q4 = &qwen4Pass{st: st, prior: prior, newBlock: prior / r, convIn: make([]*tensor.Tensor, len(cache.K)),
		device: true, tok: tok, pos: pos, each: each}
	return nil
}

// qwen4History sizes the token history for need positions (at least the
// cache's capacity) and puts the tokens before cache.Len on it.
func (m *Qwen35) qwen4History(st *qwen4State, cache *KVCache, need int) error {
	dev := m.device()
	need = max(need, cache.Capacity())
	if st.hist == nil || st.hist.Dim(0) < need {
		if cache.capturing {
			return fmt.Errorf("qwen4: the token history grows to %d during a capture: %w", need, errNotCapturable)
		}
		c := (need + kvCapacityStep - 1) / kvCapacityStep * kvCapacityStep
		h, err := tensor.Zeros(dtype.I64, []int{c}, dev)
		if err != nil {
			return err
		}
		if st.hist != nil && st.devN > 0 {
			n := min(st.devN, st.hist.Dim(0))
			dst, err := h.Narrow(0, 0, n)
			if err == nil {
				var src *tensor.Tensor
				if src, err = st.hist.Narrow(0, 0, n); err == nil {
					err = dst.Assign(src)
				}
			}
			if err != nil {
				return err
			}
		}
		st.hist = h
	}
	prior := cache.Len
	if st.devN >= prior {
		return nil
	}
	if cache.capturing {
		return fmt.Errorf("qwen4: %d token ids to upload during a capture: %w", prior-st.devN, errNotCapturable)
	}
	if len(st.tokens) < prior {
		return fmt.Errorf("qwen4: the token ids %d to %d are neither on the host nor on the device", len(st.tokens), prior)
	}
	src, err := tensor.New(st.tokens[st.devN:prior], []int{prior - st.devN}, dev)
	if err != nil {
		return err
	}
	dst, err := st.hist.Narrow(0, st.devN, prior-st.devN)
	if err != nil {
		return err
	}
	if err := dst.Assign(src); err != nil {
		return err
	}
	st.devN = prior
	return nil
}

// hostTokens makes st.tokens hold the first n token ids, reading back from the
// device history those that only device steps saw.
func (st *qwen4State) hostTokens(n int) error {
	have := len(st.tokens)
	if have >= n {
		return nil
	}
	if st.hist == nil || st.devN < n {
		return fmt.Errorf("qwen4: the state holds %d token ids, the cache %d", have, n)
	}
	part, err := st.hist.Narrow(0, have, n-have)
	if err == nil {
		part, err = part.To(device.CPU())
	}
	if err == nil { // on the CPU To is the view itself, at an offset
		part, err = part.Contiguous()
	}
	if err != nil {
		return err
	}
	ids, err := tensor.ToSlice[int64](part)
	if err != nil {
		return err
	}
	st.tokens = append(st.tokens, ids...)
	return nil
}

// growZeroed is buf (1, 1, capacity, dim) with at least need rows, the old
// rows kept and new ones zero (the device step reads rows it has not written
// yet: they must be finite).
func growZeroed(buf *tensor.Tensor, need, dim int, dt dtype.DType, dev device.Device, capturing bool) (*tensor.Tensor, error) {
	if buf != nil && buf.Dim(2) >= need {
		return buf, nil
	}
	if capturing {
		return nil, fmt.Errorf("qwen4: an indexer buffer grows to %d during a capture: %w", need, errNotCapturable)
	}
	c := (need + kvCapacityStep - 1) / kvCapacityStep * kvCapacityStep
	if buf != nil {
		c = max(c, 2*buf.Dim(2))
	}
	b, err := tensor.Zeros(dt, []int{1, 1, c, dim}, dev)
	if err != nil || buf == nil {
		return b, err
	}
	return b, assignNarrow(b, 0, buf.Dim(2), buf)
}

// qwen4Buffers sizes a layer's indexer buffers for kvCap positions: raw keys
// by token, keys by block.
func (m *Qwen35) qwen4Buffers(st *qwen4State, layer, kvCap int, capturing bool) error {
	q, dev, act := m.Cfg.Qwen4, m.device(), m.Cfg.activationDType()
	var err error
	if st.raw[layer], err = growZeroed(st.raw[layer], kvCap, q.IndexDim, act, dev, capturing); err != nil {
		return err
	}
	st.keys[layer], err = growZeroed(st.keys[layer], kvCap/q.IndexRatio, q.IndexDim, dtype.F32, dev, capturing)
	return err
}

// qwen4Step is what ops.BlockStep gives for one position of a forward; the
// layers share it.
type qwen4Step struct {
	rows, start, block, mask *tensor.Tensor
	blocks                   int // the mask's
}

func (p *qwen4Pass) step(j, blocks, r int) (*qwen4Step, error) {
	if p.steps == nil {
		p.steps = make([]*qwen4Step, len(p.each))
	}
	if s := p.steps[j]; s != nil && s.blocks == blocks {
		return s, nil
	}
	s := &qwen4Step{blocks: blocks}
	var err error
	if s.rows, s.start, s.block, s.mask, err = ops.BlockStep(p.each[j], r, blocks); err != nil {
		return nil, err
	}
	p.steps[j] = s
	return s, nil
}

// indexDevice is index for the device step over x (1, T, D): the raw keys go
// to the tokens' positions, the key of each one's block is recomputed, and the
// queries (1, heads, T, IndexDim) F32 are returned. kvCap is the capacity of
// the layer's key / value buffers.
func (m *Qwen35) indexDevice(blk *qwen35Block, x *tensor.Tensor, layer, kvCap int, capturing bool) (*tensor.Tensor, error) {
	q, p, act, o := m.Cfg.Qwen4, m.q4, m.Cfg.activationDType(), &iop{}
	H, dim, r, T := q.IndexHeads, q.IndexDim, q.IndexRatio, x.Dim(1)
	qk := o.lin(blk.q4.IndexQK, x)
	query := o.reshape(o.narrow(qk, 2, 0, H*dim), 1, T, H, dim)
	query = o.reshape(o.perm(query, 0, 2, 1, 3), 1, H, T, dim)
	query = o.do(func() (*tensor.Tensor, error) { return blk.q4.IndexQ.Forward(query) })
	query = o.f32(o.do(func() (*tensor.Tensor, error) { return m.rope(query, p.pos) }))
	k := o.reshape(o.narrow(qk, 2, H*dim, dim), 1, 1, T, dim)
	if o.err != nil {
		return nil, o.err
	}
	st := p.st
	if err := m.qwen4Buffers(st, layer, kvCap, capturing); err != nil {
		return nil, err
	}
	raw, keys := st.raw[layer], st.keys[layer]
	flat := o.reshape(raw, raw.Dim(2), dim)
	for j := range T {
		kj := k
		if T > 1 {
			kj = o.narrowC(k, 2, j, 1)
		}
		if o.err != nil {
			return nil, o.err
		}
		if err := ops.KVAppend(raw, raw, kj, kj, p.each[j]); err != nil {
			return nil, err
		}
		s, err := p.step(j, keys.Dim(2), r)
		if err != nil {
			return nil, err
		}
		kb := o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(flat, s.rows) })
		kb = o.cast(o.affine(o.sum(o.f32(o.reshape(kb, 1, 1, r, dim)), 2), 1/float64(r), 0), act)
		kb = o.reshape(o.do(func() (*tensor.Tensor, error) { return blk.q4.IndK.Forward(kb) }), 1, 1, 1, dim)
		kb = o.f32(o.do(func() (*tensor.Tensor, error) { return m.ropeWith(kb, s.start, nil) }))
		if o.err != nil {
			return nil, o.err
		}
		if err := ops.KVAppend(keys, keys, kb, kb, s.block); err != nil {
			return nil, err
		}
	}
	return query, nil
}

// sparseStepDevice is sparseStep for the j-th token of a device step: q (1,
// NH, 1, HD) and the indexer query (1, heads, 1, IndexDim), its key and value
// already in the cache.
func (m *Qwen35) sparseStepDevice(cache *KVCache, layer, j int, q, query *tensor.Tensor) (*tensor.Tensor, error) {
	c, p := m.Cfg.Qwen4, m.q4
	r, k := c.IndexRatio, c.IndexBudget/c.IndexRatio
	nKeys := p.st.keys[layer].Dim(2)
	s, err := m.blockScores(query, nKeys, layer) // (1, nKeys)
	if err != nil {
		return nil, err
	}
	at, err := p.step(j, nKeys, r)
	if err != nil {
		return nil, err
	}
	if s, err = ops.Add(s, at.mask); err != nil {
		return nil, err
	}
	_, pick, err := ops.TopK(s, k, true)
	if err != nil {
		return nil, err
	}
	kbuf, vbuf := cache.kBuf[layer], cache.vBuf[layer]
	KH, capacity, HD := kbuf.Dim(1), kbuf.Dim(2), kbuf.Dim(3)
	if capacity%r != 0 {
		return nil, fmt.Errorf("qwen4: a cache of %d positions does not divide into blocks of %d", capacity, r)
	}
	rows, last, err := ops.SparseBlockRows(pick, p.each[j], r, capacity/r, KH)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	gather := func(b *tensor.Tensor) *tensor.Tensor {
		b = o.reshape(b, KH*capacity/r, r*HD)
		return o.reshape(o.do(func() (*tensor.Tensor, error) { return ops.IndexSelect(b, rows) }), 1, KH, (k+1)*r, HD)
	}
	ks, vs := gather(kbuf), gather(vbuf)
	if o.err != nil {
		return nil, o.err
	}
	return ops.DecodeAttention(q, ks, vs, last, m.attnScaleVal, 0)
}

// decodeGraphPrepare gets the state ready for a captured step at cache.Len,
// outside the capture: the token history and the indexer buffers sized to the
// cache's capacity, the history uploaded. tok is the step's token, or -1 when
// capturing: the host records it, since the step writes it only on the device.
func (m *Qwen35) decodeGraphPrepare(cache *KVCache, tok int64) error {
	if tok < 0 {
		if err := m.stepPrepare(cache); err != nil {
			return err
		}
	}
	st, _ := cache.State.(*qwen4State)
	if m.Cfg.Qwen4 == nil || st == nil {
		return nil
	}
	if err := m.qwen4History(st, cache, cache.Len+1); err != nil {
		return err
	}
	for i, b := range m.Blocks {
		if !b.linear && b.q4 != nil {
			if err := m.qwen4Buffers(st, i, cache.Capacity(), false); err != nil {
				return err
			}
		}
	}
	if tok >= 0 {
		st.tokens = st.tokens[:min(len(st.tokens), cache.Len)] // past Len: drafts of a host pass
		if len(st.tokens) == cache.Len {
			st.tokens = append(st.tokens, tok)
		}
		st.devN = max(st.devN, cache.Len+1)
	}
	return nil
}

// specGraphLaunched records a captured speculative pass over T tokens after
// cache.Len: it wrote their ids to the history (the host keeps only the
// tokens before them; some of these are drafts).
func (m *Qwen35) specGraphLaunched(cache *KVCache, T int) {
	if st, _ := cache.State.(*qwen4State); st != nil {
		st.tokens = st.tokens[:min(len(st.tokens), cache.Len)]
		st.devN = max(st.devN, cache.Len+T)
	}
}

// decodeGraphKey tells the steps apart whose launches differ: those past
// Qwen4's indexer budget attend sparsely.
func (m *Qwen35) decodeGraphKey(cache *KVCache) int {
	if m.stepTakes(1, cache) {
		return 0 // the fused step is the same at every position
	}
	if q := m.Cfg.Qwen4; q != nil && q.sparse(cache.Len+1) {
		return 1
	}
	return 0
}

// specGraphKey is decodeGraphKey for a speculative pass over T tokens.
func (m *Qwen35) specGraphKey(cache *KVCache, T int) int {
	key := T
	if m.stepTakes(T, cache) {
		return key
	}
	if q := m.Cfg.Qwen4; q != nil {
		for j := range T {
			if q.sparse(cache.Len + j + 1) {
				key += (j + 1) << 8 // the first sparse token
				break
			}
		}
	}
	return key
}

// placeQwen4Ngrams maps the n-gram tables for the device step on dev:
// LIGHT_QWEN4_NGRAM=device copies them to device memory, pinned to pinned
// host memory the kernel reads over the bus, host leaves them (no device
// step); the default is device memory when it leaves nvfp4Reserve free, else
// pinned. A failure is logged: the model then decodes on the host path.
func (m *Qwen35) placeQwen4Ngrams(dev device.Device) {
	mode := os.Getenv("LIGHT_QWEN4_NGRAM")
	if mode == "host" || qwen4DeviceOff() {
		return
	}
	var tables []*qwen4Ngram
	var bytes int64
	for _, b := range m.Blocks {
		if b.q4 != nil && b.q4.ple != nil {
			tables = append(tables, b.q4.ple.table)
			for _, s := range b.q4.ple.table.shards {
				bytes += int64(s.NumElements() * s.DType().Size())
			}
		}
	}
	if len(tables) == 0 {
		return
	}
	if mode == "" {
		mode = "pinned"
		if free, ok := cudaFreeBytes(dev); ok && free-bytes >= nvfp4Reserve() {
			mode = "device"
		}
	}
	for _, g := range tables {
		if err := g.place(dev, mode == "pinned"); err != nil {
			log.Printf("qwen4: the n-gram tables stay on the host (%s, %.1f GB): %v", mode, float64(bytes)/(1<<30), err)
			for _, g := range tables {
				g.dev = nil
			}
			return
		}
	}
	log.Printf("qwen4: n-gram tables (%.1f GB) in %s memory for the device step", float64(bytes)/(1<<30), mode)
}

// hostTable describes the table for ops.NgramEmbed on the CPU.
func (g *qwen4Ngram) hostTable() *ops.NgramTable {
	t := &ops.NgramTable{Size: g.size, PerOrder: g.perOrder, Dim: g.dim, EOS: g.eos, Mult: g.mult, Primes: g.primes, Starts: g.starts,
		Shards: g.shards, Scale: g.scale}
	if len(g.shards) > 0 {
		t.RowsPerShard = int64(g.shards[0].Dim(0))
		t.FP8 = g.shards[0].DType() == dtype.F8E4M3
	}
	return t
}

// place gives the table a device description: on the CPU the host one, on
// CUDA its shards copied to dev (or to pinned host memory) and their
// addresses with the hash constants on dev.
func (g *qwen4Ngram) place(dev device.Device, pinned bool) error {
	if len(g.shards) == 0 {
		return errors.New("no n-gram table loaded")
	}
	t := g.hostTable()
	if device.IsCPU(dev) {
		g.dev = t
		return nil
	}
	consts := append(append(append([]int64{}, g.mult...), g.primes...), g.starts...)
	var err error
	if t.Consts, err = tensor.New(consts, []int{len(consts)}, dev); err != nil {
		return err
	}
	ptrs := make([]int64, len(g.shards))
	keep := make([]*tensor.Tensor, len(g.shards))
	for i, s := range g.shards {
		var d *tensor.Tensor
		if pinned {
			d, err = pinnedTensor(s, dev)
		} else {
			d, err = s.To(dev)
		}
		if err != nil {
			return err
		}
		keep[i] = d
		ptrs[i] = int64(d.Storage().CUDAPtr()) + int64(d.Offset()*d.DType().Size())
	}
	if t.Ptrs, err = tensor.New(ptrs, []int{len(ptrs)}, dev); err != nil {
		return err
	}
	t.Shards = nil // the host path reads g.shards; the kernel reads Ptrs
	g.dev, g.devShards = t, keep
	return nil
}
