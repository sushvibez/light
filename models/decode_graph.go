package models

import (
	"errors"
	"fmt"
	"log"
	"os"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// DecodeGraph replays one decode step of a CausalLM as a CUDA graph. The
// step is captured once (every launch, copy and memset the model issues
// for one token, with the position, the KV append slot and the attention
// length read on the device), then each token is one upload of its id
// and one graph launch instead of a few hundred driver calls.
//
// What the capture relies on: the cache's capacity buffers do not move
// (Reserve sizes them up front, and Step re-captures if a longer run
// outgrows them), the step allocates its transients through the storage
// pool (an allocation observer retains them for the graph's life), and
// the model's single-token path uploads nothing per step (a synchronous
// copy during capture fails the capture, and the caller falls back to
// eager decoding).
type DecodeGraph struct {
	m     CausalLM
	cache *KVCache
	dev   device.Device

	stream  uintptr
	exec    uintptr
	tok     *tensor.Tensor // (1, 1) I64 on the device: the step's input
	tokHost uintptr        // pinned mirror of tok, the source of each upload
	logits  *tensor.Tensor // (1, V) on the device, rewritten by every launch
	keep    []*storage.Storage
	nodes   int
	reserve int
	key     int // the model's decodeGraphKey at the capture

	// LIGHT_PROFILE_DECODE: whether the graph holds region events, the
	// replays so far, whether the profile was printed, and whether the graph
	// must be captured again without its (destroyed) events.
	traced, profiled, stale bool
	steps                   int
}

// ErrNoGraph says the decode step could not be captured (the model's
// single-token path is not graph-safe); decode eagerly instead.
var ErrNoGraph = errors.New("decode graph: step not capturable")

// GraphDecodable is implemented by models whose single-token step reads
// the position on the device at every layer, so the launches it issues
// are the same at every position. A model that does not implement it, or
// reports an error, decodes eagerly.
type GraphDecodable interface {
	DecodeGraphOK() error
}

// graphStepState is implemented by models whose step reads decode state of
// their own (Qwen4's token history and indexer buffers) or whose launches
// change at some positions.
type graphStepState interface {
	// decodeGraphPrepare gets the state ready, outside the capture, for a step
	// at cache.Len: what the step reads on the device sized and uploaded. tok
	// is the step's token, -1 for the capture itself.
	decodeGraphPrepare(cache *KVCache, tok int64) error
	// decodeGraphKey names the launches of the step at cache.Len: a step
	// whose key differs from the captured one re-captures.
	decodeGraphKey(cache *KVCache) int
}

// NewDecodeGraph captures the decode step of m over cache, which must hold
// a prefilled prompt, on CUDA device dev. reserve is the sequence length
// the run may reach (prompt plus new tokens); the cache's key / value
// buffers are sized to it so no step reallocates.
func NewDecodeGraph(m CausalLM, cache *KVCache, dev device.Device, reserve int) (*DecodeGraph, error) {
	if !device.IsCUDA(dev) {
		return nil, fmt.Errorf("decode graph: %v is not a CUDA device", dev)
	}
	if cache == nil || cache.Len == 0 {
		return nil, errors.New("decode graph: prefill the cache first")
	}
	if cache.ring {
		return nil, errors.New("decode graph: ring-buffer cache")
	}
	gd, ok := m.(GraphDecodable)
	if !ok {
		return nil, fmt.Errorf("%w: %T has no device-position decode path", ErrNoGraph, m)
	}
	if err := gd.DecodeGraphOK(); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrNoGraph, err)
	}
	if err := cudart.DeviceSynchronize(); err != nil {
		return nil, err
	}
	created := uintptr(0)
	if cudart.Stream() == 0 {
		s, err := cudart.StreamCreate()
		if err != nil {
			return nil, err
		}
		cudart.SetStream(s)
		created = s
	}
	g := &DecodeGraph{m: m, cache: cache, dev: dev, stream: cudart.Stream(), reserve: reserve}
	if err := g.init(); err != nil {
		g.Close()
		// Eager decoding after a failed capture runs as if none was tried:
		// on the legacy stream it would have used.
		if created != 0 {
			_ = cudart.DeviceSynchronize()
			cudart.SetStream(0)
			_ = cudart.StreamDestroy(created)
		}
		return nil, err
	}
	return g, nil
}

func (g *DecodeGraph) init() error {
	var err error
	if g.tok, err = tensor.Zeros(dtype.I64, []int{1, 1}, g.dev); err != nil {
		return err
	}
	if g.tokHost, err = cudart.MallocHost(8); err != nil {
		return err
	}
	return g.capture()
}

// captureFault, set by tests only, fails a capture after the whole step
// was recorded, as running out of memory in cudaGraphInstantiate does.
var captureFault func() error

// capture records one step. Nothing runs: the host-side cache state the
// pass advanced is put back afterwards.
func (g *DecodeGraph) capture() error {
	c := g.cache
	if err := c.Reserve(max(g.reserve, c.Len+1)); err != nil {
		return err
	}
	if _, err := c.position(g.dev); err != nil { // upload now, outside the capture
		return err
	}
	var key int
	if s, ok := g.m.(graphStepState); ok {
		if err := s.decodeGraphPrepare(c, -1); err != nil {
			return err
		}
		key = s.decodeGraphKey(c)
	}
	var (
		logits *tensor.Tensor
		exec   uintptr
		keep   []*storage.Storage
		nodes  int
	)
	traced := profileDecodeStep() > 0 && !g.profiled
	if traced {
		cudart.StartGPURegions()
	}
	err := c.recordStep(func() (cerr error) {
		exec, keep, nodes, cerr = captureGraph(g.stream, func() (err error) {
			if logits, err = g.forward(); err == nil && captureFault != nil {
				err = captureFault()
			}
			return err
		})
		return cerr
	})
	if traced {
		cudart.PauseGPURegions()
	}
	if err != nil {
		if exec != 0 { // captured, but the views could not be put back
			_ = cudart.GraphExecDestroy(exec)
			for _, s := range keep {
				s.Release()
			}
		}
		return err
	}
	g.dropExec()
	g.exec, g.logits, g.keep, g.nodes, g.key = exec, logits, keep, nodes, key
	g.traced, g.stale = traced, false
	return nil
}

// recordStep runs record, a pass of the decode step that records the
// step rather than running it (a graph capture), and puts back the host
// side of the cache it advanced: Len and the key / value views. If the
// recording failed, the device position is marked stale as well, so the
// next eager step uploads Len afresh whatever the pass queued or ran:
// eager decoding then starts from the state it would have had if no
// capture had been tried.
func (c *KVCache) recordStep(record func() error) error {
	lenBefore := c.Len
	c.capturing = true
	err := record()
	c.capturing = false
	c.Len = lenBefore // the pass advanced it (and queued, not ran, the device increment)
	for i, b := range c.kBuf {
		if b != nil && c.K[i] != nil && c.K[i].Storage() == b.Storage() {
			if verr := c.setView(i, lenBefore); verr != nil && err == nil {
				err = verr
			}
		}
	}
	if err != nil {
		c.posSynced = false
	}
	return err
}

// captureGraph records the work forward queues on stream, without running
// it, as an executable graph. keep are the buffers allocated meanwhile: the
// graph replays over them, so the caller releases them when it destroys it.
func captureGraph(stream uintptr, forward func() error) (exec uintptr, keep []*storage.Storage, nodes int, err error) {
	prev := storage.SetCUDAAllocObserver(func(s *storage.Storage) {
		s.Acquire()
		keep = append(keep, s)
	})
	exec, nodes, err = recordGraph(stream, forward)
	storage.SetCUDAAllocObserver(prev)
	if err != nil {
		for _, s := range keep {
			s.Release()
		}
		return 0, nil, 0, err
	}
	return exec, keep, nodes, nil
}

// recordGraph is captureGraph for a caller that keeps the buffers itself (a
// storage.CUDAArena).
func recordGraph(stream uintptr, forward func() error) (exec uintptr, nodes int, err error) {
	if err := cudart.StreamBeginCapture(stream); err != nil {
		return 0, 0, err
	}
	ferr := forward()
	graph, err := cudart.StreamEndCapture(stream)
	if err == nil {
		if ferr == nil {
			nodes, _ = cudart.GraphNodeCount(graph)
			exec, err = cudart.GraphInstantiate(graph)
		}
		_ = cudart.GraphDestroy(graph)
	}
	if ferr != nil {
		err = ferr
	}
	if err != nil {
		return 0, 0, fmt.Errorf("%w: %v", ErrNoGraph, err)
	}
	return exec, nodes, nil
}

// decodeGraphsOff is LIGHT_CUDA_GRAPHS=0.
func decodeGraphsOff() bool { return os.Getenv("LIGHT_CUDA_GRAPHS") == "0" }

var graphNoteOnce sync.Once

// graphNote logs, once, why a model's steps run without a graph.
func graphNote(what string, err error) {
	graphNoteOnce.Do(func() { log.Printf("models: %s: %v", what, err) })
}

// forward is the step as the engine runs it: the token through the model,
// the last position's logits as a (1, V) view.
func (g *DecodeGraph) forward() (*tensor.Tensor, error) {
	logits, err := g.m.ForwardWithCache(g.tok, g.cache)
	if err != nil {
		return nil, err
	}
	V := g.m.VocabSize()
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

// Step feeds tok to the captured step and returns the logits (1, V) on
// the device; they stay valid until the next Step.
func (g *DecodeGraph) Step(tok int64) (*tensor.Tensor, error) {
	c := g.cache
	s, stateful := g.m.(graphStepState)
	recapture := stateful && s.decodeGraphKey(c) != g.key || g.stale
	if c.Len+1 > c.Capacity() { // outgrew the buffers: bigger ones, new capture
		g.reserve = c.Len + 1 + 1024
		recapture = true
	}
	if recapture {
		if err := cudart.DeviceSynchronize(); err != nil {
			return nil, err
		}
		if err := g.capture(); err != nil {
			return nil, err
		}
	}
	if !c.posSynced { // the cache advanced outside this graph (speculative decoding)
		if _, err := c.position(g.dev); err != nil {
			return nil, err
		}
	}
	if stateful {
		if err := s.decodeGraphPrepare(c, tok); err != nil {
			return nil, err
		}
	}
	cudart.StoreHostInt64(g.tokHost, tok)
	if err := cudart.MemcpyHtoDAsyncOn(g.tok.Storage().CUDAPtr(), g.tokHost, 8, g.stream); err != nil {
		return nil, err
	}
	if err := cudart.GraphLaunch(g.exec, g.stream); err != nil {
		return nil, err
	}
	c.Len++ // the graph bumped the device position itself
	for i, b := range c.kBuf {
		if b != nil && c.K[i] != nil {
			if err := c.setView(i, c.Len); err != nil {
				return nil, err
			}
		}
	}
	g.steps++
	if g.traced && g.steps >= profileDecodeStep() {
		printRegions(fmt.Sprintf("graph step %d, position %d, %d nodes", g.steps, c.Len-1, g.nodes))
		g.traced, g.profiled, g.stale = false, true, true
	}
	return g.logits, nil
}

// Nodes is the number of nodes in the captured graph.
func (g *DecodeGraph) Nodes() int { return g.nodes }

func (g *DecodeGraph) dropExec() {
	if g.exec != 0 {
		_ = cudart.GraphExecDestroy(g.exec)
		g.exec = 0
	}
	for _, s := range g.keep {
		s.Release()
	}
	g.keep, g.logits = nil, nil
}

// Close releases the executable graph and the step's retained buffers.
// The device work queued by the last Step must be complete (sync first
// unless the logits were already read back).
func (g *DecodeGraph) Close() {
	g.dropExec()
	if g.tokHost != 0 {
		_ = cudart.FreeHost(g.tokHost)
		g.tokHost = 0
	}
}
