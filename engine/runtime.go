package engine

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"

	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/storage"
)

// Runtime owns at most one loaded model at a time (a 16 GB card has no room
// for two) and serialises load/unload against generation.
//
// A request holds the chat model through a Lease, taken atomically with the
// model's selection (Acquire, LoadAndAcquire) and kept until the request
// ends: while a lease is out the model cannot be replaced or unloaded and
// no other request can generate, and while a load is in progress no lease
// can be taken.
type Runtime struct {
	mu      sync.Mutex
	model   *Model
	stt     *Transcriber
	emb     *Embedder
	speech  *Speech
	tts     *TTS
	loading bool
	pending *pendingLoad // the chat-model load in progress, if any
	lease   *Lease       // the request holding the chat model, if any

	speculate string // the default GenOpts.Speculate; see SetSpeculate

	// Test seams: nil means LoadContext and (*Model).Generate.
	loadFn func(context.Context, Spec) (*Model, error)
	genFn  func(m *Model, ctx context.Context, msgs []Message, opts GenOpts, onToken func(string)) (string, Stats, error)
}

// ErrNoModel is returned by Acquire when no chat model is loaded, or the
// loaded one is not the requested one.
var ErrNoModel = errors.New("engine: requested model is not loaded")

// Lease is one request's hold on the loaded chat model; see Runtime.
type Lease struct {
	rt     *Runtime
	m      *Model
	cancel context.CancelFunc // the running generation's, guarded by rt.mu
}

// Status is what the UI polls.
type Status struct {
	Loaded   bool    `json:"loaded"`
	Loading  bool    `json:"loading"`
	Busy     bool    `json:"busy"`
	Spec     *Spec   `json:"spec,omitempty"`
	LoadMS   float64 `json:"load_ms"`
	GPUUsed  uint64  `json:"gpu_used_mb"`
	GPUTotal uint64  `json:"gpu_total_mb"`
	HostMB   uint64  `json:"host_mb"`
	Params   float64 `json:"params_m"`
	Context  int     `json:"context"`
	Window   int     `json:"sliding_window"`
	STT      *Spec   `json:"stt,omitempty"`      // loaded speech-to-text model
	Embedder *Spec   `json:"embedder,omitempty"` // loaded text-embedding model
	Speech   *Spec   `json:"speech,omitempty"`   // loaded speech-to-speech model (Moshi)
	TTS      *Spec   `json:"tts,omitempty"`      // loaded text-to-speech model
}

func NewRuntime() *Runtime { return &Runtime{} }

// busyLocked reports whether the chat model is held: leased, or generating
// through a direct (*Model).Generate call. r.mu must be held.
func (r *Runtime) busyLocked() bool {
	return r.lease != nil || (r.model != nil && r.model.Busy())
}

// Load replaces the current model with spec. The previous model is released
// first so its device memory is free before the new weights land.
func (r *Runtime) Load(spec Spec) (*Model, error) {
	return r.LoadContext(context.Background(), spec)
}

// LoadContext is Load with a context; see LoadAndAcquireContext for what
// canceling it does.
func (r *Runtime) LoadContext(ctx context.Context, spec Spec) (*Model, error) {
	m, _, err := r.load(ctx, spec, false)
	return m, err
}

// LoadAndAcquire is Load that also leases the new model before any other
// request can see it. The caller must Release the lease.
func (r *Runtime) LoadAndAcquire(spec Spec) (*Lease, error) {
	return r.LoadAndAcquireContext(context.Background(), spec)
}

// LoadAndAcquireContext is LoadAndAcquire for a request whose context may
// end (a client that disconnects).
//
// The load runs on its own goroutine; callers wait for it. A second
// LoadAndAcquireContext of the same spec while it runs joins it as another
// waiter instead of failing with ErrBusy. A waiter whose ctx ends returns
// ctx's error at once; the load itself is canceled only when no waiter
// remains, so one client leaving never fails another's load. When the
// load finishes, the first waiter to return gets the lease and any others
// get ErrBusy (the model is loaded but held, as for Acquire).
//
// Canceling the load aborts its Hub downloads (see LoadContext) and stops
// it before the weights are read; a load already reading weights runs to
// completion in the background, and its model is installed (unleased)
// for the next request. Until then the runtime reports Loading and other
// loads and leases fail with ErrBusy.
func (r *Runtime) LoadAndAcquireContext(ctx context.Context, spec Spec) (*Lease, error) {
	_, l, err := r.load(ctx, spec, true)
	return l, err
}

// pendingLoad is a chat-model load in progress; its fields are guarded by
// Runtime.mu (ctx and cancel are fixed).
type pendingLoad struct {
	spec    Spec
	lease   bool // its waiters want a lease on the result
	ctx     context.Context
	cancel  context.CancelFunc
	waiters int           // callers still waiting
	done    chan struct{} // closed once m, err and l are set
	m       *Model
	err     error
	l       *Lease // the lease kept for the first waiter to claim it
}

func (p *pendingLoad) finished() bool {
	select {
	case <-p.done:
		return true
	default:
		return false
	}
}

func (r *Runtime) load(ctx context.Context, spec Spec, lease bool) (*Model, *Lease, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err // the current model stays
	}
	r.mu.Lock()
	if p := r.pending; p != nil {
		if !lease || !p.lease || p.spec != spec || p.ctx.Err() != nil {
			r.mu.Unlock()
			return nil, nil, fmt.Errorf("%w: a load is already in progress", ErrBusy)
		}
		p.waiters++
		r.mu.Unlock()
		return r.wait(ctx, p)
	}
	if r.loading {
		r.mu.Unlock()
		return nil, nil, fmt.Errorf("%w: a load is already in progress", ErrBusy)
	}
	if r.busyLocked() {
		r.mu.Unlock()
		return nil, nil, ErrBusy
	}
	lctx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	p := &pendingLoad{spec: spec, lease: lease, ctx: lctx, cancel: cancel, waiters: 1, done: make(chan struct{})}
	r.pending = p
	r.loading = true
	r.model = nil
	r.speech = nil // Moshi fills the card; the two never coexist
	r.mu.Unlock()
	go r.runLoad(p)
	return r.wait(ctx, p)
}

// runLoad performs p and publishes its result.
func (r *Runtime) runLoad(p *pendingLoad) {
	var m *Model
	err := func() (err error) {
		defer func() { // a loader panic must not take the server down
			if v := recover(); v != nil {
				err = fmt.Errorf("engine: load %s panicked: %v", p.spec.ID, v)
			}
		}()
		runtime.GC()
		storage.DrainCUDAPool()
		load := r.loadFn
		if load == nil {
			load = LoadContext
		}
		m, err = load(p.ctx, p.spec)
		return err
	}()
	r.mu.Lock()
	r.loading = false
	r.pending = nil
	if err == nil {
		r.model = m
		if p.lease && p.waiters > 0 {
			p.l = &Lease{rt: r, m: m}
			r.lease = p.l
		}
	}
	p.m, p.err = m, err
	close(p.done)
	r.mu.Unlock()
	p.cancel()
}

// wait blocks until p finishes or ctx ends; see LoadAndAcquireContext.
func (r *Runtime) wait(ctx context.Context, p *pendingLoad) (*Model, *Lease, error) {
	select {
	case <-p.done:
	case <-ctx.Done():
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	p.waiters--
	if !p.finished() {
		if p.waiters == 0 {
			p.cancel() // nobody is left to want the model
		}
		return nil, nil, ctx.Err()
	}
	if p.err != nil {
		return nil, nil, p.err
	}
	if !p.lease {
		return p.m, nil, nil
	}
	if err := ctx.Err(); err != nil {
		if p.waiters == 0 && p.l != nil { // the last waiter left: free the model
			if r.lease == p.l {
				r.lease = nil
			}
			p.l = nil
		}
		return nil, nil, err
	}
	if l := p.l; l != nil {
		p.l = nil
		return p.m, l, nil
	}
	return nil, nil, fmt.Errorf("%w: the model was loaded for another request", ErrBusy)
}

// Unload drops the model and frees its memory.
func (r *Runtime) Unload() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.busyLocked() {
		return ErrBusy
	}
	r.model = nil
	runtime.GC()
	storage.DrainCUDAPool()
	return nil
}

// Model returns the loaded model or nil.
func (r *Runtime) Model() *Model {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.model
}

// Acquire leases the loaded chat model if want accepts it (nil: any
// model). It fails with ErrBusy while a load is in progress or another
// request holds the model, and with ErrNoModel when no model is loaded or
// want rejects it. The caller must Release the lease.
func (r *Runtime) Acquire(want func(*Model) bool) (*Lease, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.loading {
		return nil, fmt.Errorf("%w: a load is in progress", ErrBusy)
	}
	if r.busyLocked() {
		return nil, ErrBusy
	}
	if r.model == nil || (want != nil && !want(r.model)) {
		return nil, ErrNoModel
	}
	l := &Lease{rt: r, m: r.model}
	r.lease = l
	return l, nil
}

// Model is the leased model.
func (l *Lease) Model() *Model { return l.m }

// Release ends the lease; later calls are no-ops.
func (l *Lease) Release() {
	r := l.rt
	r.mu.Lock()
	if r.lease == l {
		r.lease = nil
	}
	r.mu.Unlock()
}

// Generate runs a chat completion on the leased model; Runtime.Stop
// cancels it. One generation per lease at a time.
func (l *Lease) Generate(ctx context.Context, msgs []Message, opts GenOpts, onToken func(string)) (string, Stats, error) {
	if opts.Speculate == "" {
		opts.Speculate = l.rt.Speculate()
	}
	return l.run(ctx, func(ctx context.Context) (string, Stats, error) {
		if l.rt.genFn != nil {
			return l.rt.genFn(l.m, ctx, msgs, opts, onToken)
		}
		return l.m.Generate(ctx, msgs, opts, onToken)
	})
}

// GenerateTokens is Generate on a tokenized prompt (Model.GenerateTokens).
func (l *Lease) GenerateTokens(ctx context.Context, ids []int32, opts GenOpts, onToken func(string)) (string, Stats, error) {
	if opts.Speculate == "" {
		opts.Speculate = l.rt.Speculate()
	}
	return l.run(ctx, func(ctx context.Context) (string, Stats, error) {
		return l.m.GenerateTokens(ctx, ids, opts, onToken)
	})
}

// run calls gen under a context Runtime.Stop cancels.
func (l *Lease) run(ctx context.Context, gen func(context.Context) (string, Stats, error)) (string, Stats, error) {
	r := l.rt
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	r.mu.Lock()
	if r.lease != l {
		r.mu.Unlock()
		return "", Stats{}, errors.New("engine: generate on a released lease")
	}
	if l.cancel != nil {
		r.mu.Unlock()
		return "", Stats{}, ErrBusy
	}
	l.cancel = cancel
	r.mu.Unlock()
	defer func() {
		r.mu.Lock()
		l.cancel = nil
		r.mu.Unlock()
	}()
	return gen(ctx)
}

// Generate runs a chat completion on the loaded model, holding a lease for
// its duration. Stop() cancels it.
func (r *Runtime) Generate(ctx context.Context, msgs []Message, opts GenOpts, onToken func(string)) (string, Stats, error) {
	l, err := r.Acquire(nil)
	if errors.Is(err, ErrNoModel) {
		return "", Stats{}, errors.New("engine: no model loaded")
	}
	if err != nil {
		return "", Stats{}, err
	}
	defer l.Release()
	return l.Generate(ctx, msgs, opts, onToken)
}

// Stop cancels the running generation, if any. Only the lease holder's
// generation is ever cancelled; a rejected request never touches it.
func (r *Runtime) Stop() {
	r.mu.Lock()
	var c context.CancelFunc
	if r.lease != nil {
		c = r.lease.cancel
	}
	r.mu.Unlock()
	if c != nil {
		c()
	}
}

// LoadSTT loads (or replaces) the speech-to-text model. Whisper is small
// enough to sit beside the chat model.
func (r *Runtime) LoadSTT(spec Spec) (*Transcriber, error) {
	r.mu.Lock()
	r.stt = nil
	r.mu.Unlock()
	runtime.GC()
	t, err := LoadTranscriber(spec)
	if err != nil {
		return nil, err
	}
	r.mu.Lock()
	r.stt = t
	r.mu.Unlock()
	return t, nil
}

// STT returns the loaded transcriber or nil.
func (r *Runtime) STT() *Transcriber {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.stt
}

// UnloadSTT frees the transcriber.
func (r *Runtime) UnloadSTT() {
	r.mu.Lock()
	r.stt = nil
	r.mu.Unlock()
	runtime.GC()
}

// LoadEmbedder loads (or replaces) the text-embedding model, which is
// small enough (270M) to sit beside the chat model.
func (r *Runtime) LoadEmbedder(spec Spec) (*Embedder, error) {
	r.mu.Lock()
	r.emb = nil
	r.mu.Unlock()
	runtime.GC()
	e, err := LoadEmbedder(spec)
	if err != nil {
		return nil, err
	}
	r.mu.Lock()
	r.emb = e
	r.mu.Unlock()
	return e, nil
}

// Embedder returns the loaded text-embedding model or nil.
func (r *Runtime) Embedder() *Embedder {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.emb
}

// UnloadEmbedder frees the text-embedding model.
func (r *Runtime) UnloadEmbedder() {
	r.mu.Lock()
	r.emb = nil
	r.mu.Unlock()
	runtime.GC()
}

// LoadTTS loads (or replaces) the text-to-speech model (Kokoro-82M or
// Parler-TTS: small enough to sit beside the chat model).
func (r *Runtime) LoadTTS(spec Spec) (*TTS, error) {
	r.mu.Lock()
	r.tts = nil
	r.mu.Unlock()
	runtime.GC()
	t, err := LoadTTS(spec)
	if err != nil {
		return nil, err
	}
	r.mu.Lock()
	r.tts = t
	r.mu.Unlock()
	return t, nil
}

// TTS returns the loaded text-to-speech model or nil.
func (r *Runtime) TTS() *TTS {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.tts
}

// LoadSpeech loads (or replaces) the Moshi speech-to-speech stack. Its 8.2
// GB of weights need the whole card, so the chat model is released first
// (and Load releases Moshi in turn).
func (r *Runtime) LoadSpeech(spec Spec) (*Speech, error) {
	r.mu.Lock()
	if r.loading {
		r.mu.Unlock()
		return nil, fmt.Errorf("%w: a load is already in progress", ErrBusy)
	}
	if r.busyLocked() {
		r.mu.Unlock()
		return nil, ErrBusy
	}
	r.loading = true
	r.model = nil
	r.speech = nil
	r.mu.Unlock()
	runtime.GC()
	storage.DrainCUDAPool()
	s, err := LoadSpeech(spec)
	r.mu.Lock()
	r.loading = false
	if err == nil {
		r.speech = s
	}
	r.mu.Unlock()
	return s, err
}

// Speech returns the loaded speech-to-speech stack or nil.
func (r *Runtime) Speech() *Speech {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.speech
}

// UnloadSpeech frees the speech-to-speech stack.
func (r *Runtime) UnloadSpeech() {
	r.mu.Lock()
	r.speech = nil
	r.mu.Unlock()
	runtime.GC()
	storage.DrainCUDAPool()
}

// Status snapshots load state and memory use.
func (r *Runtime) Status() Status {
	r.mu.Lock()
	m, loading, stt, emb, speech, tts := r.model, r.loading, r.stt, r.emb, r.speech, r.tts
	busy := r.busyLocked()
	r.mu.Unlock()
	var st Status
	st.Loading = loading
	if tts != nil {
		sp := tts.Spec
		st.TTS = &sp
	}
	if speech != nil {
		sp := speech.Spec
		st.Speech = &sp
	}
	if stt != nil {
		sp := stt.Spec
		st.STT = &sp
	}
	if emb != nil {
		sp := emb.Spec
		st.Embedder = &sp
	}
	if m != nil {
		st.Loaded = true
		st.Busy = busy
		sp := m.Spec
		st.Spec = &sp
		st.LoadMS = float64(m.LoadTime.Milliseconds())
		st.Params = float64(m.LM.ParamCount()) / 1e6
		st.Context = m.LM.MaxContext()
		st.Window = m.LM.SlidingWindow()
	}
	if free, total, err := cudart.MemInfo(); err == nil {
		st.GPUUsed = uint64(total-free) >> 20
		st.GPUTotal = uint64(total) >> 20
	}
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	st.HostMB = ms.HeapAlloc >> 20
	return st
}

// Describe is a one-line summary for logs.
func (r *Runtime) Describe() string {
	m := r.Model()
	if m == nil {
		return "no model"
	}
	return fmt.Sprintf("%s (%s, %s)", m.Spec.ID, m.Spec.Family, m.Dev)
}
