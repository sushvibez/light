package engine

import (
	"bytes"
	"context"
	"errors"
	"github.com/sushvibez/light/internal/testtmp"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// slowHub is a fake Hub for a sharded checkpoint whose first shard (and
// config, tokenizer and index) are already cached, as after an interrupted
// pull: only shard 2 is fetched. While stalled it sends the first 10 bytes
// of shard 2 and then nothing.
type slowHub struct {
	repo    string
	shard   []byte
	mu      sync.Mutex
	stall   bool
	ranges  []string      // Range headers of shard-2 requests
	stalled chan struct{} // receives once per stalled request
}

func newSlowHub(t *testing.T, repo string) *slowHub {
	t.Helper()
	h := &slowHub{repo: repo, shard: bytes.Repeat([]byte("w"), 100), stall: true, stalled: make(chan struct{}, 8)}
	stop := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/" + repo + "/revision/main":
			_, _ = w.Write([]byte(`{"sha":"` + fakeSHA + `"}`))
		case "/" + repo + "/resolve/" + fakeSHA + "/s2.safetensors":
			h.mu.Lock()
			stall := h.stall
			h.ranges = append(h.ranges, r.Header.Get("Range"))
			h.mu.Unlock()
			if !stall {
				http.ServeContent(w, r, "s2.safetensors", time.Time{}, bytes.NewReader(h.shard))
				return
			}
			w.Header().Set("Content-Length", "100")
			_, _ = w.Write(h.shard[:10])
			w.(http.Flusher).Flush()
			h.stalled <- struct{}{}
			select {
			case <-r.Context().Done():
			case <-stop:
			}
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(func() { close(stop); srv.Close() })
	home := testtmp.Dir(t)
	t.Setenv("HF_HOME", home)
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_OFFLINE", "")
	repoDir := filepath.Join(home, "hub", "models--"+strings.ReplaceAll(repo, "/", "--"))
	for name, body := range map[string]string{
		"refs/main":                                              fakeSHA,
		"snapshots/" + fakeSHA + "/config.json":                  `{"model_type":"llama","vocab_size":8}`,
		"snapshots/" + fakeSHA + "/tokenizer.json":               `{}`,
		"snapshots/" + fakeSHA + "/model.safetensors.index.json": `{"weight_map":{"a":"s1.safetensors","b":"s2.safetensors"}}`,
		"snapshots/" + fakeSHA + "/s1.safetensors":               "one",
	} {
		p := filepath.Join(repoDir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return h
}

func (h *slowHub) unstall() {
	h.mu.Lock()
	h.stall = false
	h.mu.Unlock()
}

// awaitPartial waits for the stalled request's 10 bytes to reach the
// .part file.
func (h *slowHub) awaitPartial(t *testing.T) {
	t.Helper()
	select {
	case <-h.stalled:
	case <-time.After(10 * time.Second):
		t.Fatal("the download never started")
	}
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(time.Millisecond) {
		if st, err := os.Stat(h.shard2() + ".part"); err == nil && st.Size() == 10 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("partial never reached 10 bytes")
		}
	}
}

func (h *slowHub) shard2() string {
	home := os.Getenv("HF_HOME")
	return filepath.Join(home, "hub", "models--"+strings.ReplaceAll(h.repo, "/", "--"), "snapshots", fakeSHA, "s2.safetensors")
}

// checkResumed: shard 2 is complete and its last fetch resumed the
// canceled partial with a Range request.
func (h *slowHub) checkResumed(t *testing.T) {
	t.Helper()
	got, err := os.ReadFile(h.shard2())
	if err != nil || !bytes.Equal(got, h.shard) {
		t.Fatalf("shard 2 after resume: %d bytes, %v", len(got), err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if n := len(h.ranges); n < 2 || h.ranges[n-1] != "bytes=10-" {
		t.Errorf("shard 2 requests %q, want the last to resume at byte 10", h.ranges)
	}
}

// prefetchThenFake is a Runtime loadFn: the real Hub prefetch, then a fake
// model instead of reading the (fake) weights.
func prefetchThenFake(ctx context.Context, s Spec) (*Model, error) {
	if err := prefetchSpec(ctx, s); err != nil {
		return nil, err
	}
	return &Model{Spec: s}, nil
}

func within(t *testing.T, d time.Duration, what string, ch <-chan error) error {
	t.Helper()
	select {
	case err := <-ch:
		return err
	case <-time.After(d):
		t.Fatalf("%s did not return within %v", what, d)
		return nil
	}
}

func waitIdle(t *testing.T, rt *Runtime) {
	t.Helper()
	for deadline := time.Now().Add(10 * time.Second); rt.Status().Loading; {
		if time.Now().After(deadline) {
			t.Fatal("runtime still loading")
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// Review Q8: canceling LoadContext mid-download returns promptly with the
// context error, before any weights are read, and leaves a partial that a
// later load resumes.
func TestLoadContextCancelDuringDownload(t *testing.T) {
	h := newSlowHub(t, "org/slow-load")
	spec := Spec{ID: "slow", Repo: h.repo}
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error, 1)
	go func() { _, err := LoadContext(ctx, spec); errc <- err }()
	h.awaitPartial(t)
	cancel()
	if err := within(t, 10*time.Second, "LoadContext", errc); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if st, err := os.Stat(h.shard2() + ".part"); err != nil || st.Size() != 10 {
		t.Fatalf("partial after cancel: %v %v", st, err)
	}
	// The download lock was released: a new prefetch takes it and resumes.
	h.unstall()
	if err := prefetchSpec(context.Background(), spec); err != nil {
		t.Fatal(err)
	}
	h.checkResumed(t)
}

// Review Q8: the chat endpoint loads under the request's context, so a
// client that disconnects mid-download cancels the load; the next request
// resumes it and gets the model.
func TestOpenAIChatLoadCanceledByClient(t *testing.T) {
	h := newSlowHub(t, "org/slow-chat")
	t.Setenv("LIGHT_GGUF_DIR", testtmp.Dir(t)) // the catalog scans only the fake cache
	rt := NewRuntime()
	rt.loadFn = prefetchThenFake
	rt.genFn = fakeRuntime(nil).genFn
	srv := httptest.NewServer(OpenAIHandlerLimits(rt, Limits{AllowDownload: true}))
	defer srv.Close()
	body := `{"model":"` + h.repo + `","messages":[{"role":"user","content":"hi"}]}`
	post := func(ctx context.Context) (*http.Response, error) {
		req, _ := http.NewRequestWithContext(ctx, "POST", srv.URL+"/v1/chat/completions", strings.NewReader(body))
		return http.DefaultClient.Do(req)
	}

	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error, 1)
	go func() {
		resp, err := post(ctx)
		if err == nil {
			resp.Body.Close()
		}
		errc <- err
	}()
	h.awaitPartial(t)
	cancel()
	if err := within(t, 10*time.Second, "client", errc); err == nil {
		t.Fatal("canceled request completed")
	}
	waitIdle(t, rt) // the abandoned load stops: nobody waits for it
	if rt.Model() != nil {
		t.Fatal("canceled load installed a model")
	}

	h.unstall()
	resp, err := post(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("second request: status %d", resp.StatusCode)
	}
	if m := rt.Model(); m == nil || m.Spec.ID != h.repo {
		t.Fatalf("loaded %+v", m)
	}
	h.checkResumed(t)
}

// Review Q8: a load two requests wait on survives one of them leaving,
// and is canceled only when the last one leaves.
func TestRuntimeLoadSharedByWaiters(t *testing.T) {
	type loadCall struct {
		ctx     context.Context
		release chan struct{}
	}
	calls := make(chan loadCall, 4)
	rt := NewRuntime()
	rt.loadFn = func(ctx context.Context, s Spec) (*Model, error) {
		c := loadCall{ctx, make(chan struct{})}
		calls <- c
		select {
		case <-c.release:
			return &Model{Spec: s}, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	type result struct {
		l   *Lease
		err error
	}
	start := func(ctx context.Context, spec Spec) <-chan result {
		ch := make(chan result, 1)
		go func() {
			l, err := rt.LoadAndAcquireContext(ctx, spec)
			ch <- result{l, err}
		}()
		return ch
	}
	waiters := func(n int) {
		t.Helper()
		for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(time.Millisecond) {
			rt.mu.Lock()
			got := -1
			if rt.pending != nil {
				got = rt.pending.waiters
			}
			rt.mu.Unlock()
			if got == n {
				return
			}
			if time.Now().After(deadline) {
				t.Fatalf("waiters = %d, want %d", got, n)
			}
		}
	}
	get := func(ch <-chan result) result {
		t.Helper()
		select {
		case r := <-ch:
			return r
		case <-time.After(10 * time.Second):
			t.Fatal("LoadAndAcquireContext did not return")
			return result{}
		}
	}
	spec := Spec{ID: "m", Repo: "org/m"}

	// A starts the load, B joins it, A leaves: B gets the model.
	ctxA, cancelA := context.WithCancel(context.Background())
	a := start(ctxA, spec)
	c := <-calls
	b := start(context.Background(), spec)
	waiters(2)
	if _, err := rt.LoadAndAcquireContext(context.Background(), Spec{ID: "other"}); !errors.Is(err, ErrBusy) {
		t.Fatalf("a different load during the load: %v, want ErrBusy", err)
	}
	cancelA()
	if r := get(a); !errors.Is(r.err, context.Canceled) || r.l != nil {
		t.Fatalf("A: %+v, want context.Canceled", r)
	}
	if c.ctx.Err() != nil {
		t.Fatal("A leaving canceled the load B waits on")
	}
	close(c.release)
	rb := get(b)
	if rb.err != nil || rb.l == nil || rb.l.Model().Spec.ID != "m" {
		t.Fatalf("B: %+v", rb)
	}
	if _, err := rt.Acquire(nil); !errors.Is(err, ErrBusy) {
		t.Fatalf("Acquire while B holds the lease: %v", err)
	}
	rb.l.Release()

	// Both stay: the first to return gets the lease, the other ErrBusy.
	if err := rt.Unload(); err != nil {
		t.Fatal(err)
	}
	spec2 := Spec{ID: "m2", Repo: "org/m2"}
	a = start(context.Background(), spec2)
	c = <-calls
	b = start(context.Background(), spec2)
	waiters(2)
	close(c.release)
	ra, rb := get(a), get(b)
	if (ra.l == nil) == (rb.l == nil) {
		t.Fatalf("leases: A %+v, B %+v; want exactly one", ra, rb)
	}
	for _, r := range []result{ra, rb} {
		if r.l == nil && !errors.Is(r.err, ErrBusy) {
			t.Fatalf("the waiter without the lease: %v, want ErrBusy", r.err)
		}
		if r.l != nil {
			r.l.Release()
		}
	}

	// Both leave: the load is canceled and nothing is installed.
	if err := rt.Unload(); err != nil {
		t.Fatal(err)
	}
	spec3 := Spec{ID: "m3", Repo: "org/m3"}
	ctxA, cancelA = context.WithCancel(context.Background())
	ctxB, cancelB := context.WithCancel(context.Background())
	a = start(ctxA, spec3)
	c = <-calls
	b = start(ctxB, spec3)
	waiters(2)
	cancelA()
	cancelB()
	for _, ch := range []<-chan result{a, b} {
		if r := get(ch); !errors.Is(r.err, context.Canceled) {
			t.Fatalf("%+v, want context.Canceled", r)
		}
	}
	select {
	case <-c.ctx.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("load not canceled after its last waiter left")
	}
	waitIdle(t, rt)
	if rt.Model() != nil {
		t.Fatal("canceled load installed a model")
	}
	// An already-canceled request does not drop the loaded model.
	rt.loadFn = prefetchThenFake
	if _, err := rt.Load(Spec{ID: "kept"}); err != nil {
		t.Fatal(err)
	}
	if _, err := rt.LoadAndAcquireContext(ctxA, Spec{ID: "other"}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled request: %v", err)
	}
	if m := rt.Model(); m == nil || m.Spec.ID != "kept" {
		t.Fatalf("model after a canceled request: %+v", m)
	}
}
