package registry

import (
	"fmt"
	"runtime"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// Key identifies a kernel by operation name, device kind, and element type.
type Key struct {
	Op    string
	Dev   device.Kind
	DType dtype.DType
}

// String renders a human-readable form for error messages.
func (k Key) String() string {
	return fmt.Sprintf("%s/%v/%v", k.Op, k.Dev, k.DType)
}

// Context is the bundle a kernel receives: inputs, the pre-allocated output,
// and an opaque attribute map for op-specific scalar arguments.
type Context struct {
	Inputs []*tensor.Tensor
	Output *tensor.Tensor
	Attrs  map[string]any
}

// Kernel is the signature every registered op implementation satisfies.
type Kernel func(ctx *Context) error

var (
	mu       sync.RWMutex
	kernels  = make(map[Key]Kernel)
	regEvent = make(chan Key, 256) //nolint:unused // reserved for later introspection
)

// Register inserts a kernel into the dispatch table. Duplicate registration
// for the same Key panics — each op/device/dtype triple must have exactly
// one implementation.
//
// The stored kernel keeps ctx (so its tensors) reachable until fn returns.
// A device kernel reads device addresses out of the tensors and may then
// allocate (a cuDNN workspace, a scratch buffer) before it queues its
// work; a tensor already dead to the compiler could have its storage
// cleanup hand that same memory to the allocation in between.
func Register(k Key, fn Kernel) {
	mu.Lock()
	defer mu.Unlock()
	if _, exists := kernels[k]; exists {
		panic(fmt.Sprintf("registry: duplicate kernel for %s", k))
	}
	kernels[k] = func(ctx *Context) error {
		err := fn(ctx)
		runtime.KeepAlive(ctx)
		return err
	}
}

// Lookup finds a kernel. Returns ErrKernelNotFound if no match and the
// device kind has no fallback (SetFallback) that takes the key.
func Lookup(k Key) (Kernel, error) {
	mu.RLock()
	fn, ok := kernels[k]
	fb := fallbacks[k.Dev]
	mu.RUnlock()
	if ok {
		return fn, nil
	}
	if fb != nil {
		if fn, ok := fb(k); ok {
			return fn, nil
		}
	}
	return nil, fmt.Errorf("registry: %w: %s", ErrKernelNotFound, k)
}

// Fallback supplies a kernel for a key its device kind has none for,
// typically the CPU kernel run in place on a device whose memory the host
// can address (Metal's shared buffers). ok is false when it has none.
type Fallback func(k Key) (fn Kernel, ok bool)

var fallbacks = map[device.Kind]Fallback{}

// SetFallback installs the fallback for a device kind. Only the native
// Metal backend uses one; CUDA and WebGPU report missing kernels.
func SetFallback(kind device.Kind, fb Fallback) {
	mu.Lock()
	defer mu.Unlock()
	fallbacks[kind] = fb
}

// ErrKernelNotFound is returned by Lookup when no kernel is registered.
var ErrKernelNotFound = errorString("kernel not found")

// ErrUnsupported is returned by a kernel that does not handle these
// arguments (and did nothing), so the caller takes its general path.
var ErrUnsupported = errorString("kernel does not support these arguments")

// errorString is a lightweight error sentinel type.
type errorString string

func (e errorString) Error() string { return string(e) }

// Registered returns a snapshot of currently-registered keys, useful for
// diagnostics and tests.
func Registered() []Key {
	mu.RLock()
	defer mu.RUnlock()
	out := make([]Key, 0, len(kernels))
	for k := range kernels {
		out = append(out, k)
	}
	return out
}

var (
	fbMu     sync.Mutex
	fbCounts = map[device.Kind]map[string]int{}
)

// NoteFallback counts one call of op (keyed by dt) that ran through kind's
// fallback rather than a native kernel. Backends with a fallback call it;
// FallbackCounts reads the tally (tests log it to show what is left).
func NoteFallback(kind device.Kind, op string, dt dtype.DType) {
	fbMu.Lock()
	defer fbMu.Unlock()
	m := fbCounts[kind]
	if m == nil {
		m = map[string]int{}
		fbCounts[kind] = m
	}
	m[op+"/"+dt.String()]++
}

// FallbackCounts returns the calls per "op/dtype" that ran through kind's
// fallback since the last reset, and clears the tally when reset is set.
func FallbackCounts(kind device.Kind, reset bool) map[string]int {
	fbMu.Lock()
	defer fbMu.Unlock()
	out := make(map[string]int, len(fbCounts[kind]))
	for k, v := range fbCounts[kind] {
		out[k] = v
	}
	if reset {
		delete(fbCounts, kind)
	}
	return out
}
