//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// The CPU fallback. Metal buffers are shared memory, so an op without a
// Metal kernel runs its CPU kernel on CPU views of the very same bytes:
// wait for the GPU, wrap each Metal tensor's buffer as a CPU tensor with
// the same shape, strides and offset, run the CPU kernel. Outputs and any
// inputs the kernel updates in place (KV caches, optimizer state) are
// written straight into the Metal buffers, and GPU work queued afterwards
// sees them (host writes before a command buffer is committed are
// visible to it). The cost is a GPU sync per fallback op, not a copy.
//
// Every fallback call is counted (registry.FallbackCounts; the Metal model
// tests log the tally). LIGHT_METAL_TRACE=1 also prints each op the first
// time it falls back, with its input shapes, to stderr.

// declined are optional fused kernels whose callers have a generic path
// built from other ops when the kernel is missing (as on WebGPU): taking
// the CPU kernel would sync the GPU for work Metal kernels already cover.
var declined = map[string]bool{
	"conv3d_fused":           true, // Pad, Conv3d, activation, Add
	"conv2d_fused":           true, // Conv2d, activation, Add
	"decode_attn":            true, // the unfused attention ops
	"kv_append":              true, // Narrow + Assign
	"rope_partial":           true, // Narrow, RoPE, Concat
	"gated_rmsnorm_silu":     true, // RMSNorm, SiLU, Mul
	"gated_delta_rule_fused": true, // the unfused GatedDeltaRule path
}

func init() {
	registry.SetFallback(device.KindMetal, func(k registry.Key) (registry.Kernel, bool) {
		if declined[k.Op] {
			return nil, false
		}
		cpu, err := registry.Lookup(registry.Key{Op: k.Op, Dev: device.KindCPU, DType: k.DType})
		if err != nil {
			return nil, false
		}
		return func(ctx *registry.Context) error {
			noteFallback(k.Op, k.DType, ctx)
			return runOnCPU(cpu, ctx)
		}, true
	})
}

var (
	traceOn   = os.Getenv("LIGHT_METAL_TRACE") == "1"
	traceMu   sync.Mutex
	traceSeen = map[string]bool{}
)

// noteFallback counts a CPU-fallback call and traces its first occurrence.
func noteFallback(op string, dt dtype.DType, ctx *registry.Context) {
	registry.NoteFallback(device.KindMetal, op, dt)
	if !traceOn {
		return
	}
	name := op + "/" + dt.String()
	traceMu.Lock()
	seen := traceSeen[name]
	traceSeen[name] = true
	traceMu.Unlock()
	if seen {
		return
	}
	var b strings.Builder
	for i, t := range ctx.Inputs {
		if i > 0 {
			b.WriteString(", ")
		}
		if t == nil {
			b.WriteString("nil")
			continue
		}
		fmt.Fprintf(&b, "%v%v", t.DType(), t.Shape().Dims())
	}
	out := "nil"
	if ctx.Output != nil {
		out = fmt.Sprintf("%v%v", ctx.Output.DType(), ctx.Output.Shape().Dims())
	}
	fmt.Fprintf(os.Stderr, "metal: CPU fallback %s (inputs %s; output %s)\n", name, b.String(), out)
}

// onCPU runs op's CPU kernel for ctx (a launcher's way out for arguments
// its Metal kernel does not take). DType is the first input's, as the
// registry keys it for most ops.
func onCPU(op string, ctx *registry.Context) error {
	dt := ctx.Output.DType()
	if len(ctx.Inputs) > 0 && ctx.Inputs[0] != nil {
		dt = ctx.Inputs[0].DType()
	}
	return onCPUAs(op, dt, ctx)
}

// onCPUAs is onCPU for an op keyed by another dtype (matmul_w16: the
// weight's).
func onCPUAs(op string, dt dtype.DType, ctx *registry.Context) error {
	k, err := registry.Lookup(registry.Key{Op: op, Dev: device.KindCPU, DType: dt})
	if err != nil {
		return fmt.Errorf("metal %s: no Metal kernel for these arguments and no CPU kernel: %w", op, err)
	}
	noteFallback(op, dt, ctx)
	return runOnCPU(k, ctx)
}

func runOnCPU(k registry.Kernel, ctx *registry.Context) error {
	d, err := dev()
	if err != nil {
		return err
	}
	if err := d.Flush(); err != nil {
		return err
	}
	in := make([]*tensor.Tensor, len(ctx.Inputs))
	for i, t := range ctx.Inputs {
		if in[i], err = hostView(t); err != nil {
			return err
		}
	}
	out, err := hostView(ctx.Output)
	if err != nil {
		return err
	}
	err = k(&registry.Context{Inputs: in, Output: out, Attrs: ctx.Attrs})
	runtime.KeepAlive(ctx) // the Metal tensors own the bytes the views alias
	return err
}

// hostView is t itself off Metal, else a CPU tensor over t's shared
// buffer with t's shape, strides and offset (no copy).
func hostView(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t == nil || t.Device().Kind() != device.KindMetal {
		return t, nil
	}
	s := t.Storage()
	b := s.MetalBuffer().HostBytes()
	if len(b) < s.Bytes() {
		return nil, fmt.Errorf("metal: buffer of %d bytes behind a %d-byte storage", len(b), s.Bytes())
	}
	cs := storage.WrapCPU(s.DType(), s.Len(), b[:s.Bytes()])
	dims := t.Shape().Dims()
	if t.Offset() == 0 && t.IsContiguous() && t.NumElements() == s.Len() {
		return tensor.FromStorage(cs, dims)
	}
	base, err := tensor.FromStorage(cs, []int{s.Len()})
	if err != nil {
		return nil, err
	}
	return base.AsStrided(dims, t.Strides().Slice(), t.Offset())
}
