//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"
	"runtime"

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

func init() {
	registry.SetFallback(device.KindMetal, func(k registry.Key) (registry.Kernel, bool) {
		cpu, err := registry.Lookup(registry.Key{Op: k.Op, Dev: device.KindCPU, DType: k.DType})
		if err != nil {
			return nil, false
		}
		return func(ctx *registry.Context) error { return runOnCPU(cpu, ctx) }, true
	})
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
