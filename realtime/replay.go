//go:build !nowebgpu

package realtime

import (
	"errors"
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/tensor"

	_ "github.com/sushvibez/light/ops" // registers the WebGPU kernels
)

// Stats describes a recorded plan: commands per Run, zero fills left out,
// and the memory the plan holds.
type Stats = wgpudev.PlanStats

// Plan is a recorded forward (see Record).
type Plan struct {
	p  *wgpudev.Plan
	fn func() error // holds what the recorded closure captured

	checked *tensor.Tensor // last tensor Write validated
}

// Record runs fn once on the WebGPU device, eagerly, and returns a plan
// that repeats its GPU work. fn's results are valid after Record and are
// rewritten by every Run. Only fn may use the device while it runs.
func Record(fn func() error) (plan *Plan, err error) {
	d, err := wgpudev.Get()
	if err != nil {
		return nil, err
	}
	if err := d.BeginRecord(); err != nil {
		return nil, err
	}
	ended := false
	defer func() {
		if !ended {
			d.AbortRecord()
		}
	}()
	if err := fn(); err != nil {
		return nil, err
	}
	ended = true
	p, err := d.EndRecord()
	if err != nil {
		return nil, err
	}
	return &Plan{p: p, fn: fn}, nil
}

// Run submits one frame: the recorded commands in one command buffer. It
// does not wait for the GPU; reading a result (tensor.To(CPU)) or Sync
// does. No Go allocations.
func (p *Plan) Run() error { return p.p.Run() }

// Write uploads a frame's input bytes into t (a contiguous WebGPU tensor,
// typically the recorded function's input) before the next Run. len(data)
// must be a multiple of 4 and at most t's size. No Go allocations.
func (p *Plan) Write(t *tensor.Tensor, data []byte) error {
	if t != p.checked { // the layout check allocates: do it once per tensor
		if t.Device().Kind() != device.KindWebGPU || !t.IsContiguous() {
			return errors.New("realtime: Plan.Write needs a contiguous WebGPU tensor")
		}
		p.checked = t
	}
	if n := t.DType().ByteSize(t.NumElements()); len(data) > n {
		return fmt.Errorf("realtime: Plan.Write: %d bytes into a %d-byte tensor", len(data), n)
	}
	return p.p.Write(t.Storage().WebGPUBuffer().Buf, uint64(t.Offset()*t.DType().Size()), data)
}

// Stats describes the plan.
func (p *Plan) Stats() Stats { return p.p.Stats() }

// Release frees the plan's bind groups and parameters and returns the
// buffers it held (tensors still referenced keep theirs).
func (p *Plan) Release() {
	p.p.Release()
	p.fn, p.checked = nil, nil
}

// Counters reports the command buffers submitted and the dispatches issued
// on the WebGPU device so far (eager and replayed), for tests and
// profiling.
func Counters() (submits, dispatches uint64) {
	d, err := wgpudev.Get()
	if err != nil {
		return 0, 0
	}
	submits, dispatches, _ = d.Counters()
	return submits, dispatches
}

// Sync blocks until the GPU has finished all submitted work.
func Sync() error {
	d, err := wgpudev.Get()
	if err != nil {
		return err
	}
	d.Synchronize()
	return d.Err() // gpu.ErrDeviceLost after a driver reset
}
