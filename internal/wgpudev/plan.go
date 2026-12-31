//go:build !nowebgpu

package wgpudev

import (
	"errors"
	"fmt"
	"sync"

	"github.com/sushvibez/light/internal/gpu"
)

// Per-frame replay. BeginRecord / EndRecord capture everything a fixed-shape
// forward sends to the GPU (dispatches, device copies, zero fills) while it
// runs eagerly once, and turn it into a Plan: every buffer allocated during
// the recording stays with the plan, the per-dispatch parameters move into
// one buffer of the plan's own, and every bind group is created once.
// Plan.Run then encodes the same commands into one command buffer and
// submits it, with no allocation, no parameter staging and no bind group
// creation: the host cost per frame is the encoding of N dispatches.
//
// WebGPU command buffers are single-use, so "replay" re-encodes; what is
// saved is everything around the encoding. Render bundles, the WebGPU form
// of a reusable command list, exist for render passes only.

// recBind is one binding of a recorded dispatch.
type recBind struct {
	kind      BindKind
	buf       *gpu.Buffer
	off, size uint64
	view      *gpu.TextureView
	param     []byte // a Param's bytes (nil for buffer and texture bindings)
}

// recOp is one recorded command: a dispatch when pe is set, a copy when src
// is set, otherwise a zero fill of dst.
type recOp struct {
	name       string
	pe         *pipelineEntry
	binds      []recBind
	wx, wy, wz uint32

	src, dst       *gpu.Buffer
	srcOff, dstOff uint64
	size           uint64
	// allocClear marks the zero fill of a buffer allocated with zero set
	// (tensor.Zeros, and tensor.Empty, which is Zeros on WebGPU). The plan
	// drops it when the next command on that buffer overwrites all of it.
	allocClear bool
	// cut marks a submission boundary (Device.Submit while recording): the
	// replay submits the commands before it as their own command buffer.
	cut bool
}

type recording struct {
	ops      []recOp
	owned    []*Buffer
	ownedRaw map[*gpu.Buffer]bool
	err      error
}

// own pins a buffer allocated during the recording. Caller holds d.mu.
func (r *recording) own(b *Buffer, zero bool) {
	p := b.dev.pool
	p.mu.Lock()
	b.pinned, b.dead = true, false
	p.mu.Unlock()
	r.owned = append(r.owned, b)
	r.ownedRaw[b.Buf] = true
	if zero {
		// A fresh buffer is zero without a clear, a pooled one was cleared
		// eagerly; either way the replay must zero it every frame unless
		// something overwrites it first.
		r.ops = append(r.ops, recOp{dst: b.Buf, size: b.Size, allocClear: true})
	}
}

// write checks a host upload made during the recording: into a buffer the
// recording allocated it is a constant (it stays in the plan's buffer); into
// any other buffer it would not be repeated, so it is an error.
func (r *recording) write(buf *gpu.Buffer) {
	if !r.ownedRaw[buf] && r.err == nil {
		r.err = errors.New("wgpudev: a host write into a buffer made before the recording (update inputs with Plan.Write before Run, outside the recorded function)")
	}
}

func (r *recording) dispatch(name string, pe *pipelineEntry, binds []Binding, wx, wy, wz uint32) {
	rb := make([]recBind, len(binds))
	for i, b := range binds {
		rb[i] = recBind{kind: b.Kind, buf: b.Buf, off: b.Offset, size: b.Size, view: b.View}
		if b.Param != nil {
			rb[i] = recBind{kind: b.Kind, param: b.Param.data}
		}
	}
	r.ops = append(r.ops, recOp{name: name, pe: pe, binds: rb, wx: wx, wy: wy, wz: wz})
}

// fullWrite names the shaders that write every element of their
// read_write storage binding (one invocation per output element, no read
// of it), with their workgroup size.
var (
	fullWriteMu sync.RWMutex
	fullWrite   = map[string]uint32{}
)

// MarkFullWrite declares that the named shaders (workgroup size wg, one
// invocation per element) write every element of their read-write storage
// binding without reading it, so a plan may drop the zero fill of a fresh
// output buffer they overwrite. Call it from init, or before the first
// dispatch of a generated shader; wg may also be the output elements one
// workgroup writes.
func MarkFullWrite(wg uint32, names ...string) {
	fullWriteMu.Lock()
	defer fullWriteMu.Unlock()
	for _, n := range names {
		fullWrite[n] = wg
	}
}

// overwritten reports whether the zero fill ops[i] is dead: the next
// command touching its buffer overwrites the whole cleared range without
// reading it first.
func overwritten(ops []recOp, i int) bool {
	c := &ops[i]
	words := c.size / 4
	for j := i + 1; j < len(ops); j++ {
		o := &ops[j]
		if o.pe == nil {
			if o.src == c.dst {
				return false
			}
			if o.dst == c.dst {
				return o.dstOff == 0 && o.size >= c.size
			}
			continue
		}
		reads, writes := false, false
		for _, b := range o.binds {
			if b.buf != c.dst || b.param != nil || b.view != nil {
				continue
			}
			fullWriteMu.RLock()
			wg, ok := fullWrite[o.name]
			fullWriteMu.RUnlock()
			threads := uint64(o.wx) * uint64(o.wy) * uint64(o.wz) * uint64(wg)
			if ok && b.kind == ReadWriteStorage && b.off == 0 && (b.size == 0 || b.size >= c.size) && threads >= words {
				writes = true
			} else {
				reads = true
			}
		}
		if reads {
			return false
		}
		if writes {
			return true
		}
	}
	return false // never touched again: keep it (it may be the output)
}

// PlanStats describes a plan.
type PlanStats struct {
	Dispatches    int // compute dispatches per Run
	Copies        int // device-to-device copies per Run
	Clears        int // zero fills per Run
	ClearsDropped int // zero fills of fully overwritten buffers left out
	Buffers       int // buffers the plan holds (allocated while recording)
	BufferBytes   uint64
	ParamBytes    int // the plan's parameter buffer
	Submits       int // command buffers per Run (Device.Submit while recording splits)
}

// Plan is a recorded command sequence (see BeginRecord).
type Plan struct {
	d      *Device
	ops    []gpu.ComputeOp
	cuts   []int // indices into ops where a new command buffer starts
	groups []*gpu.BindGroup
	params *gpu.Buffer
	owned  []*Buffer
	slot   [1]uintptr
	stats  PlanStats
	done   bool
}

var errPlanReleased = errors.New("wgpudev: plan used after Release")

// Recording reports whether a recording is open.
func (d *Device) Recording() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.rec != nil
}

// BeginRecord starts capturing the commands sent to the device, which keep
// running eagerly as well. Work queued before it is submitted first and is
// not part of the plan. Only one goroutine may use the device until
// EndRecord: whatever it sends is captured.
func (d *Device) BeginRecord() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.rec != nil {
		return errors.New("wgpudev: a recording is already open")
	}
	d.submitLocked()
	d.rec = &recording{ownedRaw: make(map[*gpu.Buffer]bool)}
	return nil
}

// AbortRecord drops an open recording.
func (d *Device) AbortRecord() {
	d.mu.Lock()
	r := d.rec
	d.rec = nil
	d.submitLocked()
	d.mu.Unlock()
	if r != nil {
		d.unpin(r.owned)
	}
}

// EndRecord closes the recording and builds its Plan. It fails when the
// recorded work read data back to the host or wrote host data into a
// buffer made before the recording: neither would happen on replay.
func (d *Device) EndRecord() (*Plan, error) {
	d.mu.Lock()
	r := d.rec
	d.rec = nil
	d.submitLocked()
	d.mu.Unlock()
	if r == nil {
		return nil, errors.New("wgpudev: EndRecord without BeginRecord")
	}
	if r.err != nil {
		d.unpin(r.owned)
		return nil, r.err
	}
	p, err := d.build(r)
	if err != nil {
		d.unpin(r.owned)
		return nil, err
	}
	return p, nil
}

func (d *Device) build(r *recording) (*Plan, error) {
	p := &Plan{d: d, owned: r.owned}
	// Parameters: one 256-byte-aligned slot each in the plan's own buffer.
	var pbytes []byte
	poff := make([][]uint64, len(r.ops))
	for i := range r.ops {
		o := &r.ops[i]
		if o.pe == nil {
			continue
		}
		poff[i] = make([]uint64, len(o.binds))
		for k, b := range o.binds {
			if b.param == nil {
				continue
			}
			poff[i][k] = uint64(len(pbytes))
			n := (len(b.param) + slotAlign - 1) / slotAlign * slotAlign
			pbytes = append(pbytes, b.param...)
			pbytes = append(pbytes, make([]byte, n-len(b.param))...)
		}
	}
	if len(pbytes) > 0 {
		buf, err := d.newInit(gpu.BufferUniform|gpu.BufferStorage, pbytes)
		if err != nil {
			return nil, err
		}
		p.params = buf
		p.stats.ParamBytes = len(pbytes)
	}
	for i := range r.ops {
		o := &r.ops[i]
		switch {
		case o.cut:
			if n := len(p.ops); n > 0 && (len(p.cuts) == 0 || p.cuts[len(p.cuts)-1] != n) {
				p.cuts = append(p.cuts, n)
			}
		case o.pe != nil:
			entries := make([]gpu.BufferBinding, len(o.binds))
			for k, b := range o.binds {
				if b.param != nil {
					entries[k] = gpu.BufferBinding{Binding: k, Buffer: p.params, Offset: poff[i][k], Size: uint64(len(b.param))}
					continue
				}
				entries[k] = gpu.BufferBinding{Binding: k, Buffer: b.buf, Offset: b.off, Size: b.size, View: b.view}
			}
			bg := d.Device.CreateBufferBindGroup(o.pe.layout, entries)
			p.groups = append(p.groups, bg)
			p.ops = append(p.ops, gpu.ComputeOp{Pipeline: o.pe.pipeline, Group: bg, X: o.wx, Y: o.wy, Z: o.wz})
			p.stats.Dispatches++
		case o.src != nil:
			p.ops = append(p.ops, gpu.ComputeOp{Src: o.src, SrcOff: o.srcOff, Dst: o.dst, DstOff: o.dstOff, Size: o.size})
			p.stats.Copies++
		default:
			if o.allocClear && overwritten(r.ops, i) {
				p.stats.ClearsDropped++
				continue
			}
			p.ops = append(p.ops, gpu.ComputeOp{Dst: o.dst, DstOff: o.dstOff, Size: o.size})
			p.stats.Clears++
		}
	}
	if n := len(p.cuts); n > 0 && p.cuts[n-1] == len(p.ops) {
		p.cuts = p.cuts[:n-1] // nothing after the last cut
	}
	p.stats.Submits = len(p.cuts) + 1
	p.stats.Buffers = len(r.owned)
	for _, b := range r.owned {
		p.stats.BufferBytes += b.class
	}
	return p, nil
}

// Stats describes the plan.
func (p *Plan) Stats() PlanStats { return p.stats }

// Run submits the plan's commands as one command buffer, or one per
// segment between the boundaries Device.Submit marked while recording
// (after any eager work still open). It does not wait for the GPU and makes no Go
// allocations.
func (p *Plan) Run() error {
	d := p.d
	d.mu.Lock()
	defer d.mu.Unlock()
	if p.done {
		return errPlanReleased
	}
	if d.rec != nil {
		return errors.New("wgpudev: Plan.Run during a recording")
	}
	if gpu.DeviceLost() {
		return gpu.ErrDeviceLost
	}
	d.submitLocked()
	start := 0
	for _, c := range p.cuts {
		d.Device.Replay(d.Queue, p.ops[start:c], &p.slot)
		start = c
	}
	d.Device.Replay(d.Queue, p.ops[start:], &p.slot)
	d.Submits += uint64(len(p.cuts) + 1)
	d.Dispatches += uint64(p.stats.Dispatches)
	d.Clears += uint64(p.stats.Clears)
	d.pending += len(p.cuts) + 1
	if d.pending >= maxPendingSubmits {
		d.flushLocked()
	}
	return nil
}

// Write uploads host data into buf at byte offset off, queue-ordered
// before the next Run: the per-frame input update. Unlike Device.Write it
// never waits on the GPU (wgpu stages the bytes). With len(data) a multiple
// of 4 it makes no Go allocations.
func (p *Plan) Write(buf *gpu.Buffer, off uint64, data []byte) error {
	if len(data) == 0 {
		return nil
	}
	if len(data)%4 != 0 || off%4 != 0 {
		return fmt.Errorf("wgpudev: Plan.Write: offset %d and length %d must be multiples of 4", off, len(data))
	}
	d := p.d
	d.mu.Lock()
	defer d.mu.Unlock()
	if p.done {
		return errPlanReleased
	}
	d.submitLocked()
	d.Queue.WriteBuffer(buf, int(off), data)
	return nil
}

// Release frees the plan's bind groups and parameter buffer and hands its
// buffers back: those whose tensors are gone return to the pool, the
// others (the output a caller still holds) are freed with their tensors.
func (p *Plan) Release() {
	d := p.d
	d.mu.Lock()
	if p.done {
		d.mu.Unlock()
		return
	}
	p.done = true
	d.submitLocked()
	for _, bg := range p.groups {
		bg.Release() // wgpu keeps a group alive until submitted work using it ends
	}
	if p.params != nil {
		p.params.Release()
	}
	p.groups, p.ops, p.params = nil, nil, nil
	d.mu.Unlock()
	d.unpin(p.owned)
	p.owned = nil
}

// unpin returns pinned buffers: dead ones go to the pool, live ones are
// freed by their tensors later.
func (d *Device) unpin(bufs []*Buffer) {
	var dead []*Buffer
	d.pool.mu.Lock()
	for _, b := range bufs {
		b.pinned = false
		if b.dead {
			b.dead = false
			dead = append(dead, b)
		}
	}
	d.pool.mu.Unlock()
	for _, b := range dead {
		d.pool.put(b)
	}
}
