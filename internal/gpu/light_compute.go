//go:build !js

package gpu

import (
	"fmt"
	"runtime"
	"unsafe"

	"github.com/sushvibez/light/internal/ffi"
)

// Light's additions to the vendored gfx compute surface: bind groups over
// buffer sub-ranges, buffer clears, copies and readback at offsets, and
// adapter details. Everything else in this package is gfx's code as is.

var (
	addr_wgpuCommandEncoderClearBuffer uintptr
	addr_wgpuDeviceGetLimits           uintptr // optional: 0 when the library lacks it
)

// bindLight resolves the symbols only these additions use.
func bindLight(lib *ffi.Lib) {
	addr_wgpuCommandEncoderClearBuffer = lib.MustSym("wgpuCommandEncoderClearBuffer")
	addr_wgpuDeviceGetLimits, _ = lib.Sym("wgpuDeviceGetLimits")
}

// TextureStorageBinding is the usage a texture needs to be written by a
// compute shader (texture_storage_2d).
const TextureStorageBinding TextureUsage = 0x08

// BufferBinding binds bytes [Offset, Offset+Size) of Buffer at a binding
// index (Size 0: to the end of the buffer). When View is set the entry
// binds that texture view instead (a texture_2d or texture_storage_2d).
type BufferBinding struct {
	Binding      int
	Buffer       *Buffer
	Offset, Size uint64
	View         *TextureView
}

// CreateBufferBindGroup creates a bind group of storage / uniform buffer
// ranges (and texture views) for layout.
func (d *Device) CreateBufferBindGroup(layout *BindGroupLayout, entries []BufferBinding) *BindGroup {
	raw := make([]bindGroupEntry, len(entries))
	for i, e := range entries {
		if e.View != nil {
			raw[i] = bindGroupEntry{binding: uint32(e.Binding), textureView: e.View.h}
			continue
		}
		size := e.Size
		if size == 0 {
			size = uint64(e.Buffer.size) - e.Offset
		}
		raw[i] = bindGroupEntry{binding: uint32(e.Binding), buffer: e.Buffer.h, offset: e.Offset, size: size}
	}
	desc := bindGroupDescriptor{layout: layout.h, entryCount: uintptr(len(raw))}
	if len(raw) > 0 {
		desc.entries = uintptr(unsafe.Pointer(&raw[0]))
	}
	h := wgpuDeviceCreateBindGroup(d.h, &desc)
	runtime.KeepAlive(raw)
	return &BindGroup{h}
}

// Valid reports whether the buffer handle is non-nil (creation can fail).
func (b *Buffer) Valid() bool { return b != nil && b.h != 0 }

// CopyBufferToBuffer records a copy of size bytes (4-byte multiples).
func (e *CommandEncoder) CopyBufferToBuffer(src *Buffer, srcOff uint64, dst *Buffer, dstOff, size uint64) {
	wgpuCommandEncoderCopyBufferToBuffer(e.h, src.h, srcOff, dst.h, dstOff, size)
}

// ClearBuffer records a zero fill of size bytes of b at off (4-byte multiples).
func (e *CommandEncoder) ClearBuffer(b *Buffer, off, size uint64) {
	ffi.Call(addr_wgpuCommandEncoderClearBuffer, e.h, b.h, uintptr(off), uintptr(size), 0, 0)
}

// Poll processes completed GPU work; with wait it blocks until the queue is
// idle.
func (d *Device) Poll(wait bool) {
	var w uint32
	if wait {
		w = 1
	}
	if deviceLost.Load() {
		return
	}
	wgpuDevicePoll(d.h, w, nil)
}

// ReadBufferAt copies size bytes of b from byte offset off back to the host,
// blocking until the GPU is done (b needs BufferCopySrc; off and size are
// 4-byte multiples).
func (d *Device) ReadBufferAt(q *Queue, b *Buffer, off uint64, size int) ([]byte, error) {
	if deviceLost.Load() {
		return nil, ErrDeviceLost
	}
	staging := d.CreateBuffer(BufferMapRead|BufferCopyDst, size)
	defer staging.Release()
	enc := d.CreateCommandEncoder()
	enc.CopyBufferToBuffer(b, off, staging, 0, uint64(size))
	q.Submit(enc.Finish())

	mapResult.Lock()
	defer mapResult.Unlock()
	mapResult.fired = false
	issueBufferMapAsync(staging.h, mapModeRead, 0, uintptr(size),
		bufferMapCallbackInfo{mode: callbackModeAllowSpontaneous, callback: mapCallback()})
	d.Poll(true)
	if deviceLost.Load() {
		return nil, ErrDeviceLost
	}
	if !mapResult.fired || mapResult.status != 1 {
		return nil, fmt.Errorf("gpu: buffer map failed (fired=%v status=%d)", mapResult.fired, mapResult.status)
	}
	ptr := wgpuBufferGetMappedRange(staging.h, 0, uintptr(size))
	if ptr == nil {
		return nil, fmt.Errorf("gpu: GetMappedRange returned nil")
	}
	out := make([]byte, size)
	copy(out, unsafe.Slice((*byte)(ptr), size))
	wgpuBufferUnmap(staging.h)
	return out, nil
}

// Info reports the adapter's device name and backend (Vulkan, D3D12, ...).
func (a *Adapter) Info() (name, backend string) {
	var ai adapterInfo
	wgpuAdapterGetInfo(a.h, &ai)
	return goStringView(ai.device.data, ai.device.length), backendNames[ai.backendType]
}

// ---- per-frame replay and engine interop ----

// ComputeOp is one command of a recorded compute sequence for Replay: a
// dispatch when Pipeline is set, a copy when Src is set, otherwise a zero
// fill of Size bytes of Dst at DstOff.
type ComputeOp struct {
	Pipeline       *ComputePipeline
	Group          *BindGroup
	X, Y, Z        uint32
	Src, Dst       *Buffer
	SrcOff, DstOff uint64
	Size           uint64
}

// Replay encodes ops into one command buffer and submits it. It makes no Go
// allocations: the pass and encoder are raw handles, and slot (owned by
// the caller, on the heap) carries the command buffer handle to the submit.
func (d *Device) Replay(q *Queue, ops []ComputeOp, slot *[1]uintptr) {
	enc := wgpuDeviceCreateCommandEncoder(d.h, nil)
	var pass, pipe uintptr
	for i := range ops {
		op := &ops[i]
		if op.Pipeline != nil {
			if pass == 0 {
				pass = wgpuCommandEncoderBeginComputePass(enc, nil)
				pipe = 0
			}
			if op.Pipeline.h != pipe {
				pipe = op.Pipeline.h
				wgpuComputePassEncoderSetPipeline(pass, pipe)
			}
			wgpuComputePassEncoderSetBindGroup(pass, 0, op.Group.h, 0, nil)
			wgpuComputePassEncoderDispatch(pass, op.X, op.Y, op.Z)
			continue
		}
		if pass != 0 {
			wgpuComputePassEncoderEnd(pass)
			wgpuComputePassEncoderRelease(pass)
			pass = 0
		}
		if op.Src != nil {
			wgpuCommandEncoderCopyBufferToBuffer(enc, op.Src.h, op.SrcOff, op.Dst.h, op.DstOff, op.Size)
		} else {
			ffi.Call(addr_wgpuCommandEncoderClearBuffer, enc, op.Dst.h, uintptr(op.DstOff), uintptr(op.Size), 0, 0)
		}
	}
	if pass != 0 {
		wgpuComputePassEncoderEnd(pass)
		wgpuComputePassEncoderRelease(pass)
	}
	cb := wgpuCommandEncoderFinish(enc, nil)
	wgpuCommandEncoderRelease(enc)
	slot[0] = cb
	if q.pending != nil {
		*q.pending = 0
	}
	if deviceLost.Load() { // a submit on a lost device aborts the process
		wgpuCommandBufferRelease(cb)
		return
	}
	wgpuQueueSubmit(q.h, 1, &slot[0])
	wgpuCommandBufferRelease(cb)
}

// Handle returns the raw WGPUInstance.
func (i *Instance) Handle() uintptr { return i.h }

// Handle returns the raw WGPUAdapter.
func (a *Adapter) Handle() uintptr { return a.h }

// Handle returns the raw WGPUDevice.
func (d *Device) Handle() uintptr { return d.h }

// Handle returns the raw WGPUQueue.
func (q *Queue) Handle() uintptr { return q.h }

// Handle returns the raw WGPUBuffer.
func (b *Buffer) Handle() uintptr { return b.h }

// Handle returns the raw WGPUTexture.
func (t *Texture) Handle() uintptr { return t.h }

// WrapInstance wraps a WGPUInstance created elsewhere in this process (by
// the same wgpu-native library). Release on the wrapper releases the handle,
// so a borrower simply never calls it.
func WrapInstance(h uintptr) *Instance { return &Instance{h} }

// WrapAdapter wraps a WGPUAdapter of instance inst created elsewhere.
func WrapAdapter(h, inst uintptr) *Adapter { return &Adapter{h: h, inst: inst} }

// WrapDevice wraps a WGPUDevice created elsewhere. Its limits are read with
// wgpuDeviceGetLimits (WebGPU's defaults when that fails). Uncaptured
// errors go to whatever callback its creator installed, so ErrorCount does
// not see them.
func WrapDevice(h uintptr) *Device {
	lim := Limits{MaxBufferSize: MaxBufferSize, MaxStorageBindingSize: MaxStorageBindingSize}
	if addr_wgpuDeviceGetLimits != 0 {
		have := new(wgpuLimits) // on the heap: its address crosses the FFI as a uintptr
		if ffi.Call(addr_wgpuDeviceGetLimits, h, uintptr(unsafe.Pointer(have)), 0, 0, 0, 0) == 1 {
			lim = Limits{MaxBufferSize: int64(have.maxBufferSize), MaxStorageBindingSize: int64(have.maxStorageBufferBindingSize)}
		}
		runtime.KeepAlive(have)
	}
	return &Device{h: h, limits: lim}
}

// WrapBuffer wraps a WGPUBuffer of size bytes created elsewhere.
func WrapBuffer(h uintptr, size int) *Buffer { return &Buffer{h: h, size: size} }

// WrapTexture wraps a WGPUTexture created elsewhere (bpt: bytes per texel,
// for ReadTexture; 4 for RGBA8).
func WrapTexture(h uintptr, bpt int) *Texture { return &Texture{h: h, bpt: bpt} }
