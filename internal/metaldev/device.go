//go:build darwin && arm64 && !nometal

package metaldev

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/internal/ffi"
)

// ErrNoDevice is returned when MTLCreateSystemDefaultDevice gives no device
// (a VM without GPU access, or LIGHT_METAL=off).
var ErrNoDevice = errors.New("metaldev: no Metal device")

// Device is the process-wide Metal context.
//
// Work is batched: Run encodes dispatches into one open compute command
// encoder (serial dispatch type, so each dispatch sees the previous one's
// writes) and commits the command buffer every maxBatch dispatches without
// waiting. Flush commits and waits for everything, then checks every
// committed command buffer's status and error; a failure is sticky (Err).
//
// Host access: buffers are MTLStorageModeShared, so the CPU reads and
// writes them in place (unified memory). A buffer remembers the serial of
// the last batch that bound it; Read and Write wait only when that batch
// has not completed. Freed buffers go back to the pool only once the GPU
// can no longer touch them.
type Device struct {
	Name            string
	UnifiedMemory   bool
	MaxBufferLength uint64
	WorkingSetSize  uint64 // recommendedMaxWorkingSetSize

	mu    sync.Mutex
	dev   id
	queue id

	cb, enc    id     // open batch, 0 when none
	dispatches int    // dispatches in the open batch
	serial     uint64 // serial of the open (or next) batch
	completed  uint64 // every batch with serial <= completed has finished
	inflight   []flight
	err        error // sticky command-buffer failure

	grid, tg mtlSize // dispatch arguments (heap, passed by pointer)

	libs  map[string]id
	pipes map[string]*pipeline

	pool      map[uint64][]*Buffer
	retired   []*Buffer
	poolBytes uint64
	liveBytes uint64

	submits, dispatched uint64
}

type flight struct {
	cb     id
	serial uint64
}

type pipeline struct {
	pso       id
	maxThread int
	width     int
}

const (
	maxBatch    = 64 // dispatches per command buffer
	maxInflight = 4  // committed, unwaited command buffers before Run waits
)

var (
	once    sync.Once
	theDev  *Device
	openErr error
)

// Get returns the singleton device, opening it on first use.
func Get() (*Device, error) {
	once.Do(func() { theDev, openErr = open() })
	return theDev, openErr
}

func open() (*Device, error) {
	if v := os.Getenv("LIGHT_METAL"); v == "off" || v == "0" {
		return nil, ErrNoDevice
	}
	if err := loadLibs(); err != nil {
		return nil, fmt.Errorf("metaldev: %w", err)
	}
	registerSelectors()
	d := &Device{
		serial: 1,
		libs:   map[string]id{},
		pipes:  map[string]*pipeline{},
		pool:   map[uint64][]*Buffer{},
	}
	var err error
	withPool(func() {
		d.dev = id(ffi.Call(fnNewDevice, 0, 0, 0, 0, 0, 0)) // "Create" rule: +1, kept for the process
		if d.dev == 0 {
			err = ErrNoDevice
			return
		}
		d.Name = goString(id(msg0(d.dev, selector("name"))))
		d.UnifiedMemory = isYES(msg0(d.dev, selector("hasUnifiedMemory")))
		d.MaxBufferLength = uint64(msg0(d.dev, selector("maxBufferLength")))
		d.WorkingSetSize = uint64(msg0(d.dev, selector("recommendedMaxWorkingSetSize")))
		d.queue = id(msg0(d.dev, selNewQueue))
		if d.queue == 0 {
			err = errors.New("metaldev: newCommandQueue returned nil")
		}
	})
	if err != nil {
		return nil, err
	}
	return d, nil
}

// Err returns the first command-buffer failure, if any. Results computed
// after it are not trustworthy.
func (d *Device) Err() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.err
}

// Counters returns command buffers committed and dispatches encoded.
func (d *Device) Counters() (submits, dispatches uint64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.submits, d.dispatched
}

// ---- pipelines ----

// pipelineLocked returns the compute pipeline for function fn of library
// lib, compiling src (MSL) the first time lib is seen.
func (d *Device) pipelineLocked(lib, src, fn string) (*pipeline, error) {
	key := lib + "/" + fn
	if p, ok := d.pipes[key]; ok {
		return p, nil
	}
	l, ok := d.libs[lib]
	if !ok {
		var err error
		if l, err = d.compileLocked(lib, src); err != nil {
			return nil, err
		}
		d.libs[lib] = l
	}
	var p *pipeline
	var err error
	withPool(func() {
		name := nsString(fn)
		f := id(msg1(l, selNewFunction, uintptr(name)))
		release(name)
		if f == 0 {
			err = fmt.Errorf("metaldev: library %s has no function %q", lib, fn)
			return
		}
		var nsErr id
		pso := id(msg2(d.dev, selNewPipeline, uintptr(f), uintptr(unsafe.Pointer(&nsErr))))
		release(f)
		if pso == 0 {
			err = fmt.Errorf("metaldev: pipeline %s: %s", key, errorText(nsErr))
			return
		}
		p = &pipeline{
			pso:       pso,
			maxThread: int(msg0(pso, selMaxThreads)),
			width:     int(msg0(pso, selExecWidth)),
		}
	})
	if err != nil {
		return nil, err
	}
	d.pipes[key] = p
	return p, nil
}

func (d *Device) compileLocked(lib, src string) (id, error) {
	var l id
	var err error
	withPool(func() {
		opts := id(msg0(class("MTLCompileOptions"), selector("new")))
		// Fast math is on by default; it changes exp / division / NaN
		// handling enough to break CPU parity, so it is turned off.
		// (Deprecated in favour of mathMode on macOS 15, still honoured.)
		msg1(opts, selector("setFastMathEnabled:"), 0)
		source := nsString(src)
		var nsErr id
		l = id(msg3(d.dev, selNewLibrary, uintptr(source), uintptr(opts), uintptr(unsafe.Pointer(&nsErr))))
		release(source)
		release(opts)
		if l == 0 {
			err = fmt.Errorf("metaldev: compiling %s.metal: %s", lib, errorText(nsErr))
		}
	})
	return l, err
}

// ---- dispatch ----

// Arg is one kernel argument, bound at its index in the argument list:
// a buffer (with a byte offset) or a small constant block (setBytes,
// at most 4 KiB). Keep holds whatever owns the buffer (the tensor), so it
// stays alive until the dispatch is encoded.
type Arg struct {
	Buf   *Buffer
	Off   uint64
	Bytes []byte
	Keep  any
}

// Run encodes one dispatch of function fn (library lib, MSL source src) over
// groups threadgroups of tg threads each.
func (d *Device) Run(lib, src, fn string, args []Arg, groups, tg [3]int) error {
	for i := range 3 {
		if groups[i] <= 0 || tg[i] <= 0 {
			return nil // empty grid
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.err != nil {
		return d.err
	}
	p, err := d.pipelineLocked(lib, src, fn)
	if err != nil {
		return err
	}
	if n := tg[0] * tg[1] * tg[2]; n > p.maxThread {
		return fmt.Errorf("metaldev: %s/%s wants %d threads per threadgroup, the pipeline allows %d", lib, fn, n, p.maxThread)
	}
	for i, a := range args { // validate before encoding anything
		switch {
		case a.Buf != nil:
			if a.Buf.buf == 0 {
				return fmt.Errorf("metaldev: %s/%s argument %d: released buffer", lib, fn, i)
			}
		case len(a.Bytes) > 4096:
			return fmt.Errorf("metaldev: %s/%s argument %d: %d constant bytes (setBytes takes 4 KiB at most)", lib, fn, i, len(a.Bytes))
		case len(a.Bytes) == 0:
			return fmt.Errorf("metaldev: %s/%s argument %d is empty", lib, fn, i)
		}
	}
	if err := d.encoderLocked(); err != nil {
		return err
	}
	// The encoder calls are wrapped in a pool too: Metal may autorelease
	// internally, and this goroutine's thread may have no pool of its own.
	withPool(func() {
		msg1(d.enc, selSetPipeline, uintptr(p.pso))
		for i, a := range args {
			if a.Buf != nil {
				msg3(d.enc, selSetBuffer, uintptr(a.Buf.buf), uintptr(a.Off), uintptr(i))
				a.Buf.lastUse = d.serial
			} else {
				msg3(d.enc, selSetBytes, uintptr(unsafe.Pointer(&a.Bytes[0])), uintptr(len(a.Bytes)), uintptr(i))
			}
		}
		d.grid = mtlSize{uint64(groups[0]), uint64(groups[1]), uint64(groups[2])}
		d.tg = mtlSize{uint64(tg[0]), uint64(tg[1]), uint64(tg[2])}
		msg2(d.enc, selDispatch, uintptr(unsafe.Pointer(&d.grid)), uintptr(unsafe.Pointer(&d.tg)))
	})
	runtime.KeepAlive(args)
	d.dispatches++
	d.dispatched++
	if d.dispatches >= maxBatch {
		d.commitLocked()
	}
	return nil
}

// encoderLocked opens a command buffer and compute encoder if none is open.
func (d *Device) encoderLocked() error {
	if d.enc != 0 {
		return nil
	}
	var err error
	withPool(func() {
		cb := id(msg0(d.queue, selCommandBuffer)) // autoreleased
		if cb == 0 {
			err = errors.New("metaldev: commandBuffer returned nil")
			return
		}
		enc := id(msg0(cb, selComputeEncoder)) // autoreleased
		if enc == 0 {
			err = errors.New("metaldev: computeCommandEncoder returned nil")
			return
		}
		retain(cb)
		retain(enc)
		d.cb, d.enc = cb, enc
	})
	return err
}

// commitLocked ends and commits the open batch without waiting.
func (d *Device) commitLocked() {
	if d.cb == 0 {
		return
	}
	withPool(func() {
		msg0(d.enc, selEndEncoding)
		release(d.enc)
		msg0(d.cb, selCommit)
	})
	d.inflight = append(d.inflight, flight{cb: d.cb, serial: d.serial})
	d.cb, d.enc, d.dispatches = 0, 0, 0
	d.serial++
	d.submits++
	for len(d.inflight) > maxInflight {
		d.waitOneLocked()
	}
}

// MTLCommandBufferStatus values.
const (
	statusCompleted = 4
	statusError     = 5
)

// waitOneLocked waits for the oldest committed command buffer and checks
// how it ended.
func (d *Device) waitOneLocked() {
	f := d.inflight[0]
	d.inflight = d.inflight[1:]
	withPool(func() {
		msg0(f.cb, selWait)
		st := msg0(f.cb, selStatus)
		if st != statusCompleted && d.err == nil {
			msgText := "status " + fmt.Sprint(st)
			if st == statusError {
				msgText = errorText(id(msg0(f.cb, selError)))
			}
			d.err = fmt.Errorf("metaldev: command buffer %d failed: %s", f.serial, msgText)
		}
	})
	release(f.cb)
	d.completed = f.serial
	d.reclaimLocked()
}

// syncLocked commits the open batch and waits for all of them.
func (d *Device) syncLocked() error {
	d.commitLocked()
	for len(d.inflight) > 0 {
		d.waitOneLocked()
	}
	return d.err
}

// Flush commits everything queued and waits for the GPU, then reports any
// command-buffer failure.
func (d *Device) Flush() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.syncLocked()
}

// Submit commits the open batch without waiting.
func (d *Device) Submit() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.commitLocked()
}

// ---- buffers ----

// Buffer is a pooled MTLStorageModeShared buffer. Size is the caller's
// byte length; the allocation may be larger (size class).
type Buffer struct {
	buf     id
	ptr     unsafe.Pointer // contents (shared memory)
	Size    uint64
	cap     uint64
	lastUse uint64 // serial of the last batch that bound it
}

const (
	maxPooledPerBucket = 16
	maxPooledBytes     = 1 << 30
	smallClassCap      = 1 << 20
	largeClassStep     = 1 << 20
	minBuffer          = 256
)

func sizeClass(n uint64) uint64 {
	if n <= minBuffer {
		return minBuffer
	}
	if n <= smallClassCap {
		v := n - 1
		v |= v >> 1
		v |= v >> 2
		v |= v >> 4
		v |= v >> 8
		v |= v >> 16
		v |= v >> 32
		return v + 1
	}
	return (n + largeClassStep - 1) / largeClassStep * largeClassStep
}

// resourceStorageModeShared is MTLResourceStorageModeShared (0 << 4) with
// the default CPU cache mode and hazard tracking.
const resourceStorageModeShared = 0

// Alloc returns a buffer of at least n bytes, zero-filled when zero is set.
func (d *Device) Alloc(n uint64, zero bool) (*Buffer, error) {
	cls := sizeClass(n)
	if d.MaxBufferLength > 0 && cls > d.MaxBufferLength {
		if n > d.MaxBufferLength {
			return nil, fmt.Errorf("metaldev: buffer of %d bytes above the device's maxBufferLength %d", n, d.MaxBufferLength)
		}
		cls = n
	}
	d.mu.Lock()
	b := d.takeLocked(cls)
	d.mu.Unlock()
	if b == nil {
		var buf id
		withPool(func() { buf = id(msg2(d.dev, selNewBuffer, uintptr(cls), resourceStorageModeShared)) })
		if buf == 0 {
			return nil, fmt.Errorf("metaldev: newBufferWithLength(%d) failed (out of memory?)", cls)
		}
		p := msg0(buf, selContents)
		b = &Buffer{buf: buf, ptr: *(*unsafe.Pointer)(unsafe.Pointer(&p)), cap: cls}
		d.mu.Lock()
		d.liveBytes += cls
		d.mu.Unlock()
	}
	if zero {
		clear(unsafe.Slice((*byte)(b.ptr), n))
	}
	b.Size = n
	return b, nil
}

func (d *Device) takeLocked(cls uint64) *Buffer {
	list := d.pool[cls]
	if len(list) == 0 {
		return nil
	}
	b := list[len(list)-1]
	d.pool[cls] = list[:len(list)-1]
	d.poolBytes -= cls
	return b
}

// Free returns b to the pool once no queued GPU work can use it.
func (d *Device) Free(b *Buffer) {
	if b == nil || b.buf == 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if b.lastUse > d.completed {
		d.retired = append(d.retired, b)
		return
	}
	d.putLocked(b)
}

func (d *Device) putLocked(b *Buffer) {
	if len(d.pool[b.cap]) >= maxPooledPerBucket || d.poolBytes+b.cap > maxPooledBytes {
		release(b.buf)
		d.liveBytes -= b.cap
		b.buf, b.ptr = 0, nil
		return
	}
	d.pool[b.cap] = append(d.pool[b.cap], b)
	d.poolBytes += b.cap
}

// reclaimLocked moves retired buffers the GPU is done with into the pool.
func (d *Device) reclaimLocked() {
	keep := d.retired[:0]
	for _, b := range d.retired {
		if b.lastUse > d.completed {
			keep = append(keep, b)
		} else {
			d.putLocked(b)
		}
	}
	clear(d.retired[len(keep):])
	d.retired = keep
}

// PoolClear waits for the GPU and releases every idle pooled buffer.
func (d *Device) PoolClear() {
	d.mu.Lock()
	defer d.mu.Unlock()
	_ = d.syncLocked()
	for cls, list := range d.pool {
		for _, b := range list {
			release(b.buf)
			d.liveBytes -= b.cap
			b.buf, b.ptr = 0, nil
		}
		delete(d.pool, cls)
	}
	d.poolBytes = 0
}

// AllocatedBytes reports the bytes held by live Metal buffers (in use or
// pooled).
func (d *Device) AllocatedBytes() uint64 {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.liveBytes
}

// idleLocked waits until the GPU no longer uses b.
func (d *Device) idleLocked(b *Buffer) error {
	if b.lastUse <= d.completed {
		return d.err
	}
	return d.syncLocked()
}

// Write copies data into b at byte offset off, after any queued GPU work
// that uses b.
func (d *Device) Write(b *Buffer, off uint64, data []byte) error {
	if off+uint64(len(data)) > b.Size {
		return fmt.Errorf("metaldev: write of %d bytes at %d overruns a %d-byte buffer", len(data), off, b.Size)
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if err := d.idleLocked(b); err != nil {
		return err
	}
	copy(unsafe.Slice((*byte)(unsafe.Add(b.ptr, off)), len(data)), data)
	return nil
}

// Read copies n bytes at off out of b, after the queued work that uses b.
func (d *Device) Read(b *Buffer, off uint64, n int) ([]byte, error) {
	out := make([]byte, n)
	return out, d.ReadInto(b, off, out)
}

// ReadInto fills dst from b at byte offset off, after the queued work that
// uses b.
func (d *Device) ReadInto(b *Buffer, off uint64, dst []byte) error {
	n := len(dst)
	if off+uint64(n) > b.Size {
		return fmt.Errorf("metaldev: read of %d bytes at %d overruns a %d-byte buffer", n, off, b.Size)
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if err := d.idleLocked(b); err != nil {
		return err
	}
	copy(dst, unsafe.Slice((*byte)(unsafe.Add(b.ptr, off)), n))
	return nil
}

// HostBytes is the buffer's shared memory as a Go slice of Size bytes,
// for running a CPU kernel in place. The caller must Flush first and not
// queue GPU work on b while it uses the slice.
func (b *Buffer) HostBytes() []byte {
	if b.Size == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(b.ptr), b.Size)
}

// ---- helpers for kernels ----

// Words packs uint32 values as a little-endian constant block.
func Words(w ...uint32) []byte {
	out := make([]byte, 4*len(w))
	for i, v := range w {
		binary.LittleEndian.PutUint32(out[4*i:], v)
	}
	return out
}

// F32 is a float32 as a constant-block word.
func F32(f float32) uint32 { return math.Float32bits(f) }
