//go:build js

package gpu

import (
	"errors"
	"fmt"
	"os"
	"sync/atomic"
	"syscall/js"
)

type BufferUsage uint64
type TextureUsage uint64
type TextureFormat uint32

const (
	BufferMapRead         BufferUsage   = 0x01
	BufferCopySrc         BufferUsage   = 0x04
	BufferCopyDst         BufferUsage   = 0x08
	BufferUniform         BufferUsage   = 0x40
	BufferStorage         BufferUsage   = 0x80
	TextureCopySrc        TextureUsage  = 1
	TextureCopyDst        TextureUsage  = 2
	TextureBinding        TextureUsage  = 4
	TextureStorageBinding TextureUsage  = 8
	FormatRGBA8Unorm      TextureFormat = 0x16
)

var ErrDeviceLost = errors.New("gpu: device lost")
var lost atomic.Bool

// watched is the event state of the device Light uses (RequestDevice).
var watched *devWatch

// devWatch collects a device's uncaptured errors and its loss in plain JS
// arrays. The listener and the lost callback are Array.prototype.push bound
// to those arrays, not Go functions: an event that arrives after the Go
// program has exited (a validation error of the last submission, the loss
// when the page tears the device down) then lands in an array instead of
// calling into the exited program, which threw "Go program has already
// exited". Go reads the arrays when it asks (DeviceLost, ErrorCount, a
// wait), and prints each uncaptured error then.
type devWatch struct {
	errs, lost js.Value
	seen       int // errors already counted and printed
}

func watch(dev js.Value) *devWatch {
	w := &devWatch{errs: js.Global().Get("Array").New(), lost: js.Global().Get("Array").New()}
	dev.Call("addEventListener", "uncapturederror", w.errs.Get("push").Call("bind", w.errs))
	dev.Get("lost").Call("then", w.lost.Get("push").Call("bind", w.lost))
	return w
}

// errors counts the uncaptured errors so far, printing the new ones.
func (w *devWatch) errors() int {
	for n := w.errs.Length(); w.seen < n; w.seen++ {
		fmt.Println("gpu: uncaptured:", w.errs.Index(w.seen).Get("error").Get("message").String())
	}
	return w.seen
}

// isLost reports whether the device's lost promise has settled (as of the
// last turn of the event loop Go yielded to).
func (w *devWatch) isLost() bool { return w.lost.Length() > 0 }

func DeviceLost() bool {
	if !lost.Load() && watched != nil && watched.isLost() {
		lost.Store(true)
	}
	return lost.Load()
}
func ErrorCount() uint64 {
	if watched == nil {
		return 0
	}
	return uint64(watched.errors())
}
func DefaultLibNames() []string { return []string{"navigator.gpu"} }
func Load(string) error         { return nil }

// await blocks this goroutine (not the page) until a promise settles.
func await(p js.Value) (js.Value, error) {
	type res struct {
		v   js.Value
		err error
	}
	ch := make(chan res, 1)
	ok := js.FuncOf(func(_ js.Value, a []js.Value) any {
		if len(a) > 0 {
			ch <- res{v: a[0]}
		} else {
			ch <- res{}
		}
		return nil
	})
	bad := js.FuncOf(func(_ js.Value, a []js.Value) any {
		ch <- res{err: errors.New(js.Global().Get("String").Invoke(a[0]).String())}
		return nil
	})
	defer ok.Release()
	defer bad.Release()
	p.Call("then", ok, bad)
	r := <-ch
	return r.v, r.err
}

type obj struct{ v js.Value }

func (o obj) Handle() uintptr { return 1 }
func (o obj) Release()        {}

type Instance struct{ obj }
type Adapter struct{ obj }
type Device struct {
	obj
	lim            Limits
	f16, subgroups bool
}
type Queue struct{ obj }
type ShaderModule struct{ obj }
type ComputePipeline struct{ obj }
type BindGroupLayout struct{ obj }
type BindGroup struct{ obj }
type CommandEncoder struct{ obj }
type CommandBuffer struct{ obj }
type ComputePass struct{ obj }
type Texture struct{ obj }
type TextureView struct{ obj }
type Buffer struct {
	obj
	size int
}

func (b *Buffer) Valid() bool { return b != nil && b.v.Truthy() }
func (b *Buffer) Size() int   { return b.size }
func (b *Buffer) Release()    { b.v.Call("destroy") }

func NewInstance(...string) (*Instance, error) {
	g := js.Global().Get("navigator").Get("gpu")
	if !g.Truthy() {
		return nil, errors.New("gpu: this browser has no WebGPU")
	}
	return &Instance{obj{g}}, nil
}
func (i *Instance) RequestAdapter(any) (*Adapter, error) {
	a, err := await(i.v.Call("requestAdapter", map[string]any{"powerPreference": "high-performance"}))
	if err != nil || !a.Truthy() {
		return nil, fmt.Errorf("gpu: no adapter: %v", err)
	}
	return &Adapter{obj{a}}, nil
}
func (a *Adapter) Info() (string, string) {
	i := a.v.Get("info")
	return i.Get("vendor").String() + " " + i.Get("architecture").String() + " " + i.Get("description").String(), "browser"
}
func (a *Adapter) RequestDevice() (*Device, error) {
	l := a.v.Get("limits")
	want := map[string]any{}
	for _, k := range []string{"maxBufferSize", "maxStorageBufferBindingSize", "maxStorageBuffersPerShaderStage", "maxComputeWorkgroupStorageSize", "maxComputeInvocationsPerWorkgroup", "maxComputeWorkgroupSizeX", "maxComputeWorkgroupSizeY"} {
		want[k] = l.Get(k)
	}
	// shader-f16 is requested whenever the adapter has it: it only allows
	// shaders with "enable f16;", which Light's F32 kernels never use.
	feats := a.v.Get("features")
	f16 := feats.Call("has", "shader-f16").Bool() && !noF16()
	desc := map[string]any{"requiredLimits": want}
	if f16 {
		desc["requiredFeatures"] = []any{"shader-f16"}
	}
	d, err := await(a.v.Call("requestDevice", desc))
	if err != nil {
		return nil, err
	}
	watched = watch(d)
	return &Device{obj{d}, Limits{int64(l.Get("maxBufferSize").Float()), int64(l.Get("maxStorageBufferBindingSize").Float())},
		d.Get("features").Call("has", "shader-f16").Bool(), feats.Call("has", "subgroups").Bool()}, nil
}

// noF16 reports LIGHT_WEBGPU_NO_F16 (to test the fallback on a device that
// has shader-f16).
func noF16() bool { return os.Getenv("LIGHT_WEBGPU_NO_F16") != "" }

// ShaderF16 reports whether the device was created with "shader-f16"
// (WGSL "enable f16;").
func (d *Device) ShaderF16() bool { return d.f16 }

// SubgroupsAvailable reports whether the adapter offers "subgroups" (not
// requested: no Light shader uses them).
func (d *Device) SubgroupsAvailable() bool { return d.subgroups }
func (d *Device) Limits() Limits           { return d.lim }
func (d *Device) Queue() *Queue            { return &Queue{obj{d.v.Get("queue")}} }
func (d *Device) CreateBuffer(u BufferUsage, size int) *Buffer {
	return &Buffer{obj{d.v.Call("createBuffer", map[string]any{"size": (size + 3) &^ 3, "usage": int(u)})}, size}
}
func (d *Device) CreateShaderModuleWGSL(label, src string) (*ShaderModule, error) {
	return &ShaderModule{obj{d.v.Call("createShaderModule", map[string]any{"label": label, "code": src})}}, nil
}
func (d *Device) CreateComputePipeline(m *ShaderModule, entry string) (*ComputePipeline, error) {
	return &ComputePipeline{obj{d.v.Call("createComputePipeline", map[string]any{"layout": "auto", "compute": map[string]any{"module": m.v, "entryPoint": entry}})}}, nil
}
func (p *ComputePipeline) BindGroupLayout(i int) *BindGroupLayout {
	return &BindGroupLayout{obj{p.v.Call("getBindGroupLayout", i)}}
}

type BufferBinding struct {
	Binding      int
	Buffer       *Buffer
	Offset, Size uint64
	View         *TextureView
}

func (d *Device) CreateBufferBindGroup(l *BindGroupLayout, es []BufferBinding) *BindGroup {
	raw := make([]any, len(es))
	for i, e := range es {
		if e.View != nil {
			raw[i] = map[string]any{"binding": e.Binding, "resource": e.View.v}
			continue
		}
		r := map[string]any{"buffer": e.Buffer.v, "offset": e.Offset}
		if e.Size != 0 {
			r["size"] = e.Size
		}
		raw[i] = map[string]any{"binding": e.Binding, "resource": r}
	}
	return &BindGroup{obj{d.v.Call("createBindGroup", map[string]any{"layout": l.v, "entries": raw})}}
}
func (d *Device) CreateCommandEncoder() *CommandEncoder {
	return &CommandEncoder{obj{d.v.Call("createCommandEncoder")}}
}
func (e *CommandEncoder) BeginComputePass() *ComputePass {
	return &ComputePass{obj{e.v.Call("beginComputePass")}}
}
func (e *CommandEncoder) CopyBufferToBuffer(s *Buffer, so uint64, d *Buffer, do, n uint64) {
	e.v.Call("copyBufferToBuffer", s.v, so, d.v, do, n)
}
func (e *CommandEncoder) ClearBuffer(b *Buffer, off, n uint64) { e.v.Call("clearBuffer", b.v, off, n) }
func (e *CommandEncoder) Finish() *CommandBuffer               { return &CommandBuffer{obj{e.v.Call("finish")}} }
func (c *ComputePass) SetPipeline(p *ComputePipeline)          { c.v.Call("setPipeline", p.v) }
func (c *ComputePass) SetBindGroup(i int, g *BindGroup)        { c.v.Call("setBindGroup", i, g.v) }
func (c *ComputePass) Dispatch(x, y, z int)                    { c.v.Call("dispatchWorkgroups", x, y, z) }
func (c *ComputePass) End()                                    { c.v.Call("end") }
func (q *Queue) Submit(bs ...*CommandBuffer) {
	a := make([]any, len(bs))
	for i, b := range bs {
		a[i] = b.v
	}
	q.v.Call("submit", a)
}
func (q *Queue) Flush() {}
func (q *Queue) WriteBuffer(b *Buffer, off int, data []byte) {
	u := js.Global().Get("Uint8Array").New((len(data) + 3) &^ 3)
	js.CopyBytesToJS(u, data)
	q.v.Call("writeBuffer", b.v, off, u)
}
func (d *Device) Poll(wait bool) {
	if wait {
		await(d.v.Get("queue").Call("onSubmittedWorkDone"))
		if lostNow(d.v) {
			lost.Store(true)
		}
		ErrorCount() // print errors the work raised
	}
}

// lostNow reports whether dev.lost has already resolved. The lost promise
// settles on its own turn of the event loop, possibly after
// onSubmittedWorkDone, so after a wait the flag set by its callback may
// still be false: Promise.race over [lost, an already resolved promise]
// takes lost's value when lost has settled (the first settled entry wins)
// and undefined otherwise. A wait (Synchronize) is thus followed by an
// up-to-date DeviceLost.
func lostNow(dev js.Value) bool {
	p := js.Global().Get("Promise")
	v, err := await(p.Call("race", []any{dev.Get("lost"), p.Call("resolve", js.Undefined())}))
	return err == nil && v.Truthy()
}
func (d *Device) ReadBufferAt(q *Queue, b *Buffer, off uint64, n int) ([]byte, error) {
	sz := (n + 3) &^ 3
	st := d.CreateBuffer(BufferMapRead|BufferCopyDst, sz)
	defer st.Release()
	e := d.CreateCommandEncoder()
	e.CopyBufferToBuffer(b, off, st, 0, uint64(sz))
	q.Submit(e.Finish())
	if _, err := await(st.v.Call("mapAsync", 1)); err != nil {
		return nil, err
	}
	out := make([]byte, sz)
	js.CopyBytesToGo(out, js.Global().Get("Uint8Array").New(st.v.Call("getMappedRange")))
	return out[:n], nil
}

type ComputeOp struct {
	Pipeline       *ComputePipeline
	Group          *BindGroup
	X, Y, Z        uint32
	Src, Dst       *Buffer
	SrcOff, DstOff uint64
	Size           uint64
}

func (d *Device) Replay(q *Queue, ops []ComputeOp, _ *[1]uintptr) {
	e := d.CreateCommandEncoder()
	var p *ComputePass
	for i := range ops {
		o := &ops[i]
		if o.Pipeline != nil {
			if p == nil {
				p = e.BeginComputePass()
			}
			p.SetPipeline(o.Pipeline)
			p.SetBindGroup(0, o.Group)
			p.Dispatch(int(o.X), int(o.Y), int(o.Z))
			continue
		}
		if p != nil {
			p.End()
			p = nil
		}
		if o.Src != nil {
			e.CopyBufferToBuffer(o.Src, o.SrcOff, o.Dst, o.DstOff, o.Size)
		} else {
			e.ClearBuffer(o.Dst, o.DstOff, o.Size)
		}
	}
	if p != nil {
		p.End()
	}
	q.Submit(e.Finish())
}
func WrapInstance(uintptr) *Instance        { return &Instance{} }
func WrapAdapter(_, _ uintptr) *Adapter     { return &Adapter{} }
func WrapDevice(uintptr) *Device            { return &Device{} }
func WrapBuffer(_ uintptr, n int) *Buffer   { return &Buffer{size: n} }
func WrapTexture(_ uintptr, _ int) *Texture { return &Texture{} }
func (t *Texture) CreateView() *TextureView { return &TextureView{} }
