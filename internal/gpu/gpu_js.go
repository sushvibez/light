//go:build js

package gpu

import (
	"errors"
	"fmt"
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
var errorCount atomic.Uint64

func DeviceLost() bool          { return lost.Load() }
func ErrorCount() uint64        { return errorCount.Load() }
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
	lim Limits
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
	d, err := await(a.v.Call("requestDevice", map[string]any{"requiredLimits": want}))
	if err != nil {
		return nil, err
	}
	d.Call("addEventListener", "uncapturederror", js.FuncOf(func(_ js.Value, e []js.Value) any {
		errorCount.Add(1)
		fmt.Println("gpu: uncaptured:", e[0].Get("error").Get("message").String())
		return nil
	}))
	d.Get("lost").Call("then", js.FuncOf(func(js.Value, []js.Value) any { lost.Store(true); return nil }))
	return &Device{obj{d}, Limits{int64(l.Get("maxBufferSize").Float()), int64(l.Get("maxStorageBufferBindingSize").Float())}}, nil
}
func (d *Device) Limits() Limits { return d.lim }
func (d *Device) Queue() *Queue  { return &Queue{obj{d.v.Get("queue")}} }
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
	}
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
func WrapInstance(uintptr) *Instance         { return &Instance{} }
func WrapAdapter(_, _ uintptr) *Adapter      { return &Adapter{} }
func WrapDevice(uintptr) *Device             { return &Device{} }
func WrapBuffer(_ uintptr, n int) *Buffer    { return &Buffer{size: n} }
func WrapTexture(_ uintptr, _ int) *Texture  { return &Texture{} }
func (t *Texture) CreateView() *TextureView  { return &TextureView{} }
