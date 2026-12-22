//go:build !nowebgpu

package realtime

import (
	"errors"
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/gpu"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// Engine interop. WebGPU resources belong to one device, so Light and the
// engine must share it: either the engine builds on Light's device
// (DeviceHandles) or Light adopts the engine's (UseDevice, before any other
// WebGPU use). Both must use the same wgpu-native library file, which the
// process then maps once. Calls go through the one queue in submission
// order, so a plan's Run, made on the engine's render thread between its
// own submits, is ordered with them without fences.
//
// Formats:
//   - F32 tensors are row-major contiguous; an image is NCHW (1, C, H, W),
//     planes one after another, values in [0, 1] for colour.
//   - Packed RGBA8 is one u32 per pixel, R in the low byte (the memory of an
//     rgba8unorm texel), rows pitch words apart (pitch >= width; a texture
//     copied to a buffer has rows 256 bytes aligned: pitch a multiple of 64).
//     UnpackRGBA8 / PackRGBA8 convert between it and (1, C, H, W) F32.
//   - Textures: UnpackTexture reads any filterable float format (rgba8unorm,
//     bgra8unorm, rgba16float; the texture needs TEXTURE_BINDING usage)
//     with textureLoad, no copy. PackTexture writes an rgba8unorm texture
//     with STORAGE_BINDING usage via textureStore, no copy.
//
// A buffer used as a tensor's storage needs STORAGE usage, plus COPY_SRC to
// read it back or copy from it and COPY_DST to write or clear it.

// Handles are the raw wgpu-native handles of a WebGPU device, and the
// library that made them.
type Handles struct {
	Library                          string
	Instance, Adapter, Device, Queue uintptr
}

// DeviceHandles returns Light's WebGPU device (opening it if needed), for
// an engine that builds its renderer on it.
func DeviceHandles() (Handles, error) {
	d, err := wgpudev.Get()
	if err != nil {
		return Handles{}, err
	}
	return Handles{
		Library:  d.Library,
		Instance: d.Instance.Handle(),
		Adapter:  d.Adapter.Handle(),
		Device:   d.Device.Handle(),
		Queue:    d.Queue.Handle(),
	}, nil
}

// UseDevice makes Light run on the engine's WebGPU device. Call it before
// any other WebGPU use in Light. h.Queue is ignored (the device's queue is
// used). Light never releases the handles.
func UseDevice(h Handles) error {
	return wgpudev.Adopt(h.Library, h.Instance, h.Adapter, h.Device)
}

func webgpu() (device.Device, *wgpudev.Device, error) {
	dev, err := device.WebGPU(0)
	if err != nil {
		return nil, nil, err
	}
	d, err := wgpudev.Get()
	return dev, d, err
}

// WrapBuffer returns a tensor of dtype dt and shape dims whose storage is
// the engine's buffer (a raw WGPUBuffer of size bytes, on the shared
// device). Nothing is copied: a net reading the tensor reads the engine's
// memory, and the engine sees every write. Light never releases the
// buffer; the engine keeps it alive while the tensor (and any plan using
// it) is in use.
func WrapBuffer(handle uintptr, size int, dt dtype.DType, dims []int) (*tensor.Tensor, error) {
	if handle == 0 {
		return nil, errors.New("realtime: WrapBuffer: nil buffer")
	}
	dev, d, err := webgpu()
	if err != nil {
		return nil, err
	}
	n := 1
	for _, x := range dims {
		n *= x
	}
	buf := d.WrapBuffer(gpu.WrapBuffer(handle, size), uint64(size))
	st, err := storage.NewWebGPUExternal(dev, dt, n, buf)
	if err != nil {
		return nil, err
	}
	return tensor.FromStorage(st, dims)
}

// BufferHandle returns the raw WGPUBuffer behind a contiguous WebGPU tensor
// and the byte offset of its first element, for the engine to bind (a net's
// output, sampled in place). The buffer may be larger than the tensor. For
// a plan's output it stays valid while the tensor is referenced, and its
// contents change at every Run.
func BufferHandle(t *tensor.Tensor) (handle uintptr, offset uint64, err error) {
	if t.Device().Kind() != device.KindWebGPU || !t.IsContiguous() {
		return 0, 0, errors.New("realtime: BufferHandle needs a contiguous WebGPU tensor")
	}
	return t.Storage().WebGPUBuffer().Buf.Handle(), uint64(t.Offset() * t.DType().Size()), nil
}

// Texture is an engine texture Light reads or writes in place.
type Texture struct {
	view          *gpu.TextureView
	Width, Height int
}

// WrapTexture wraps the engine's 2-D texture (a raw WGPUTexture of the
// shared device) of width x height texels. Light never releases the
// texture; Release frees only the view Light made of it.
func WrapTexture(handle uintptr, width, height int) (*Texture, error) {
	if handle == 0 || width <= 0 || height <= 0 {
		return nil, fmt.Errorf("realtime: WrapTexture: bad texture (handle %x, %dx%d)", handle, width, height)
	}
	if _, _, err := webgpu(); err != nil {
		return nil, err
	}
	return &Texture{view: gpu.WrapTexture(handle, 4).CreateView(), Width: width, Height: height}, nil
}

// Release frees Light's view of the texture (a plan recorded with it keeps
// its own reference).
func (t *Texture) Release() {
	if t.view != nil {
		t.view.Release()
		t.view = nil
	}
}

const (
	unpackRGBA8WGSL = `
@group(0) @binding(0) var<storage, read>       src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform>             p: vec4<u32>; // W, H, C, pitch (words)

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * (65535u * 256u);
    let hw = p.x * p.y;
    if (idx >= hw * p.z) { return; }
    let c = idx / hw;
    let i = idx - c * hw;
    let y = i / p.x;
    let x = i - y * p.x;
    var v = unpack4x8unorm(src[y * p.w + x]);
    dst[idx] = v[c];
}
`
	unpackTextureWGSL = `
@group(0) @binding(0) var                      src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform>             p: vec4<u32>; // W, H, C, 0

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * (65535u * 256u);
    let hw = p.x * p.y;
    if (idx >= hw * p.z) { return; }
    let c = idx / hw;
    let i = idx - c * hw;
    let y = i / p.x;
    let x = i - y * p.x;
    var v = textureLoad(src, vec2<i32>(i32(x), i32(y)), 0);
    dst[idx] = v[c];
}
`
	packRGBA8WGSL = `
@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform>             p: vec4<u32>; // W, H, C, pitch (words)

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * (65535u * 256u);
    let hw = p.x * p.y;
    if (idx >= hw) { return; }
    let y = idx / p.x;
    let x = idx - y * p.x;
    var px = vec4<f32>(src[idx], src[idx], src[idx], 1.0);
    if (p.z >= 3u) {
        px.y = src[hw + idx];
        px.z = src[2u * hw + idx];
    }
    if (p.z >= 4u) {
        px.w = src[3u * hw + idx];
    }
    dst[y * p.w + x] = pack4x8unorm(px);
}
`
	packTextureWGSL = `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var               dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform>       p: vec4<u32>; // W, H, C, 0

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * (65535u * 256u);
    let hw = p.x * p.y;
    if (idx >= hw) { return; }
    let y = idx / p.x;
    let x = idx - y * p.x;
    var px = vec4<f32>(src[idx], src[idx], src[idx], 1.0);
    if (p.z >= 3u) {
        px.y = src[hw + idx];
        px.z = src[2u * hw + idx];
    }
    if (p.z >= 4u) {
        px.w = src[3u * hw + idx];
    }
    textureStore(dst, vec2<i32>(i32(x), i32(y)), clamp(px, vec4<f32>(0.0), vec4<f32>(1.0)));
}
`
)

func init() {
	// One invocation per output element, no read of the output.
	wgpudev.MarkFullWrite(256, "rt_unpack_rgba8", "rt_unpack_texture")
}

func run(d *wgpudev.Device, name, code string, binds []wgpudev.Binding, n int, words ...uint32) error {
	p, err := d.Uniform(words...)
	if err != nil {
		return err
	}
	defer p.Release()
	binds = append(binds, wgpudev.Binding{Kind: wgpudev.Uniform, Param: p})
	x, y := d.Grid1D(uint64(n), 256)
	return d.Run(name, code, binds, x, y, 1)
}

// image checks a (1, C, H, W) contiguous F32 WebGPU tensor.
func image(t *tensor.Tensor) (c, h, w int, err error) {
	if t.Device().Kind() != device.KindWebGPU || t.DType() != dtype.F32 || t.Rank() != 4 || t.Dim(0) != 1 || !t.IsContiguous() || t.Offset() != 0 {
		return 0, 0, 0, fmt.Errorf("realtime: want a contiguous (1, C, H, W) F32 WebGPU tensor, got %v %v on %v", t.DType(), t.Shape(), t.Device())
	}
	c, h, w = t.Dim(1), t.Dim(2), t.Dim(3)
	if c != 1 && c != 3 && c != 4 {
		return 0, 0, 0, fmt.Errorf("realtime: %d channels; want 1, 3 or 4", c)
	}
	return c, h, w, nil
}

func packed(t *tensor.Tensor, w, h, pitch int) error {
	if t.Device().Kind() != device.KindWebGPU || t.DType().Size() != 4 || !t.IsContiguous() || t.Offset() != 0 {
		return errors.New("realtime: packed RGBA8 data must be a contiguous 4-byte (U32) WebGPU tensor")
	}
	if pitch < w || t.NumElements() < (h-1)*pitch+w {
		return fmt.Errorf("realtime: packed RGBA8 tensor of %d words is too small for %dx%d at pitch %d", t.NumElements(), w, h, pitch)
	}
	return nil
}

// UnpackRGBA8 converts packed RGBA8 pixels (src: a U32 tensor, for example
// WrapBuffer of the engine's buffer; rows pitch words apart) into a new
// (1, channels, h, w) F32 tensor with values byte / 255. channels 1, 3 or 4
// keeps R; R, G, B; or all four.
func UnpackRGBA8(src *tensor.Tensor, w, h, pitch, channels int) (*tensor.Tensor, error) {
	if channels != 1 && channels != 3 && channels != 4 {
		return nil, fmt.Errorf("realtime: %d channels; want 1, 3 or 4", channels)
	}
	if err := packed(src, w, h, pitch); err != nil {
		return nil, err
	}
	dev, d, err := webgpu()
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(dtype.F32, []int{1, channels, h, w}, dev)
	if err != nil {
		return nil, err
	}
	err = run(d, "rt_unpack_rgba8", unpackRGBA8WGSL, []wgpudev.Binding{
		{Kind: wgpudev.ReadStorage, Buf: src.Storage().WebGPUBuffer().Buf},
		{Kind: wgpudev.ReadWriteStorage, Buf: out.Storage().WebGPUBuffer().Buf},
	}, channels*h*w, uint32(w), uint32(h), uint32(channels), uint32(pitch))
	return out, err
}

// PackRGBA8 writes a (1, C, H, W) F32 image (C 1, 3 or 4; values clamped to
// [0, 1], rounded to bytes; grey for C = 1, alpha 1 unless C = 4) into dst
// as packed RGBA8 with rows pitch words apart. dst is a U32 tensor, for
// example WrapBuffer of the engine's buffer; words between rows are left
// alone.
func PackRGBA8(src, dst *tensor.Tensor, pitch int) error {
	c, h, w, err := image(src)
	if err != nil {
		return err
	}
	if err := packed(dst, w, h, pitch); err != nil {
		return err
	}
	_, d, err := webgpu()
	if err != nil {
		return err
	}
	return run(d, "rt_pack_rgba8", packRGBA8WGSL, []wgpudev.Binding{
		{Kind: wgpudev.ReadStorage, Buf: src.Storage().WebGPUBuffer().Buf},
		{Kind: wgpudev.ReadWriteStorage, Buf: dst.Storage().WebGPUBuffer().Buf},
	}, h*w, uint32(w), uint32(h), uint32(c), uint32(pitch))
}

// UnpackTexture reads the texture in place (textureLoad, no copy) into a
// new (1, channels, H, W) F32 tensor: R; R, G, B; or R, G, B, A.
func UnpackTexture(tex *Texture, channels int) (*tensor.Tensor, error) {
	if channels != 1 && channels != 3 && channels != 4 {
		return nil, fmt.Errorf("realtime: %d channels; want 1, 3 or 4", channels)
	}
	if tex.view == nil {
		return nil, errors.New("realtime: texture released")
	}
	dev, d, err := webgpu()
	if err != nil {
		return nil, err
	}
	w, h := tex.Width, tex.Height
	out, err := tensor.Empty(dtype.F32, []int{1, channels, h, w}, dev)
	if err != nil {
		return nil, err
	}
	err = run(d, "rt_unpack_texture", unpackTextureWGSL, []wgpudev.Binding{
		{Kind: wgpudev.ReadStorage, View: tex.view},
		{Kind: wgpudev.ReadWriteStorage, Buf: out.Storage().WebGPUBuffer().Buf},
	}, channels*h*w, uint32(w), uint32(h), uint32(channels), 0)
	return out, err
}

// PackTexture writes a (1, C, H, W) F32 image into an rgba8unorm texture
// of the same size with STORAGE_BINDING usage, in place (textureStore).
// Channels as in PackRGBA8.
func PackTexture(src *tensor.Tensor, tex *Texture) error {
	c, h, w, err := image(src)
	if err != nil {
		return err
	}
	if tex.view == nil {
		return errors.New("realtime: texture released")
	}
	if w != tex.Width || h != tex.Height {
		return fmt.Errorf("realtime: PackTexture: %dx%d image into a %dx%d texture", w, h, tex.Width, tex.Height)
	}
	_, d, err := webgpu()
	if err != nil {
		return err
	}
	return run(d, "rt_pack_texture", packTextureWGSL, []wgpudev.Binding{
		{Kind: wgpudev.ReadStorage, Buf: src.Storage().WebGPUBuffer().Buf},
		{Kind: wgpudev.ReadWriteStorage, View: tex.view},
	}, h*w, uint32(w), uint32(h), uint32(c), 0)
}
