//go:build nowebgpu

package realtime

import (
	"errors"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

var errNoWebGPU = errors.New("realtime: built with -tags nowebgpu")

// Stats describes a recorded plan (see the WebGPU build).
type Stats struct {
	Dispatches, Copies, Clears, ClearsDropped, Buffers int
	BufferBytes                                        uint64
	ParamBytes                                         int
}

// Plan is a recorded forward; without WebGPU none can be made.
type Plan struct{}

func Record(fn func() error) (*Plan, error)               { return nil, errNoWebGPU }
func (p *Plan) Run() error                                { return errNoWebGPU }
func (p *Plan) Write(t *tensor.Tensor, data []byte) error { return errNoWebGPU }
func (p *Plan) Stats() Stats                              { return Stats{} }
func (p *Plan) Release()                                  {}
func Counters() (submits, dispatches uint64)              { return 0, 0 }
func Sync() error                                         { return errNoWebGPU }

// Handles are the raw handles of a WebGPU device.
type Handles struct {
	Library                          string
	Instance, Adapter, Device, Queue uintptr
}

func DeviceHandles() (Handles, error) { return Handles{}, errNoWebGPU }
func UseDevice(h Handles) error       { return errNoWebGPU }

func WrapBuffer(handle uintptr, size int, dt dtype.DType, dims []int) (*tensor.Tensor, error) {
	return nil, errNoWebGPU
}

func BufferHandle(t *tensor.Tensor) (uintptr, uint64, error) { return 0, 0, errNoWebGPU }

// Texture is an engine texture.
type Texture struct{ Width, Height int }

func WrapTexture(handle uintptr, width, height int) (*Texture, error) { return nil, errNoWebGPU }
func (t *Texture) Release()                                           {}

func UnpackRGBA8(src *tensor.Tensor, w, h, pitch, channels int) (*tensor.Tensor, error) {
	return nil, errNoWebGPU
}
func PackRGBA8(src, dst *tensor.Tensor, pitch int) error               { return errNoWebGPU }
func UnpackTexture(tex *Texture, channels int) (*tensor.Tensor, error) { return nil, errNoWebGPU }
func PackTexture(src *tensor.Tensor, tex *Texture) error               { return errNoWebGPU }
