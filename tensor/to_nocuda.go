//go:build nocuda || !cgo

package tensor

import (
	"github.com/sushvibez/light/device"
)

func (t *Tensor) toCUDA(_ device.Device) (*Tensor, error) { return nil, errNoCUDA }
func (t *Tensor) toCPU(_ device.Device) (*Tensor, error)  { return nil, errNoCUDA }

// AllocPinnedHost needs CUDA (see the CUDA build's doc).
func AllocPinnedHost(int) ([]byte, func(), error) { return nil, nil, errNoCUDA }
