//go:build !darwin || !arm64 || nometal

package tensor

import "github.com/sushvibez/light/device"

func (t *Tensor) toMetal(_ device.Device) (*Tensor, error)    { return nil, errNoMetal }
func (t *Tensor) metalToCPU(_ device.Device) (*Tensor, error) { return nil, errNoMetal }
