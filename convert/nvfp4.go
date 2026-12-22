package convert

import (
	"math"
	"strings"
	"sync"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// The formats a component can be converted to (Options.Format, Manifest.Format).
const (
	FormatFP8   = "fp8_e4m3"
	FormatNVFP4 = "nvfp4"
)

// nvfp4Class reports a transformer whose loader takes NVFP4 weights.
func nvfp4Class(class string) bool {
	return strings.HasPrefix(class, "MiniMaxH3") || class == "WanTransformer3DModel" || class == "HeliosTransformer3DModel"
}

// e2m1 rounds a >= 0 to E2M1 (ties to the even code): its code and value.
func e2m1(a float32) (uint8, float32) {
	switch {
	case a <= 0.25:
		return 0, 0
	case a < 0.75:
		return 1, 0.5
	case a <= 1.25:
		return 2, 1
	case a < 1.75:
		return 3, 1.5
	case a <= 2.5:
		return 4, 2
	case a < 3.5:
		return 5, 3
	case a <= 5:
		return 6, 4
	}
	return 7, 6
}

// f8Values are the non-negative E4M3 codes' values.
var f8Values = func() (t [127]float32) {
	for i := range t {
		t[i] = dtype.Float8(i).ToF32()
	}
	return
}()

// nvfp4Search is how many scales under the one that maps a block's largest
// value to 6 are tried: an octave, eight E4M3 steps.
const nvfp4Search = 8

// nvfp4Block picks the scale code of 16 weights with the least squared error
// and writes their codes. The plain choice, max/6, wastes the codes between 4
// and 6 on one value; a smaller scale clips it and spends them on the rest.
func nvfp4Block(v []float32, global float32, codes []byte) (scale uint8, err float64) {
	var m float32
	for _, x := range v {
		m = max(m, float32(math.Abs(float64(x))))
	}
	clear(codes)
	top := int(dtype.F8FromF32(m / 6 / global))
	best, bestErr := 0, math.Inf(1)
	for c := min(top+1, 126); c >= max(1, top-nvfp4Search); c-- {
		s := f8Values[c] * global
		inv := 1 / s
		var e float64
		for _, x := range v {
			if x < 0 {
				x = -x
			}
			_, q := e2m1(x * inv)
			d := float64(x - q*s)
			e += d * d
		}
		if e < bestErr {
			best, bestErr = c, e
		}
	}
	if best == 0 { // a block of zeros next to far larger ones
		for _, x := range v {
			err += float64(x) * float64(x)
		}
		return 0, err
	}
	inv := 1 / (f8Values[best] * global)
	for i, x := range v {
		a, sign := x, uint8(0)
		if a < 0 {
			a, sign = -a, 8
		}
		q, _ := e2m1(a * inv)
		codes[i/2] |= (q | sign) << (4 * (i & 1))
	}
	return uint8(best), bestErr
}

// nvfp4Cast is a weight's NVFP4 codes (two a byte, the even column in the low
// nibble) and block scales.
func nvfp4Cast(w []float32, global float32) (codes, scales []byte, ee, ww float64) {
	codes, scales = make([]byte, len(w)/2), make([]byte, len(w)/16)
	var mu sync.Mutex
	parallel(len(scales), func(lo, hi int) {
		var e, s float64
		for b := lo; b < hi; b++ {
			v := w[16*b : 16*b+16]
			sc, be := nvfp4Block(v, global, codes[8*b:8*b+8])
			scales[b] = sc
			e += be
			for _, x := range v {
				s += float64(x) * float64(x)
			}
		}
		mu.Lock()
		ee, ww = ee+e, ww+s
		mu.Unlock()
	})
	return codes, scales, ee, ww
}

// fp4Codes is a weight's codes tensor; it leaves the block scales, which the
// writer asks for later, in c.blocks.
func (c *caster) fp4Codes(it item) (*tensor.Tensor, error) {
	s, err := c.scale(it) // max / 448
	if err != nil {
		return nil, err
	}
	w, err := loadF32(it)
	if err != nil {
		return nil, err
	}
	codes, scales, ee, ww := nvfp4Cast(w, s/6)
	c.mu.Lock()
	c.ee, c.ww = c.ee+ee, c.ww+ww
	if c.blocks == nil {
		c.blocks = map[string][]byte{}
	}
	c.blocks[it.name] = scales
	c.mu.Unlock()
	c.advance(it.bytes)
	return tensor.FromBytes(codes, dtype.U8, []int{it.shape[0], it.shape[1] / 2}, device.CPU())
}

// fp4Scales is the block scales fp4Codes left.
func (c *caster) fp4Scales(it item) (*tensor.Tensor, error) {
	c.mu.Lock()
	s := c.blocks[it.name]
	delete(c.blocks, it.name)
	c.mu.Unlock()
	if s == nil { // asked for first
		g, err := c.scale(it)
		if err != nil {
			return nil, err
		}
		w, err := loadF32(it)
		if err != nil {
			return nil, err
		}
		_, s, _, _ = nvfp4Cast(w, g/6)
	}
	return tensor.FromBytes(s, dtype.F8E4M3, []int{it.shape[0], it.shape[1] / 16}, device.CPU())
}
