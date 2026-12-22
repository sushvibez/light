package ops

import (
	"fmt"

	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// Im2Col1d gathers the columns of a 1-D convolution in one pass: for x
// (1, C, L) or (C, L) it returns (k·C, n) with
//
//	out[j·C + c, t] = x[c, start + t + j·dil − pad]   (0 outside [0, L))
//
// i.e. the k dilated taps of n output positions over x zero-padded by pad
// on both sides, so W (Cout, k·C) times it is the convolution (a matmul
// path for devices whose direct convolution is slow). CPU and WebGPU, F32.
func Im2Col1d(x *tensor.Tensor, k, dil, pad, start, n int) (*tensor.Tensor, error) {
	C, L := 0, 0
	switch {
	case x.Rank() == 3 && x.Dim(0) == 1:
		C, L = x.Dim(1), x.Dim(2)
	case x.Rank() == 2:
		C, L = x.Dim(0), x.Dim(1)
	default:
		return nil, fmt.Errorf("ops.Im2Col1d: x %v, want (1, C, L) or (C, L)", x.Shape())
	}
	if k < 1 || dil < 1 || pad < 0 || start < 0 || n < 0 {
		return nil, fmt.Errorf("ops.Im2Col1d: k %d, dil %d, pad %d, start %d, n %d", k, dil, pad, start, n)
	}
	src, err := ensureContig(x)
	if err != nil {
		return nil, err
	}
	out, err := tensor.Empty(x.DType(), []int{k * C, n}, x.Device())
	if err != nil {
		return nil, err
	}
	if n == 0 || C == 0 {
		return out, nil
	}
	kern, err := registry.Lookup(registry.Key{Op: "im2col1d", Dev: x.Device().Kind(), DType: x.DType()})
	if err != nil {
		return nil, err
	}
	if err := kern(&registry.Context{Inputs: []*tensor.Tensor{src}, Output: out,
		Attrs: map[string]any{"C": C, "L": L, "k": k, "dil": dil, "pad": pad, "start": start, "n": n}}); err != nil {
		return nil, err
	}
	return out, nil
}
