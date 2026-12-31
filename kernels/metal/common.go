//go:build darwin && arm64 && !nometal

package metal

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/tensor"
)

// wg is the threadgroup size of the 1-D and row kernels (WG in common.metal).
const wg = 256

func dev() (*metaldev.Device, error) { return metaldev.Get() }

// key is the registry key of op on Metal for dt.
func key(op string, dt dtype.DType) registry.Key {
	return registry.Key{Op: op, Dev: device.KindMetal, DType: dt}
}

// arg binds t's buffer at t's element offset, so a kernel's index 0 is the
// view's first element; it keeps t alive until the dispatch is encoded.
func arg(t *tensor.Tensor) metaldev.Arg {
	return metaldev.Arg{Buf: t.Storage().MetalBuffer(), Off: uint64(t.DType().ByteSize(t.Offset())), Keep: t}
}

// words is a constant block of uint32 values (a kernel's params struct).
func words(w ...uint32) metaldev.Arg { return metaldev.Arg{Bytes: metaldev.Words(w...)} }

func f32w(f float32) uint32 { return math.Float32bits(f) }

// ints packs ints as little-endian int32 words (shape / stride tables).
func ints(vals ...[]int) (metaldev.Arg, error) {
	n := 0
	for _, v := range vals {
		n += len(v)
	}
	out := make([]byte, 4*n)
	i := 0
	for _, v := range vals {
		for _, x := range v {
			if x > math.MaxInt32 || x < math.MinInt32 {
				return metaldev.Arg{}, fmt.Errorf("metal: meta value %d overflows int32", x)
			}
			binary.LittleEndian.PutUint32(out[4*i:], uint32(int32(x)))
			i++
		}
	}
	if len(out) == 0 {
		out = make([]byte, 4) // rank 0: setBytes needs a non-empty block
	}
	return metaldev.Arg{Bytes: out}, nil
}

// contig returns t when it is packed row-major (at any offset: it is bound
// at its offset), else a contiguous copy on the device.
func contig(t *tensor.Tensor) (*tensor.Tensor, error) {
	if t.IsContiguous() {
		return t, nil
	}
	return t.Contiguous()
}

// run1D dispatches lib/fn with one thread per element over n elements.
func run1D(d *metaldev.Device, lib, fn string, args []metaldev.Arg, n int) error {
	if n <= 0 {
		return nil
	}
	return d.Run(lib, source(lib), fn, args, [3]int{(n + wg - 1) / wg, 1, 1}, [3]int{wg, 1, 1})
}

// runRows dispatches lib/fn with one wg-thread threadgroup per row.
func runRows(d *metaldev.Device, lib, fn string, args []metaldev.Arg, rows int) error {
	if rows <= 0 {
		return nil
	}
	return d.Run(lib, source(lib), fn, args, [3]int{rows, 1, 1}, [3]int{wg, 1, 1})
}

// checkU32 rejects sizes the kernels' 32-bit indices cannot address.
func checkU32(op string, vals ...int) error {
	for _, v := range vals {
		if v < 0 || v > math.MaxUint32 {
			return fmt.Errorf("metal %s: size %d exceeds the kernels' 32-bit indexing", op, v)
		}
	}
	return nil
}
