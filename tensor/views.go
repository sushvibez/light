package tensor

import (
	"fmt"
	"runtime"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/shape"
)

// Reshape returns a new Tensor with the requested shape, sharing storage
// with the receiver. Supports a single -1 in dims (infer). Requires the
// tensor to be contiguous; non-contiguous tensors must call Contiguous() first.
func (t *Tensor) Reshape(dims ...int) (*Tensor, error) {
	if !t.IsContiguous() || t.offset != 0 {
		return nil, fmt.Errorf("Reshape: tensor is not contiguous; call Contiguous() first")
	}
	// Resolve -1.
	inferIdx := -1
	prod := 1
	for i, d := range dims {
		switch {
		case d == -1:
			if inferIdx != -1 {
				return nil, fmt.Errorf("Reshape: only one dim may be -1")
			}
			inferIdx = i
		case d < 0:
			return nil, fmt.Errorf("Reshape: negative dim %d at axis %d", d, i)
		default:
			prod *= d
		}
	}
	n := t.NumElements()
	if inferIdx != -1 {
		if prod == 0 || n%prod != 0 {
			return nil, fmt.Errorf("Reshape: cannot infer dim from %d elements and shape %v", n, dims)
		}
		dims[inferIdx] = n / prod
	} else if prod != n {
		return nil, fmt.Errorf("Reshape: new shape %v has %d elements, want %d", dims, prod, n)
	}
	newShape := shape.New(dims...)
	return newTensor(t.storage, newShape, shape.DefaultStrides(newShape), t.offset), nil
}

// Permute returns a new Tensor whose axes are reordered according to perm.
// perm must be a permutation of [0..Rank).
func (t *Tensor) Permute(perm ...int) (*Tensor, error) {
	r := t.Rank()
	if len(perm) != r {
		return nil, fmt.Errorf("Permute: perm length %d != rank %d", len(perm), r)
	}
	seen := make(map[int]bool, r)
	for _, p := range perm {
		if p < 0 || p >= r || seen[p] {
			return nil, fmt.Errorf("Permute: invalid perm %v", perm)
		}
		seen[p] = true
	}
	newDims := make([]int, r)
	for i, p := range perm {
		newDims[i] = t.shape.Dim(p)
	}
	newSh := shape.New(newDims...)
	newStrides := t.strides.Permute(perm)
	return newTensor(t.storage, newSh, newStrides, t.offset), nil
}

// Transpose is the 2-axis form of Permute; convenient for matrix transpose.
func (t *Tensor) Transpose(i, j int) (*Tensor, error) {
	r := t.Rank()
	pi, err := t.shape.NormalizeAxis(i)
	if err != nil {
		return nil, err
	}
	pj, err := t.shape.NormalizeAxis(j)
	if err != nil {
		return nil, err
	}
	perm := make([]int, r)
	for k := range perm {
		perm[k] = k
	}
	perm[pi], perm[pj] = pj, pi
	return t.Permute(perm...)
}

// Contiguous returns a new Tensor whose storage is freshly-allocated and
// packed in row-major order, copying elements from the receiver through its
// strides. If the receiver is already contiguous with zero offset, returns
// the receiver unchanged; a contiguous slice of an unaligned mapped storage
// (storage.WrapCPUUnaligned) is copied byte-wise without aligning the rest.
func (t *Tensor) Contiguous() (*Tensor, error) {
	n := t.shape.NumElements()
	if t.IsContiguous() && t.storage.Unaligned() && n < t.storage.Len() {
		// A slice of a not-yet-aligned mapped storage: copy just its bytes.
		newT, err := Empty(t.DType(), t.shape.Dims(), t.Device())
		if err != nil {
			return nil, err
		}
		lo := t.DType().ByteSize(t.offset)
		copy(newT.storage.CPUBytes(), t.storage.RawCPUBytes()[lo:lo+t.DType().ByteSize(n)])
		runtime.KeepAlive(t) // the raw bytes are a file mapping t's cleanup unmaps
		return newT, nil
	}
	if t.IsContiguous() && t.offset == 0 {
		return t, nil
	}
	newT, err := Empty(t.DType(), t.shape.Dims(), t.Device())
	if err != nil {
		return nil, err
	}
	kind := t.Device().Kind()
	if kind == device.KindCPU {
		if err := copyStrided(newT, t); err != nil {
			return nil, err
		}
		return newT, nil
	}
	fn := contigFns[kind]
	if fn == nil {
		if kind == device.KindCUDA {
			return nil, errContigNoCUDA
		}
		return nil, fmt.Errorf("tensor.Contiguous: no %v handler registered (import ops or the kernels package)", kind)
	}
	if err := fn(newT, t); err != nil {
		return nil, err
	}
	return newT, nil
}

// copyStrided copies elements from src (with its strides) into dst (assumed
// contiguous, same shape & dtype). CPU-only for Phase 1.
func copyStrided(dst, src *Tensor) error {
	if dst.Device().Kind() != device.KindCPU {
		return fmt.Errorf("copyStrided: only CPU in Phase 1")
	}
	if dst.DType() != src.DType() {
		return fmt.Errorf("copyStrided: dtype mismatch %v vs %v", dst.DType(), src.DType())
	}
	if !dst.Shape().Equal(src.Shape()) {
		return fmt.Errorf("copyStrided: shape mismatch %v vs %v", dst.Shape(), src.Shape())
	}
	elemSize := dst.DType().Size()
	if elemSize == 0 {
		return fmt.Errorf("copyStrided: zero element size (quantized not supported)")
	}
	dstBuf := dst.storage.CPUBytes()
	srcBuf := src.storage.CPUBytes()
	n := src.NumElements()
	// Coalesced axes, then one copy per innermost run: a row of a permuted
	// or narrowed view is a memmove when its elements are adjacent.
	d, ss, _ := parallel.Coalesce(src.Shape().Dims(), src.strides.Slice(), make([]int, src.Rank()))
	inner := ss[len(ss)-1]
	zero := make([]int, len(d))
	parallel.For(n, parallel.Grain, func(lo, hi int) {
		parallel.StridedRuns(d, ss, zero, src.offset, 0, lo, hi, func(i, so, _, m int) {
			if inner == 1 {
				copy(dstBuf[i*elemSize:(i+m)*elemSize], srcBuf[so*elemSize:(so+m)*elemSize])
				return
			}
			switch elemSize {
			case 4:
				dv := unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(dstBuf))), len(dstBuf)/4)[i : i+m]
				sv := unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(srcBuf))), len(srcBuf)/4)
				for k := range dv {
					dv[k] = sv[so+k*inner]
				}
			case 2:
				dv := unsafe.Slice((*uint16)(unsafe.Pointer(unsafe.SliceData(dstBuf))), len(dstBuf)/2)[i : i+m]
				sv := unsafe.Slice((*uint16)(unsafe.Pointer(unsafe.SliceData(srcBuf))), len(srcBuf)/2)
				for k := range dv {
					dv[k] = sv[so+k*inner]
				}
			default:
				for k := range m {
					o := (so + k*inner) * elemSize
					copy(dstBuf[(i+k)*elemSize:(i+k+1)*elemSize], srcBuf[o:o+elemSize])
				}
			}
		})
	})
	runtime.KeepAlive(src) // srcBuf may be a file mapping src's cleanup unmaps
	return nil
}
