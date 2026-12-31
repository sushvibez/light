//go:build darwin && arm64 && !nometal

package metal

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/metaldev"
	"github.com/sushvibez/light/tensor"
)

func init() {
	tensor.RegisterContig(device.KindMetal, copyStridedToContig)
	tensor.RegisterCopy(device.KindMetal, copyDeviceToDevice)
	tensor.RegisterCopyFromHost(device.KindMetal, copyFromHost)
	tensor.RegisterPitchedCopy(device.KindMetal, pitchedCopy)
}

// pitchedCopy is tensor.Assign's Metal path (a KV-cache append into a
// capacity buffer, a slice assignment): rows of width elements from the
// contiguous src to dst's offset + r·pitch, in one dispatch of gather.metal's
// slab kernel.
func pitchedCopy(dst, src *tensor.Tensor, rows, width, pitch int) error {
	suf, ok := widthSuffix(dst.DType().Size())
	if !ok {
		return fmt.Errorf("metal: pitched copy of %v (%d-byte elements) not supported", dst.DType(), dst.DType().Size())
	}
	n := rows * width
	if n == 0 {
		return nil
	}
	if err := checkU32("Assign", n, pitch); err != nil {
		return err
	}
	d, err := dev()
	if err != nil {
		return err
	}
	return run1D(d, "gather", "slab_"+suf, []metaldev.Arg{arg(src), arg(dst), words(uint32(n), uint32(width), uint32(pitch), 0)}, n)
}

// copyStridedToContig implements tensor.Contiguous on Metal: gather src
// (any strides; bound at its offset) into the packed dst. 1-, 2- and
// 4-byte elements copy directly, 8-byte ones as uint pairs (a trailing
// axis of 2, strides doubled).
func copyStridedToContig(dst, src *tensor.Tensor) error {
	if !dst.IsContiguous() || dst.Offset() != 0 {
		return fmt.Errorf("metal Contiguous: dst must be contiguous")
	}
	if !dst.Shape().Equal(src.Shape()) || dst.DType() != src.DType() {
		return fmt.Errorf("metal Contiguous: shape or dtype mismatch")
	}
	n := src.NumElements()
	if n == 0 {
		return nil
	}
	d, err := dev()
	if err != nil {
		return err
	}
	dims := src.Shape().Dims()
	str := src.Strides().Slice()
	var fn string
	switch src.DType().Size() {
	case 1:
		fn = "copy_strided_u8"
	case 2:
		fn = "copy_strided_u16"
	case 4:
		fn = "copy_strided_u32"
	case 8:
		fn = "copy_strided_u32"
		dims = append(append([]int(nil), dims...), 2)
		s2 := make([]int, len(str)+1)
		for i, s := range str {
			s2[i] = 2 * s
		}
		s2[len(str)] = 1
		str = s2
		n *= 2
	default:
		return fmt.Errorf("metal Contiguous: dtype %v (%d-byte elements) not supported", src.DType(), src.DType().Size())
	}
	if err := checkU32("Contiguous", n); err != nil {
		return err
	}
	meta, err := ints(dims, str)
	if err != nil {
		return err
	}
	return run1D(d, "elementwise", fn, []metaldev.Arg{arg(src), arg(dst), meta, words(uint32(n), uint32(len(dims)), 0, 0)}, n)
}

// copyDeviceToDevice copies a contiguous src into dst (CopyFrom).
func copyDeviceToDevice(dst, src *tensor.Tensor) error {
	d, err := dev()
	if err != nil {
		return err
	}
	return copyBytes(d, dst, src, src.DType().ByteSize(src.NumElements()))
}

// copyBytes copies nb bytes from src's first element to dst's on the GPU.
func copyBytes(d *metaldev.Device, dst, src *tensor.Tensor, nb int) error {
	if nb == 0 {
		return nil
	}
	s, t := arg(src), arg(dst)
	if nb%4 == 0 && s.Off%4 == 0 && t.Off%4 == 0 {
		if err := checkU32("copy", nb/4); err != nil {
			return err
		}
		return run1D(d, "elementwise", "copy_u32", []metaldev.Arg{s, t, words(uint32(nb / 4))}, nb/4)
	}
	if err := checkU32("copy", nb); err != nil {
		return err
	}
	return run1D(d, "elementwise", "copy_u8", []metaldev.Arg{s, t, words(uint32(nb))}, nb)
}

// copyFromHost writes a contiguous CPU tensor's bytes into dst's buffer.
func copyFromHost(dst, src *tensor.Tensor) error {
	d, err := dev()
	if err != nil {
		return err
	}
	nbytes := src.DType().ByteSize(src.NumElements())
	srcBytes := src.Storage().CPUBytes()
	if lo := src.DType().ByteSize(src.Offset()); lo > 0 {
		srcBytes = srcBytes[lo:]
	}
	if nbytes > len(srcBytes) {
		nbytes = len(srcBytes)
	}
	return d.Write(dst.Storage().MetalBuffer(), uint64(dst.DType().ByteSize(dst.Offset())), srcBytes[:nbytes])
}
