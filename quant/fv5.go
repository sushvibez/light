package quant

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// FV5 and FV5B are the two GGUF tensor types of the llama.cpp fork
// fermion-fv5 (ggml types 43 and 44), used by Fermion Research's Neutrino
// models. Neither has a quantizer: the blocks are converted offline from the
// release's own containers.
//
// FV5 block (104 bytes, 256 elements, 3.25 bits per weight):
//
//	f32   s_lo     low-magnitude scale
//	f32   s_hi     high-magnitude scale
//	u8    bp[32]   +1 plane (bit i of byte j is element 8j+i)
//	u8    bn[32]   -1 plane (disjoint from bp)
//	u8    br[32]   high-magnitude selector (subset of bp|bn)
//
// w[j] = (bp[j] - bn[j]) * (br[j] ? s_hi : s_lo). The scales are per row in
// the source container and are copied into every block of the row.
//
// FV5B block (260 bytes, 256 elements): f32 s, int8 qs[256]; w[j] = s*qs[j].
// The fork uses it for token_embd and output.
const (
	QKFV5          = 256
	FV5BlockBytes  = 104
	FV5BBlockBytes = 260
)

// fv5Masks[b][i] is all ones when bit i of byte b is set, else zero.
var fv5Masks = func() (t [256][8]uint32) {
	for b := range 256 {
		for i := range 8 {
			if b>>i&1 == 1 {
				t[b][i] = math.MaxUint32
			}
		}
	}
	return t
}()

// DecodeFV5Block writes the 256 values of one FV5 block to dst. The result
// is bit-identical to the fork's dequantize_row_fv5 (sign × magnitude in
// f32) for every valid block; an element with both bp and bn set (rejected
// by the fork's validator) decodes to zero as there.
func DecodeFV5Block(blk []byte, dst []float32) {
	_ = blk[FV5BlockBytes-1]
	_ = dst[QKFV5-1]
	lo := binary.LittleEndian.Uint32(blk[0:4])
	hi := binary.LittleEndian.Uint32(blk[4:8])
	diff := lo ^ hi
	for j := range 32 {
		mp, mn, mr := &fv5Masks[blk[8+j]], &fv5Masks[blk[40+j]], &fv5Masks[blk[72+j]]
		d := dst[8*j : 8*j+8 : 8*j+8]
		for i := range 8 {
			// Magnitude bits select s_hi or s_lo; nonzero only where exactly
			// one of bp / bn is set; a set bn flips the sign.
			mag := lo ^ (diff & mr[i])
			d[i] = math.Float32frombits(mag&(mp[i]^mn[i]) ^ (mn[i] & 0x80000000))
		}
	}
}

// DecodeFV5BBlock writes the 256 values of one FV5B block to dst.
func DecodeFV5BBlock(blk []byte, dst []float32) {
	_ = blk[FV5BBlockBytes-1]
	_ = dst[QKFV5-1]
	s := math.Float32frombits(binary.LittleEndian.Uint32(blk[0:4]))
	for i := range QKFV5 {
		dst[i] = s * float32(int8(blk[4+i]))
	}
}

// ValidateFV5 checks the fork's ggml_validate_row_data rules for FV5 bytes:
// finite scales, bp & bn == 0 and br ⊆ bp | bn in every block.
func ValidateFV5(raw []byte) error {
	if len(raw)%FV5BlockBytes != 0 {
		return fmt.Errorf("fv5: %d bytes is not whole blocks", len(raw))
	}
	for b := 0; b < len(raw)/FV5BlockBytes; b++ {
		blk := raw[b*FV5BlockBytes:]
		for _, off := range []int{0, 4} {
			v := float64(math.Float32frombits(binary.LittleEndian.Uint32(blk[off:])))
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("fv5: block %d has a non-finite scale", b)
			}
		}
		for j := range 32 {
			p, n, r := blk[8+j], blk[40+j], blk[72+j]
			if p&n != 0 {
				return fmt.Errorf("fv5: block %d byte %d has bp & bn != 0", b, j)
			}
			if r&^(p|n) != 0 {
				return fmt.Errorf("fv5: block %d byte %d has br outside bp | bn", b, j)
			}
		}
	}
	return nil
}

// DequantFV5 reads an FV5 tensor and returns F32. CPU only.
func DequantFV5(src *tensor.Tensor) (*tensor.Tensor, error) {
	return dequantBlocks(src, dtype.FV5, FV5BlockBytes, DecodeFV5Block)
}

// DequantFV5B reads an FV5B tensor and returns F32. CPU only.
func DequantFV5B(src *tensor.Tensor) (*tensor.Tensor, error) {
	return dequantBlocks(src, dtype.FV5B, FV5BBlockBytes, DecodeFV5BBlock)
}

// dequantBlocks expands a 256-element block format with decode.
func dequantBlocks(src *tensor.Tensor, want dtype.DType, blockBytes int, decode func([]byte, []float32)) (*tensor.Tensor, error) {
	if src.DType() != want {
		return nil, fmt.Errorf("Dequant%v: input dtype is %v", want, src.DType())
	}
	n := src.NumElements()
	if n%QKFV5 != 0 {
		return nil, fmt.Errorf("Dequant%v: element count %d not a multiple of %d", want, n, QKFV5)
	}
	if out, handled, err := dispatchCUDA(src); handled {
		return out, err
	}
	src, err := src.Contiguous()
	if err != nil {
		return nil, err
	}
	out, err := tensor.Zeros(dtype.F32, src.Shape().Dims(), src.Device())
	if err != nil {
		return nil, err
	}
	srcBuf := src.Storage().CPUBytes()[want.ByteSize(src.Offset()):]
	nb := n / QKFV5
	if len(srcBuf) < nb*blockBytes {
		return nil, fmt.Errorf("Dequant%v: src has %d bytes, expected %d", want, len(srcBuf), nb*blockBytes)
	}
	dst := f32View(out)
	for b := range nb {
		decode(srcBuf[b*blockBytes:(b+1)*blockBytes], dst[b*QKFV5:(b+1)*QKFV5])
	}
	runtime.KeepAlive(src) // srcBuf may be a file mapping (storage.WrapCPUOwned)
	return out, nil
}
