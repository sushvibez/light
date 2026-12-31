package quant

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"slices"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/tensor"
)

// MLX affine quantization (mlx.core.quantize, mode "affine"), the format of
// mlx-lm / mlx-community checkpoints. For a (N, K) weight with groups of G
// along K and b bits:
//
//	weight U32 (N, K·b/32)  field j (b bits, low bits first) of word c holds
//	                         the code of W[n, c·32/b + j]
//	scales (N, K/G), biases (N, K/G)  usually BF16
//	W[n, k] = scales[n, k/G] · q(n, k) + biases[n, k/G]
//
// Stacked MoE experts (switch_mlp) add a leading expert axis. Light reads
// b ∈ {2, 4, 8} (the fields then never straddle a word).

// mlxShape checks a rank-2 MLX weight against its scales / biases and
// returns N, K.
func mlxShape(w, scales, biases *tensor.Tensor, group, bits int) (int, int, error) {
	if bits != 2 && bits != 4 && bits != 8 {
		return 0, 0, fmt.Errorf("quant: MLX %d-bit weights not supported (2, 4, 8)", bits)
	}
	if w.Rank() != 2 || scales.Rank() != 2 || biases.Rank() != 2 || group <= 0 {
		return 0, 0, fmt.Errorf("quant: MLX weight %v, scales %v, biases %v, group %d: rank-2 expected",
			w.Shape(), scales.Shape(), biases.Shape(), group)
	}
	N, K := w.Dim(0), w.Dim(1)*32/bits
	if K%group != 0 || group%(32/bits) != 0 || scales.Dim(0) != N || scales.Dim(1) != K/group || !scales.Shape().Equal(biases.Shape()) {
		return 0, 0, fmt.Errorf("quant: MLX weight %v (%d-bit), scales %v, biases %v, group %d inconsistent",
			w.Shape(), bits, scales.Shape(), biases.Shape(), group)
	}
	return N, K, nil
}

// hostF32 returns t as a new F32 host slice (any float dtype), read in
// place from a mapped storage (hostBytes).
func hostF32(t *tensor.Tensor) ([]float32, error) {
	raw, owner, err := hostBytes(t)
	if err != nil {
		return nil, err
	}
	out := make([]float32, t.NumElements())
	err = widenInto(out, raw, t.DType())
	runtime.KeepAlive(owner) // raw may be a mapping the owner releases
	return out, err
}

// FromMLX converts a 4-bit MLX affine weight to Int4 losslessly in the
// codes: the packing is already Int4's, so Codes is w itself (no copy for
// a host tensor) and only the affine pair is rewritten, Zeros = −biases /
// scales (scales 0, never produced by mlx.quantize, maps to zero 0).
func FromMLX(w, scales, biases *tensor.Tensor, group int) (Int4, error) {
	N, K, err := mlxShape(w, scales, biases, group, 4)
	if err != nil {
		return Int4{}, err
	}
	if w.DType() != dtype.U32 {
		return Int4{}, fmt.Errorf("quant.FromMLX: weight is %v, want U32", w.DType())
	}
	sc, err := hostF32(scales)
	if err != nil {
		return Int4{}, err
	}
	bi, err := hostF32(biases)
	if err != nil {
		return Int4{}, err
	}
	s := sc
	z := make([]float32, len(bi))
	for i, b := range bi {
		if s[i] != 0 {
			z[i] = -b / s[i]
		}
	}
	codes, err := w.Contiguous()
	if err != nil {
		return Int4{}, err
	}
	st, err := tensor.New(s, []int{N, K / group}, device.CPU())
	if err != nil {
		return Int4{}, err
	}
	zt, err := tensor.New(z, []int{N, K / group}, device.CPU())
	if err != nil {
		return Int4{}, err
	}
	return Int4{Codes: codes, Scales: st, Zeros: zt, Group: group}, nil
}

// DequantMLX expands an MLX affine weight (N, K·bits/32) to an F32 (N, K)
// host tensor, W = scales · q + biases formed in F32.
func DequantMLX(w, scales, biases *tensor.Tensor, group, bits int) (*tensor.Tensor, error) {
	N, K, err := mlxShape(w, scales, biases, group, bits)
	if err != nil {
		return nil, err
	}
	codes, err := u32s(w, "weight")
	if err != nil {
		return nil, err
	}
	sc, err := hostF32(scales)
	if err != nil {
		return nil, err
	}
	bi, err := hostF32(biases)
	if err != nil {
		return nil, err
	}
	out := make([]float32, N*K)
	DequantMLXRows(out, codes, sc, bi, N, K, group, bits)
	return tensor.New(out, []int{N, K}, device.CPU())
}

// DequantMLXRows is DequantMLX on host slices: codes (N·K·bits/32), scales
// and biases (N·K/G) into out (N·K).
func DequantMLXRows(out []float32, codes []uint32, scales, biases []float32, N, K, group, bits int) {
	per, mask, G := 32/bits, uint32(1)<<bits-1, K/group
	parallel.For(N, max(1, parallel.Grain/(K+1)), func(lo, hi int) {
		for n := lo; n < hi; n++ {
			row := codes[n*K/per : (n+1)*K/per]
			o := out[n*K : (n+1)*K]
			for k := 0; k < K; k += per {
				word := row[k/per]
				g := n*G + k/group
				s, b := scales[g], biases[g]
				for j := range per {
					o[k+j] = s*float32(word>>(bits*j)&mask) + b
				}
			}
		}
	})
}

// MLXTable is an MLX-quantized (N, K) table kept packed on the host, for
// embeddings: Rows expands only the looked-up rows, exactly as DequantMLX
// would. The codes are read in place (a mapped checkpoint stays mapped).
type MLXTable struct {
	codes             []byte // little-endian U32 words, any alignment
	scales, biases    []float32
	N, K, Group, Bits int
	Codes             *tensor.Tensor // the packed weight (U32, host); owns codes
}

// NewMLXTable keeps an MLX weight / scales / biases triple packed (scales
// and biases widened to F32).
func NewMLXTable(w, scales, biases *tensor.Tensor, group, bits int) (*MLXTable, error) {
	N, K, err := mlxShape(w, scales, biases, group, bits)
	if err != nil {
		return nil, err
	}
	if w.DType() != dtype.U32 {
		return nil, fmt.Errorf("quant.NewMLXTable: weight is %v, want U32", w.DType())
	}
	c, codes, err := hostBytes(w)
	if err != nil {
		return nil, err
	}
	sc, err := hostF32(scales)
	if err != nil {
		return nil, err
	}
	bi, err := hostF32(biases)
	if err != nil {
		return nil, err
	}
	return &MLXTable{codes: c, scales: sc, biases: bi, N: N, K: K, Group: group, Bits: bits, Codes: codes}, nil
}

// Rows writes the dequantized rows ids into out (len(ids)·K).
func (t *MLXTable) Rows(ids []int64, out []float32) error {
	if len(out) != len(ids)*t.K {
		return fmt.Errorf("quant.MLXTable.Rows: %d values for %d rows of %d", len(out), len(ids), t.K)
	}
	words, G := t.K*t.Bits/32, t.K/t.Group
	row := make([]uint32, words)
	for i, id := range ids {
		if id < 0 || int(id) >= t.N {
			return fmt.Errorf("quant.MLXTable.Rows: row %d outside [0, %d)", id, t.N)
		}
		n := int(id)
		raw := t.codes[n*words*4:]
		for j := range row {
			row[j] = binary.LittleEndian.Uint32(raw[4*j:])
		}
		DequantMLXRows(out[i*t.K:(i+1)*t.K], row, t.scales[n*G:(n+1)*G], t.biases[n*G:(n+1)*G], 1, t.K, t.Group, t.Bits)
	}
	return nil
}

// hostBytes returns the bytes of t read in place: a contiguous host tensor
// over a mapped, not yet aligned storage (storage.WrapCPUUnaligned) is not
// copied or aligned; anything else is made a contiguous host tensor first.
// The tensor returned owns the bytes (keep it alive while they are used).
func hostBytes(t *tensor.Tensor) ([]byte, *tensor.Tensor, error) {
	if t.Device().Kind() != device.KindCPU || !t.IsContiguous() {
		c, err := t.To(device.CPU())
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			return nil, nil, err
		}
		t = c
	}
	lo := t.DType().ByteSize(t.Offset())
	return t.Storage().RawCPUBytes()[lo : lo+t.DType().ByteSize(t.NumElements())], t, nil
}

// widenInto writes the F32 / BF16 / F16 values in raw (little-endian, any
// alignment) to dst, as hostF32 converts them.
func widenInto(dst []float32, raw []byte, dt dtype.DType) error {
	switch dt {
	case dtype.F32:
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
	case dtype.BF16:
		for i := range dst {
			dst[i] = dtype.BFloat16(binary.LittleEndian.Uint16(raw[2*i:])).ToF32()
		}
	case dtype.F16:
		for i := range dst {
			dst[i] = dtype.Half(binary.LittleEndian.Uint16(raw[2*i:])).ToF32()
		}
	default:
		return fmt.Errorf("quant: MLX scales / biases are %v, want F32 / BF16 / F16", dt)
	}
	return nil
}

// MLXExperts is a stacked 4-bit MLX MoE weight, (E, N, K/8) U32 codes with
// (E, N, K/G) scales and biases, read in place from host storage (the
// memory-mapped checkpoint): ExpertInt4 takes one expert's rows straight
// into a quant.Int4 without a copy of the stack or of the expert.
type MLXExperts struct {
	codes, scales, biases []byte
	sdt                   dtype.DType
	E, N, K, Group        int
	// keep holds the tensors: the bytes above may be a file mapping that
	// is released when its last tensor is collected.
	keep [3]*tensor.Tensor
}

// NewMLXExperts wraps a stacked 4-bit MLX weight / scales / biases triple.
func NewMLXExperts(w, scales, biases *tensor.Tensor, group int) (*MLXExperts, error) {
	if w.Rank() != 3 || scales.Rank() != 3 || !scales.Shape().Equal(biases.Shape()) || scales.DType() != biases.DType() || group <= 0 {
		return nil, fmt.Errorf("quant: MLX experts %v, scales %v, biases %v: want (E, N, ·) stacks", w.Shape(), scales.Shape(), biases.Shape())
	}
	if w.DType() != dtype.U32 {
		return nil, fmt.Errorf("quant.NewMLXExperts: weight is %v, want U32", w.DType())
	}
	E, N, K := w.Dim(0), w.Dim(1), w.Dim(2)*8
	if K%group != 0 || group%8 != 0 || scales.Dim(0) != E || scales.Dim(1) != N || scales.Dim(2) != K/group {
		return nil, fmt.Errorf("quant: MLX experts %v (4-bit), scales %v, group %d inconsistent", w.Shape(), scales.Shape(), group)
	}
	x := &MLXExperts{sdt: scales.DType(), E: E, N: N, K: K, Group: group}
	var err error
	if x.codes, x.keep[0], err = hostBytes(w); err != nil {
		return nil, err
	}
	if x.scales, x.keep[1], err = hostBytes(scales); err != nil {
		return nil, err
	}
	x.biases, x.keep[2], err = hostBytes(biases)
	return x, err
}

// hostBuf returns t when it is a host tensor of dt and dims whose bytes
// can be written in place, else a new one.
func hostBuf(t *tensor.Tensor, dt dtype.DType, dims ...int) (*tensor.Tensor, error) {
	if t != nil && t.DType() == dt && t.Device().Kind() == device.KindCPU && t.IsContiguous() && t.Offset() == 0 &&
		!t.Storage().Unaligned() && slices.Equal(t.Shape().Dims(), dims) {
		return t, nil
	}
	return tensor.Empty(dt, dims, device.CPU())
}

// f32View is the storage of a contiguous F32 host tensor.
func f32View(t *tensor.Tensor) []float32 {
	b := t.Storage().CPUBytes()
	return unsafe.Slice((*float32)(unsafe.Pointer(unsafe.SliceData(b))), t.NumElements())
}

// ExpertInt4 writes expert e of the stacks xs, their rows concatenated in
// order (gate then up), into dst as FromMLX and a row concatenation
// would: the codes copied once from the stacks, Scales the scales widened
// to F32, Zeros = −biases / scales. dst's host buffers are written in
// place when their shapes match (a recycled slot), else allocated.
func ExpertInt4(dst *Int4, e int, xs ...*MLXExperts) error {
	if len(xs) == 0 {
		return fmt.Errorf("quant.ExpertInt4: no stacks")
	}
	N, K, G := 0, xs[0].K, xs[0].Group
	for _, x := range xs {
		if x.K != K || x.Group != G || e < 0 || e >= x.E {
			return fmt.Errorf("quant.ExpertInt4: expert %d of stacks (E %d, K %d, group %d / %d, K %d)", e, x.E, x.K, x.Group, G, K)
		}
		N += x.N
	}
	var err error
	if dst.Codes, err = hostBuf(dst.Codes, dtype.U32, N, K/8); err != nil {
		return err
	}
	if dst.Scales, err = hostBuf(dst.Scales, dtype.F32, N, K/G); err != nil {
		return err
	}
	if dst.Zeros, err = hostBuf(dst.Zeros, dtype.F32, N, K/G); err != nil {
		return err
	}
	dst.Group, dst.Perm = G, nil
	codes, sc, zr := dst.Codes.Storage().CPUBytes(), f32View(dst.Scales), f32View(dst.Zeros)
	bi := make([]float32, xs[0].N*(K/G))
	row := 0
	for _, x := range xs {
		cb := x.N * K / 2 // code bytes of one expert
		copy(codes[row*K/2:], x.codes[e*cb:(e+1)*cb])
		ng, eb := x.N*(K/G), x.sdt.ByteSize(x.N*(K/G))
		s := sc[row*(K/G) : row*(K/G)+ng]
		if err := widenInto(s, x.scales[e*eb:(e+1)*eb], x.sdt); err != nil {
			return err
		}
		if len(bi) < ng {
			bi = make([]float32, ng)
		}
		if err := widenInto(bi[:ng], x.biases[e*eb:(e+1)*eb], x.sdt); err != nil {
			return err
		}
		z := zr[row*(K/G) : row*(K/G)+ng]
		for i, b := range bi[:ng] {
			z[i] = 0
			if s[i] != 0 {
				z[i] = -b / s[i]
			}
		}
		row += x.N
	}
	runtime.KeepAlive(xs) // x.keep owns the (possibly mapped) bytes read above
	return nil
}
