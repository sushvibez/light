package quant_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// mlxQuantize is mlx.core.quantize (affine), as in mlx/ops.cpp: per group
// the scale spans [min, max] over 2^bits − 1 steps, signed so the larger-
// magnitude edge is exact, and the bias is that edge.
func mlxQuantize(w []float32, N, K, group, bits int) (codes []uint32, scales, biases []float32) {
	nBins := float32(int(1)<<bits - 1)
	per := 32 / bits
	G := K / group
	codes = make([]uint32, N*K/per)
	scales, biases = make([]float32, N*G), make([]float32, N*G)
	for n := range N {
		for g := range G {
			seg := w[n*K+g*group : n*K+(g+1)*group]
			lo, hi := seg[0], seg[0]
			for _, v := range seg {
				lo, hi = min(lo, v), max(hi, v)
			}
			s := max((hi-lo)/nBins, 1e-7)
			edge := hi
			if float32(math.Abs(float64(lo))) > float32(math.Abs(float64(hi))) {
				edge = lo
			} else {
				s = -s
			}
			q0 := float32(math.RoundToEven(float64(edge / s)))
			b := edge
			if q0 != 0 {
				s = edge / q0
			} else {
				b = 0
			}
			scales[n*G+g], biases[n*G+g] = s, b
			for i, v := range seg {
				q := min(max(float32(math.RoundToEven(float64((v-b)/s))), 0), nBins)
				k := g*group + i
				codes[(n*K+k)/per] |= uint32(q) << (bits * (k % per))
			}
		}
	}
	return codes, scales, biases
}

func TestMLXDequant(t *testing.T) {
	const N, K, G = 6, 128, 64
	r := rand.New(rand.NewSource(1))
	w := make([]float32, N*K)
	for i := range w {
		w[i] = float32(r.NormFloat64())
	}
	for _, bits := range []int{2, 4, 8} {
		codes, sc, bi := mlxQuantize(w, N, K, G, bits)
		ct, _ := tensor.New(codes, []int{N, K * bits / 32}, device.CPU())
		st, _ := tensor.New(sc, []int{N, K / G}, device.CPU())
		bt, _ := tensor.New(bi, []int{N, K / G}, device.CPU())
		dq, err := quant.DequantMLX(ct, st, bt, G, bits)
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](dq)
		step := 0.0
		for i := range got {
			step = max(step, math.Abs(float64(got[i]-w[i])))
		}
		// The pinned edge can push the far end past the last code: within
		// one step of the original.
		maxStep := 0.0
		for _, s := range sc {
			maxStep = max(maxStep, math.Abs(float64(s)))
		}
		if step > maxStep*1.001 {
			t.Errorf("%d-bit: max |dq − w| %g > step %g", bits, step, maxStep)
		}
		// Exact against s · q + b with q read straight from the words.
		per := 32 / bits
		for i := range got {
			n, k := i/K, i%K
			q := codes[i/per] >> (bits * (k % per)) & (1<<bits - 1)
			g := n*(K/G) + k/G
			if want := sc[g]*float32(q) + bi[g]; got[i] != want {
				t.Fatalf("%d-bit: element %d = %g, want %g", bits, i, got[i], want)
			}
		}
		if bits != 4 {
			continue
		}
		q4, err := quant.FromMLX(ct, st, bt, G)
		if err != nil {
			t.Fatal(err)
		}
		via, err := q4.Dequant()
		if err != nil {
			t.Fatal(err)
		}
		diff := 0.0
		for i := range via {
			diff = max(diff, math.Abs(float64(via[i]-got[i])))
		}
		if diff > 1e-6 {
			t.Errorf("Int4 vs MLX dequant: max diff %g", diff)
		}
		t.Logf("4-bit: max |dq − w| %.4f, Int4 vs MLX %.2g", step, diff)
	}
}

// MLXTable.Rows expands looked-up rows exactly as DequantMLX does.
func TestMLXTableRows(t *testing.T) {
	const N, K, G = 7, 128, 64
	r := rand.New(rand.NewSource(2))
	w := make([]float32, N*K)
	for i := range w {
		w[i] = float32(r.NormFloat64())
	}
	for _, bits := range []int{2, 4, 8} {
		codes, sc, bi := mlxQuantize(w, N, K, G, bits)
		ct, _ := tensor.New(codes, []int{N, K * bits / 32}, device.CPU())
		st, _ := tensor.New(sc, []int{N, K / G}, device.CPU())
		bt, _ := tensor.New(bi, []int{N, K / G}, device.CPU())
		dq, err := quant.DequantMLX(ct, st, bt, G, bits)
		if err != nil {
			t.Fatal(err)
		}
		full := tensor.MustSlice[float32](dq)
		tab, err := quant.NewMLXTable(ct, st, bt, G, bits)
		if err != nil {
			t.Fatal(err)
		}
		ids := []int64{6, 0, 3, 3}
		out := make([]float32, len(ids)*K)
		if err := tab.Rows(ids, out); err != nil {
			t.Fatal(err)
		}
		for i, id := range ids {
			for k := range K {
				if out[i*K+k] != full[int(id)*K+k] {
					t.Fatalf("%d-bit: row %d col %d = %g, want %g", bits, id, k, out[i*K+k], full[int(id)*K+k])
				}
			}
		}
		// Codes at an odd address (an mlx shard) are read in place.
		var cb []byte
		for _, v := range codes {
			cb = binary.LittleEndian.AppendUint32(cb, v)
		}
		uc := unalignedTensor(t, cb, dtype.U32, N, K*bits/32)
		utab, err := quant.NewMLXTable(uc, st, bt, G, bits)
		if err != nil {
			t.Fatal(err)
		}
		uout := make([]float32, len(ids)*K)
		if err := utab.Rows(ids, uout); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(uout, out) || !uc.Storage().Unaligned() {
			t.Errorf("%d-bit: misaligned codes: rows differ or the table was copied", bits)
		}
		if err := tab.Rows([]int64{N}, make([]float32, K)); err == nil {
			t.Errorf("%d-bit: row %d accepted", bits, N)
		}
	}
}

// unalignedTensor stores raw (little-endian elements of dt) at an odd
// address, as a tensor of an mlx shard's mapping is
// (storage.WrapCPUUnaligned).
func unalignedTensor(t *testing.T, raw []byte, dt dtype.DType, dims ...int) *tensor.Tensor {
	buf := make([]byte, len(raw)+1)
	copy(buf[1:], raw)
	n := 1
	for _, d := range dims {
		n *= d
	}
	x, err := tensor.FromStorage(storage.WrapCPUUnaligned(dt, n, buf[1:], nil), dims)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// ExpertInt4 reads expert e of stacked, misaligned BF16-scaled MLX
// weights in place and matches quant.FromMLX on that expert's gate and up
// with their rows concatenated, bit for bit; a recycled destination is
// written in place.
func TestMLXExpertInt4(t *testing.T) {
	const E, Ng, K, G = 3, 8, 128, 64
	r := rand.New(rand.NewSource(3))
	type stack struct {
		x              *quant.MLXExperts
		codes          [][]uint32
		scales, biases [][]float32 // BF16-rounded
		w, s, b        *tensor.Tensor
		N              int
	}
	mk := func(N int) *stack {
		st := &stack{N: N}
		var cb, sb, bb []byte
		for range E {
			w := make([]float32, N*K)
			for i := range w {
				w[i] = float32(r.NormFloat64())
			}
			c, s, b := mlxQuantize(w, N, K, G, 4)
			for i := range s {
				s[i] = dtype.BF16FromF32(s[i]).ToF32()
				b[i] = dtype.BF16FromF32(b[i]).ToF32()
				sb = binary.LittleEndian.AppendUint16(sb, uint16(dtype.BF16FromF32(s[i])))
				bb = binary.LittleEndian.AppendUint16(bb, uint16(dtype.BF16FromF32(b[i])))
			}
			for _, v := range c {
				cb = binary.LittleEndian.AppendUint32(cb, v)
			}
			st.codes, st.scales, st.biases = append(st.codes, c), append(st.scales, s), append(st.biases, b)
		}
		st.w = unalignedTensor(t, cb, dtype.U32, E, N, K/8)
		st.s = unalignedTensor(t, sb, dtype.BF16, E, N, K/G)
		st.b = unalignedTensor(t, bb, dtype.BF16, E, N, K/G)
		var err error
		if st.x, err = quant.NewMLXExperts(st.w, st.s, st.b, G); err != nil {
			t.Fatal(err)
		}
		return st
	}
	gate, up := mk(Ng), mk(Ng)
	// want is FromMLX on expert e of st (aligned, F32 scales).
	want := func(st *stack, e int) quant.Int4 {
		ct, _ := tensor.New(st.codes[e], []int{st.N, K / 8}, device.CPU())
		s, _ := tensor.New(st.scales[e], []int{st.N, K / G}, device.CPU())
		b, _ := tensor.New(st.biases[e], []int{st.N, K / G}, device.CPU())
		q, err := quant.FromMLX(ct, s, b, G)
		if err != nil {
			t.Fatal(err)
		}
		return q
	}
	var dst quant.Int4
	for _, e := range []int{2, 0, 1} {
		before := dst.Codes
		if err := quant.ExpertInt4(&dst, e, gate.x, up.x); err != nil {
			t.Fatal(err)
		}
		if before != nil && dst.Codes != before {
			t.Error("a destination of the right shape was reallocated")
		}
		g, u := want(gate, e), want(up, e)
		for _, f := range []struct {
			name      string
			got, a, b *tensor.Tensor
		}{{"codes", dst.Codes, g.Codes, u.Codes}, {"scales", dst.Scales, g.Scales, u.Scales}, {"zeros", dst.Zeros, g.Zeros, u.Zeros}} {
			if f.got.Dim(0) != 2*Ng {
				t.Fatalf("%s %v", f.name, f.got.Shape())
			}
			var gotB, wantB []byte
			switch f.got.DType() {
			case dtype.U32:
				for _, v := range tensor.MustSlice[uint32](f.got) {
					gotB = binary.LittleEndian.AppendUint32(gotB, v)
				}
				for _, v := range append(tensor.MustSlice[uint32](f.a), tensor.MustSlice[uint32](f.b)...) {
					wantB = binary.LittleEndian.AppendUint32(wantB, v)
				}
			default:
				for _, v := range tensor.MustSlice[float32](f.got) {
					gotB = binary.LittleEndian.AppendUint32(gotB, math.Float32bits(v))
				}
				for _, v := range append(tensor.MustSlice[float32](f.a), tensor.MustSlice[float32](f.b)...) {
					wantB = binary.LittleEndian.AppendUint32(wantB, math.Float32bits(v))
				}
			}
			if !bytes.Equal(gotB, wantB) {
				t.Errorf("expert %d: %s differ from FromMLX + concat", e, f.name)
			}
		}
	}
	for _, x := range []*tensor.Tensor{gate.w, gate.s, gate.b, up.w} {
		if !x.Storage().Unaligned() {
			t.Error("reading an expert aligned (copied) the whole stack")
		}
	}
	if err := quant.ExpertInt4(&dst, E, gate.x); err == nil {
		t.Error("expert E accepted")
	}
}
