package models

import "math"

// torchRandn reproduces torch.randn(n, generator=torch.Generator().manual_seed(seed))
// in float32 on the CPU, for n ≥ 16 and a multiple of 16: one 24-bit uniform
// per element from the Mersenne Twister, then Box-Muller within each block
// of 16 (data[j], data[j+8] from u1 = 1 − data[j] and u2 = data[j+8];
// ATen's normal_fill). torch's AVX2 build computes log, cos and sin in
// float32 vector code; this uses float64 rounded to float32, which can
// differ in the last bit.
//
// The stream is generated in blocks, so rows of a (rows, width) table can be
// produced lazily in order (width a multiple of 16).
type torchRandn struct {
	mt *mirageMT19937
}

func newTorchRandn(seed uint32) *torchRandn { return &torchRandn{mt: newMirageMT(seed)} }

// fill writes the next len(out) values (a multiple of 16).
func (g *torchRandn) fill(out []float32) {
	const twoPi = 2 * math.Pi
	for b := 0; b+16 <= len(out); b += 16 {
		u := out[b : b+16]
		for i := range u {
			u[i] = float32(float64(g.mt.next()&(1<<24-1)) * (1.0 / (1 << 24)))
		}
		for j := range 8 {
			u1 := 1 - u[j]
			u2 := u[j+8]
			radius := float32(math.Sqrt(float64(float32(-2 * float32(math.Log(float64(u1)))))))
			theta := float32(twoPi * float64(u2))
			u[j] = radius * float32(math.Cos(float64(theta)))
			u[j+8] = radius * float32(math.Sin(float64(theta)))
		}
	}
}

// aceLoopTable is ACE Music's initial loop state, torch.randn(context,
// width) with seed 42 divided by √width, generated row by row as far as a
// forward needs it (the full table is 24576 × 2048).
type aceLoopTable struct {
	g     *torchRandn
	width int
	rows  []float32
}

func newAceLoopTable(width int) *aceLoopTable {
	return &aceLoopTable{g: newTorchRandn(42), width: width}
}

// slice returns rows [start, start+n) (n × width), extending the table.
func (t *aceLoopTable) slice(start, n int) []float32 {
	need := (start + n) * t.width
	if have := len(t.rows); need > have {
		t.rows = append(t.rows, make([]float32, need-have)...)
		fresh := t.rows[have:]
		t.g.fill(fresh)
		s := float32(math.Sqrt(float64(t.width)))
		for i := range fresh {
			fresh[i] /= s
		}
	}
	return t.rows[start*t.width : need]
}

// torchRandnN is torch.randn(n) on a CPU generator seeded with seed, for
// any n ≥ 16: blocks of 16 as fill, and when n is not a multiple of 16 the
// last 16 values recomputed from 16 fresh uniforms (ATen's normal_fill).
func torchRandnN(seed uint32, n int) []float32 {
	if n < 16 {
		panic("torchRandnN: n < 16 takes ATen's scalar path, not modelled")
	}
	g := newTorchRandn(seed)
	out := make([]float32, n)
	g.fill(out[:n/16*16])
	if n%16 != 0 {
		// The remaining uniforms are drawn for every element first, then
		// the tail block is redrawn: draw the n%16 uniforms the bulk loop
		// consumed for the leftover elements, then 16 new ones.
		for range n % 16 {
			g.mt.next()
		}
		g.fill(out[n-16:])
	}
	return out
}

// TorchRandn is torch.randn(n) in float32 from a CPU generator seeded with
// seed (torch.Generator().manual_seed(seed); torch's Mersenne Twister takes
// the seed's low 32 bits), n ≥ 16: pipelines whose release samples its
// noise that way reproduce its images for a seed.
func TorchRandn(seed uint64, n int) []float32 { return torchRandnN(uint32(seed), n) }
