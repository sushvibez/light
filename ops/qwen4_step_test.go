package ops_test

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

func stepDevices(t *testing.T) []device.Device {
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	return devs
}

func hostI64s(t *testing.T, x *tensor.Tensor) []int64 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[int64](h)
}

// BlockStep and SparseBlockRows at positions inside a block, at its end and
// at the end of the capacity.
func TestBlockStepAndSparseRows(t *testing.T) {
	inf := float32(math.Inf(-1))
	for _, dev := range stepDevices(t) {
		for _, c := range []struct {
			pos    int64
			rows   []int64
			start  int64
			done   int // complete blocks
			pick   []int64
			sparse []int64
			last   int64
		}{
			{10, []int64{8, 9, 10, 11}, 8, 2, []int64{5, 1, 3}, []int64{5, 1, 3, 2, 13, 9, 11, 10}, 14},
			{11, []int64{8, 9, 10, 11}, 8, 3, []int64{0, 2, 1}, []int64{0, 2, 1, 3, 8, 10, 9, 11}, 11},
			{31, []int64{28, 29, 30, 31}, 28, 8, []int64{7, 6, 5}, []int64{7, 6, 5, 7, 15, 14, 13, 15}, 11},
		} {
			t.Run(fmt.Sprintf("%v/%d", dev, c.pos), func(t *testing.T) {
				pos, err := tensor.New([]int64{c.pos}, []int{1}, dev)
				if err != nil {
					t.Fatal(err)
				}
				rows, start, block, mask, err := ops.BlockStep(pos, 4, 8)
				if err != nil {
					t.Fatal(err)
				}
				if got := hostI64s(t, rows); !slices.Equal(got, c.rows) {
					t.Errorf("rows %v, want %v", got, c.rows)
				}
				if s, b := hostI64s(t, start)[0], hostI64s(t, block)[0]; s != c.start || b != c.start/4 {
					t.Errorf("start %d, block %d; want %d, %d", s, b, c.start, c.start/4)
				}
				for i, v := range nvHostF32(t, mask) {
					if want := map[bool]float32{true: 0, false: inf}[i < c.done]; v != want {
						t.Errorf("mask[%d] = %g, want %g", i, v, want)
					}
				}
				pick, err := tensor.New(c.pick, []int{1, len(c.pick)}, dev)
				if err != nil {
					t.Fatal(err)
				}
				sr, last, err := ops.SparseBlockRows(pick, pos, 4, 8, 2)
				if err != nil {
					t.Fatal(err)
				}
				if got := hostI64s(t, sr); !slices.Equal(got, c.sparse) {
					t.Errorf("sparse rows %v, want %v", got, c.sparse)
				}
				if l := hostI64s(t, last)[0]; l != c.last {
					t.Errorf("last %d, want %d", l, c.last)
				}
			})
		}
	}
}

// ngramHost is the hash and lookup written out plainly, as models/qwen4_ngram.go
// has it: the reference for NgramEmbed.
func ngramHost(g *ops.NgramTable, toks []int64) []float32 {
	heads := g.Heads()
	var out []float32
	for i := range toks {
		mixed, cut := toks[i]*g.Mult[0], false
		ids := make([]int64, heads)
		for s := 1; s < g.Size; s++ {
			tk := g.EOS
			if i-s >= 0 {
				tk = toks[i-s]
			}
			if cut = cut || tk == g.EOS; cut {
				tk = g.EOS
			}
			mixed ^= tk * g.Mult[s]
			for h := (s - 1) * g.PerOrder; h < s*g.PerOrder; h++ {
				r := mixed % g.Primes[h]
				if r < 0 {
					r += g.Primes[h]
				}
				ids[h] = r + g.Starts[h]
			}
		}
		for _, id := range ids {
			sh := g.Shards[id/g.RowsPerShard]
			r := int(id % g.RowsPerShard)
			b := sh.Storage().CPUBytes()
			for d := range g.Dim {
				var v float32
				if g.FP8 {
					v = dtype.Float8(b[r*g.Dim+d]).ToF32() * g.Scale
					v = math.Float32frombits((math.Float32bits(v) + 0x7FFF + (math.Float32bits(v)>>16)&1) &^ 0xFFFF)
				} else {
					v = math.Float32frombits((uint32(b[2*(r*g.Dim+d)]) | uint32(b[2*(r*g.Dim+d)+1])<<8) << 16)
				}
				out = append(out, v)
			}
		}
	}
	return out
}

// NgramEmbed token by token and three at a time against the plain lookup,
// for BF16 and FP8 tables, end-of-texts in the tokens, on every device with
// the kernel (the table in device memory on CUDA).
func TestNgramEmbed(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const dim, per = 8, 50
	for _, fp8 := range []bool{false, true} {
		g := &ops.NgramTable{Size: 3, PerOrder: 2, Dim: dim, EOS: 5, Mult: []int64{0x3FFFFFFFFFFF1, -0x7123456789AB, 0x55555555}, Primes: []int64{41, 43, 47, 53},
			RowsPerShard: per, FP8: fp8, Scale: 0.37}
		g.Starts = []int64{0, 41, 84, 131}
		for range 4 {
			var shard *tensor.Tensor
			var err error
			if fp8 {
				b := make([]byte, per*dim)
				for i := range b {
					b[i] = byte(rng.Intn(0x7F)) | byte(rng.Intn(2))<<7
				}
				shard, err = tensor.FromBytes(b, dtype.F8E4M3, []int{per, dim}, device.CPU())
			} else {
				v := make([]float32, per*dim)
				for i := range v {
					v[i] = float32(rng.NormFloat64())
				}
				if shard, err = tensor.New(v, []int{per, dim}, device.CPU()); err == nil {
					shard, err = ops.Cast(shard, dtype.BF16)
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			g.Shards = append(g.Shards, shard)
		}
		toks := make([]int64, 30)
		for i := range toks {
			toks[i] = int64(rng.Intn(64))
			if i%11 == 7 {
				toks[i] = g.EOS
			}
		}
		for _, dev := range stepDevices(t) {
			dg := *g
			var keep []*tensor.Tensor
			if device.IsCUDA(dev) {
				consts := slices.Concat(g.Mult, g.Primes, g.Starts)
				var err error
				if dg.Consts, err = tensor.New(consts, []int{len(consts)}, dev); err != nil {
					t.Fatal(err)
				}
				ptrs := make([]int64, len(g.Shards))
				for i, s := range g.Shards {
					d, err := s.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					keep = append(keep, d)
					ptrs[i] = int64(d.Storage().CUDAPtr())
				}
				dg.Shards = nil
				if dg.Ptrs, err = tensor.New(ptrs, []int{len(ptrs)}, dev); err != nil {
					t.Fatal(err)
				}
			}
			for _, act := range []dtype.DType{dtype.F32, dtype.BF16} {
				t.Run(fmt.Sprintf("fp8=%v/%v/%v", fp8, dev, act), func(t *testing.T) {
					want := ngramHost(g, toks)
					for _, n := range []int{1, 3} {
						hist, err := tensor.Zeros(dtype.I64, []int{64}, dev)
						if err != nil {
							t.Fatal(err)
						}
						var got []float32
						for i := 0; i < len(toks); i += n {
							tok, err := tensor.New(toks[i:i+n], []int{1, n}, dev)
							if err != nil {
								t.Fatal(err)
							}
							ps := make([]int64, n)
							for j := range ps {
								ps[j] = int64(i + j)
							}
							pos, err := tensor.New(ps, []int{n}, dev)
							if err != nil {
								t.Fatal(err)
							}
							e, err := ops.NgramEmbed(&dg, hist, tok, pos, act)
							if err != nil {
								t.Fatal(err)
							}
							got = append(got, nvHostF32(t, e)...)
						}
						if len(got) != len(want) {
							t.Fatalf("%d at a time: %d values, want %d", n, len(got), len(want))
						}
						for i := range got {
							if got[i] != want[i] {
								t.Fatalf("%d at a time: value %d (token %d) is %g, want %g", n, i, i/(g.Heads()*dim), got[i], want[i])
							}
						}
						if h := hostI64s(t, hist)[:len(toks)]; !slices.Equal(h, toks) {
							t.Errorf("history %v, want %v", h, toks)
						}
					}
				})
			}
			runtime.KeepAlive(keep)
		}
	}
}
