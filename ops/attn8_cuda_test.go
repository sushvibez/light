//go:build !nocuda && cgo

package ops_test

import (
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// FlashAttention8 on CUDA against its CPU reference (the same codes and
// scales; sums in another order), with F16 P·V everywhere from compute
// capability 7.5 and E4M3 P·V from 8.9; the error from exact attention is
// logged. Auto picks the one the GPU has, and a run repeats bit for bit.
func TestFlashAttention8CUDAParity(t *testing.T) {
	gpu := gpuOrSkip(t)
	major, minor, err := device.CUDAComputeCapability(gpu.Ordinal())
	if err != nil {
		t.Fatal(err)
	}
	cc := major*10 + minor
	for _, c := range attn8Cases {
		x, vals := attn8Inputs(t, c)
		exact, _ := attn8Exact(c, vals)
		for _, pv := range []ops.Attn8PV{ops.Attn8F16, ops.Attn8FP8} {
			if pv == ops.Attn8FP8 && cc < 89 {
				t.Logf("%v fp8: compute capability %d.%d has no FP8 mma", c, major, minor)
				continue
			}
			ref := attn8Run(t, x, device.CPU(), pv)
			t0 := time.Now()
			got := attn8Run(t, x, gpu, pv)
			d := time.Since(t0)
			r := make([]float64, len(ref))
			for i, v := range ref {
				r[i] = float64(v)
			}
			e := relL2(got, r)
			t.Logf("%v %v: relative L2 %.3g from the CPU reference (at most %g), %.3g from exact (CPU %.3g); %v",
				c, pv, e, attn8CUDABar, relL2(got, exact), relL2(ref, exact), d)
			if e > attn8CUDABar {
				t.Errorf("%v %v: relative L2 %.3g from the CPU reference, at most %g", c, pv, e, attn8CUDABar)
			}
			if again := attn8Run(t, x, gpu, pv); !slices.Equal(again, got) {
				t.Errorf("%v %v: a second run differs", c, pv)
			}
			if (pv == ops.Attn8FP8) == (cc >= 89) {
				if auto := attn8Run(t, x, gpu, ops.Attn8Auto); !slices.Equal(auto, got) {
					t.Errorf("%v: Auto is not %v on compute capability %d.%d", c, pv, major, minor)
				}
			}
		}
	}
	if cc < 89 {
		x, _ := attn8Inputs(t, attn8Cases[0])
		var in [3]*tensor.Tensor
		for i := range x {
			if in[i], err = x[i].To(gpu); err != nil {
				t.Fatal(err)
			}
		}
		out, _ := tensor.Empty(dtype.F32, x[0].Shape().Dims(), gpu)
		ws, _ := ops.NewAttn8Scratch(in[0])
		if err := ops.FlashAttention8SeqMajorInPlace(out, in[0], in[1], in[2], ws, ops.Attn8FP8); err == nil || !strings.Contains(err.Error(), "8.9") {
			t.Errorf("FP8 P·V on %d.%d: error %v, want one naming 8.9", major, minor, err)
		}
	}
}

// attn8CUDABar bounds the GPU's relative L2 distance from the CPU reference:
// the rounded operands agree, so what is left is the order of F32 sums and
// exp2's last bits (with now and then a probability rounding the other way).
const attn8CUDABar = 1e-3

// FlashAttention8 against BF16 flash attention at MiniMax-H3's head dim over
// the tokens of its clips: LIGHT_ATTN8_BENCH=1, LIGHT_ATTN8_SIZES lists
// S:H pairs (default 9750:8, 37750:4, 104000:1; H3 has 56 heads, so a
// block's attention is 56 / H of the time shown). Both read fresh BF16
// q, k, v from F32 copies each time (the 8-bit one rewrites its inputs);
// that cast's time is measured and taken off.
func TestFlashAttention8Bench(t *testing.T) {
	if os.Getenv("LIGHT_ATTN8_BENCH") != "1" {
		t.Skip("set LIGHT_ATTN8_BENCH=1")
	}
	gpu := gpuOrSkip(t)
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	sizes := os.Getenv("LIGHT_ATTN8_SIZES")
	if sizes == "" {
		sizes = "9750:8,37750:4,104000:1"
	}
	for _, sz := range strings.Split(sizes, ",") {
		a, b, _ := strings.Cut(sz, ":")
		S, err1 := strconv.Atoi(a)
		H, err2 := strconv.Atoi(b)
		if err1 != nil || err2 != nil {
			t.Fatalf("LIGHT_ATTN8_SIZES: %q", sz)
		}
		dims := []int{1, S, H, 128}
		rng := rand.New(rand.NewPCG(uint64(S), 1))
		var src, in [3]*tensor.Tensor
		for i := range src {
			d := make([]float32, S*H*128)
			for j := range d {
				d[j] = float32(rng.NormFloat64())
			}
			x, err := tensor.New(d, dims, device.CPU())
			must(err)
			src[i], err = x.To(gpu)
			must(err)
			in[i], err = tensor.Empty(dtype.BF16, dims, gpu)
			must(err)
		}
		out, err := tensor.Empty(dtype.F32, dims, gpu)
		must(err)
		ws, err := ops.NewAttn8Scratch(in[0])
		must(err)
		fresh := func() error {
			for i := range in {
				if err := ops.CastInto(in[i], src[i]); err != nil {
					return err
				}
			}
			return nil
		}
		n := max(1, min(20, int(4e9/(float64(S)*float64(S)*float64(H)))))
		timeIt := func(f func() error) time.Duration {
			must(f())
			must(cudart.DeviceSynchronize())
			t0 := time.Now()
			for range n {
				must(f())
			}
			must(cudart.DeviceSynchronize())
			return time.Since(t0) / time.Duration(n)
		}
		cast := timeIt(fresh)
		bf16 := timeIt(func() error {
			if err := fresh(); err != nil {
				return err
			}
			return ops.FlashAttentionBF16SeqMajorInto(out, in[0], in[1], in[2])
		}) - cast
		line := fmt.Sprintf("S=%d H=%d: bf16 %.2f ms", S, H, ms(bf16))
		for _, pv := range []ops.Attn8PV{ops.Attn8F16, ops.Attn8FP8} {
			if major, minor, _ := device.CUDAComputeCapability(gpu.Ordinal()); pv == ops.Attn8FP8 && major*10+minor < 89 {
				continue
			}
			d := timeIt(func() error {
				if err := fresh(); err != nil {
					return err
				}
				return ops.FlashAttention8SeqMajorInPlace(out, in[0], in[1], in[2], ws, pv)
			}) - cast
			line += fmt.Sprintf(", 8-bit %v %.2f ms (%.2fx)", pv, ms(d), float64(bf16)/float64(d))
		}
		t.Logf("%s; the cast %.2f ms", line, ms(cast))
	}
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1e3 }
