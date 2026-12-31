//go:build !nowebgpu

package webgpu_test

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestGemmAttnBench times transformer-sized matrix multiplies (F32 and BF16
// weights, x (M, K) · Wᵀ with W (N, K) as nn.Linear passes it) and F32
// non-causal attention, natively and in the browser (GOOS=js). Each shape
// is recorded once and replayed: warm-up runs first, then each timed run
// waits for the GPU (Synchronize, which in the browser awaits
// queue.onSubmittedWorkDone) before the clock stops. After the runs a few
// output elements are checked against a host reference, so a lost device
// or a skipped dispatch cannot pass as a fast time.
//
// Attention is one ops.FlashAttention call over all heads: Light splits it
// into dispatches short enough for the Windows GPU watchdog (runAttention).
//
// LIGHT_GEMM_BENCH=1 runs all; any other value is a comma-separated list
// and runs the cases whose name contains one of its items. LIGHT_GEMM_RUNS sets the timed runs (default 20).
func TestGemmAttnBench(t *testing.T) {
	filter := os.Getenv("LIGHT_GEMM_BENCH")
	if filter == "" {
		t.Skip("set LIGHT_GEMM_BENCH=1")
	}
	runs := 20
	if s := os.Getenv("LIGHT_GEMM_RUNS"); s != "" {
		fmt.Sscan(s, &runs)
	}
	gpu := gpuOrSkip(t)
	d, err := wgpudev.Get()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("adapter %q backend %q", d.AdapterName, d.BackendName)
	logAdapter(t)

	// build makes the inputs and returns the op to record and a check of
	// its outputs.
	type bench struct {
		name  string
		flop  float64
		build func() (op func() ([]*tensor.Tensor, error), check func([]*tensor.Tensor) error)
	}
	var cases []bench
	for _, M := range []int{3072, 4096} {
		for _, W := range []int{1024, 1536} {
			for _, kn := range [][2]int{{W, W}, {W, 4 * W}, {4 * W, W}} {
				K, N := kn[0], kn[1]
				for _, wt := range []string{"f32", "bf16"} {
					cases = append(cases, bench{
						name: fmt.Sprintf("matmul %s M%d K%d N%d", wt, M, K, N),
						flop: 2 * float64(M) * float64(N) * float64(K),
						build: func() (func() ([]*tensor.Tensor, error), func([]*tensor.Tensor) error) {
							xh, wh := randF32(M*K, 11), randF32(N*K, 12)
							x := mustNew(t, xh, []int{M, K}, gpu)
							w := mustNew(t, wh, []int{N, K}, gpu)
							var op func() ([]*tensor.Tensor, error)
							if wt == "bf16" {
								w16, err := ops.Cast(w, dtype.BF16)
								if err != nil {
									t.Fatal(err)
								}
								for i, v := range wh {
									wh[i] = dtype.BF16FromF32(v).ToF32()
								}
								op = func() ([]*tensor.Tensor, error) { y, err := ops.MatMulW16(x, w16); return []*tensor.Tensor{y}, err }
							} else {
								wT, err := w.Transpose(0, 1)
								if err != nil {
									t.Fatal(err)
								}
								op = func() ([]*tensor.Tensor, error) { y, err := ops.MatMul(x, wT); return []*tensor.Tensor{y}, err }
							}
							check := func(ys []*tensor.Tensor) error {
								y := toCPUF32(t, ys[0])
								for _, ij := range [][2]int{{0, 0}, {M - 1, N - 1}, {M / 2, N / 3}, {M / 3, N - 7}} {
									i, j := ij[0], ij[1]
									var want, mag float64
									for k := range K {
										p := float64(xh[i*K+k]) * float64(wh[j*K+k])
										want += p
										mag += math.Abs(p)
									}
									if got := float64(y[i*N+j]); math.Abs(got-want) > 1e-4*mag+1e-3 {
										return fmt.Errorf("out[%d,%d] = %g, want %g", i, j, got, want)
									}
								}
								return nil
							}
							return op, check
						},
					})
				}
			}
		}
	}
	// A 1x1 convolution, 1024 channels in and out on a 48x64 picture: the
	// same maths as M3072 K1024 N1024, through the tiled conv kernel.
	{
		const C, H, W = 1024, 48, 64
		cases = append(cases, bench{
			name: fmt.Sprintf("conv1x1 f32 C%d-%d %dx%d", C, C, H, W),
			flop: 2 * float64(H*W) * C * C,
			build: func() (func() ([]*tensor.Tensor, error), func([]*tensor.Tensor) error) {
				xh, wh, bh := randF32(C*H*W, 31), randF32(C*C, 32), randF32(C, 33)
				x := mustNew(t, xh, []int{1, C, H, W}, gpu)
				w := mustNew(t, wh, []int{C, C, 1, 1}, gpu)
				b := mustNew(t, bh, []int{C}, gpu)
				op := func() ([]*tensor.Tensor, error) {
					y, err := ops.Conv2d(x, w, b, [2]int{1, 1}, [2]int{0, 0})
					return []*tensor.Tensor{y}, err
				}
				check := func(ys []*tensor.Tensor) error {
					y := toCPUF32(t, ys[0])
					for _, cp := range [][2]int{{0, 0}, {C - 1, H*W - 1}, {C / 3, H * W / 2}} {
						co, p := cp[0], cp[1]
						want, mag := float64(bh[co]), math.Abs(float64(bh[co]))
						for ci := range C {
							v := float64(xh[ci*H*W+p]) * float64(wh[co*C+ci])
							want += v
							mag += math.Abs(v)
						}
						if got := float64(y[co*H*W+p]); math.Abs(got-want) > 1e-4*mag+1e-3 {
							return fmt.Errorf("out[%d,%d] = %g, want %g", co, p, got, want)
						}
					}
					return nil
				}
				return op, check
			},
		})
	}
	for _, T := range []int{3072, 4096} {
		for _, H := range []int{16, 24} {
			const D = 64
			cases = append(cases, bench{
				name: fmt.Sprintf("attn f32 T%d H%d D%d", T, H, D),
				// QKᵀ and PV, 2·T·T·D each per head, non-causal; softmax
				// and scaling not counted.
				flop: 4 * float64(T) * float64(T) * float64(D) * float64(H),
				build: func() (func() ([]*tensor.Tensor, error), func([]*tensor.Tensor) error) {
					hc := H // one call over all heads
					type chunk struct {
						h          int
						q, k, v    *tensor.Tensor
						qh, kh, vh []float32
					}
					var cs []chunk
					for h0, s := 0, uint64(21); h0 < H; h0, s = h0+hc, s+3 {
						h := min(hc, H-h0)
						c := chunk{h: h, qh: randF32(h*T*D, s), kh: randF32(h*T*D, s+1), vh: randF32(h*T*D, s+2)}
						c.q = mustNew(t, c.qh, []int{1, h, T, D}, gpu)
						c.k = mustNew(t, c.kh, []int{1, h, T, D}, gpu)
						c.v = mustNew(t, c.vh, []int{1, h, T, D}, gpu)
						cs = append(cs, c)
					}
					op := func() ([]*tensor.Tensor, error) {
						var ys []*tensor.Tensor
						for _, c := range cs {
							y, err := ops.FlashAttention(c.q, c.k, c.v, false)
							if err != nil {
								return nil, err
							}
							ys = append(ys, y)
						}
						return ys, nil
					}
					check := func(ys []*tensor.Tensor) error {
						for ci, c := range cs {
							y := toCPUF32(t, ys[ci])
							for _, hi := range [][2]int{{0, 0}, {c.h - 1, T - 1}, {c.h / 2, T / 3}} {
								h, i := hi[0], hi[1]
								base := h * T * D
								s := make([]float64, T)
								mx := math.Inf(-1)
								for j := range T {
									for e := range D {
										s[j] += float64(c.qh[base+i*D+e]) * float64(c.kh[base+j*D+e])
									}
									s[j] /= math.Sqrt(D)
									mx = max(mx, s[j])
								}
								var sum float64
								for j := range s {
									s[j] = math.Exp(s[j] - mx)
									sum += s[j]
								}
								for e := range D {
									var want float64
									for j := range T {
										want += s[j] * float64(c.vh[base+j*D+e])
									}
									want /= sum
									if got := float64(y[base+i*D+e]); math.Abs(got-want) > 1e-3 {
										return fmt.Errorf("chunk %d head %d row %d dim %d = %g, want %g", ci, h, i, e, got, want)
									}
								}
							}
						}
						return nil
					}
					return op, check
				},
			})
		}
	}

	t.Logf("%-32s %10s %10s %10s %10s", "case", "median ms", "min ms", "max ms", "GFLOP/s")
	for _, c := range cases {
		if !benchSelected(filter, c.name) {
			continue
		}
		op, check := c.build()
		if err := d.BeginRecord(); err != nil {
			t.Fatal(err)
		}
		ys, err := op()
		if err != nil {
			d.AbortRecord()
			t.Fatalf("%s: %v", c.name, err)
		}
		plan, err := d.EndRecord()
		if err != nil {
			t.Fatal(err)
		}
		// Warm-up: pipelines compiled, clocks up.
		for range 3 {
			if err := plan.Run(); err != nil {
				t.Fatal(err)
			}
			syncOK(t, d, c.name+" warm-up")
		}
		ms := make([]float64, runs)
		for i := range ms {
			t0 := time.Now()
			if err := plan.Run(); err != nil {
				t.Fatal(err)
			}
			syncOK(t, d, c.name)
			ms[i] = float64(time.Since(t0).Nanoseconds()) / 1e6
		}
		if err := d.Err(); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if err := check(ys); err != nil {
			t.Fatalf("%s: wrong output after the timed runs: %v", c.name, err)
		}
		plan.Release()
		ys = nil
		runtime.GC() // finalizers free the case's buffers (an iGPU shares system RAM)
		slices.Sort(ms)
		med := ms[len(ms)/2]
		if len(ms)%2 == 0 {
			med = (ms[len(ms)/2-1] + ms[len(ms)/2]) / 2
		}
		t.Logf("%-32s %10.2f %10.2f %10.2f %10.0f", c.name, med, ms[0], ms[len(ms)-1], c.flop/med/1e6)
	}
}

// benchSelected reports whether a timing case runs: filter "1" runs all,
// otherwise a comma-separated list of substrings of the case name.
func benchSelected(filter, name string) bool {
	if filter == "1" {
		return true
	}
	for _, f := range strings.Split(filter, ",") {
		if f = strings.TrimSpace(f); f != "" && strings.Contains(name, f) {
			return true
		}
	}
	return false
}

// syncOK waits for the GPU and fails the test if the device was lost:
// Synchronize returns nothing, so a lost device would otherwise time as
// fast and quiet.
func syncOK(t testing.TB, d *wgpudev.Device, what string) {
	t.Helper()
	d.Synchronize()
	if err := d.Err(); err != nil {
		t.Fatalf("%s: %v", what, err)
	}
}
