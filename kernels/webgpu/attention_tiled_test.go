//go:build !nowebgpu

package webgpu_test

import (
	"fmt"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/wgpudev"
	"github.com/sushvibez/light/kernels/webgpu"
	"github.com/sushvibez/light/ops"
)

// TestFlashAttentionTiledShapes checks the tiled attention kernel and the
// row-per-workgroup kernel (LIGHT_WEBGPU_ATTN=old) against the CPU on
// sequence lengths that are not multiples of the 32-row query block or the
// 16-key tile, several heads, head sizes up to the tiled kernel's 64 and
// past it, causal and not.
func TestFlashAttentionTiledShapes(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	cases := []struct{ B, H, S, D int }{
		{1, 1, 1, 4}, {1, 2, 15, 8}, {2, 3, 33, 12}, {1, 2, 70, 64},
		{1, 4, 129, 64}, {2, 1, 47, 60}, {1, 1, 17, 36}, {1, 2, 40, 68},
	}
	for _, kern := range []string{"", "old"} {
		t.Run("kernel "+kern, func(t *testing.T) {
			t.Setenv("LIGHT_WEBGPU_ATTN", kern)
			for ci, c := range cases {
				n := c.B * c.H * c.S * c.D
				q := mustNew(t, randF32(n, uint64(600+ci)), []int{c.B, c.H, c.S, c.D}, cpu)
				k := mustNew(t, randF32(n, uint64(700+ci)), []int{c.B, c.H, c.S, c.D}, cpu)
				v := mustNew(t, randF32(n, uint64(800+ci)), []int{c.B, c.H, c.S, c.D}, cpu)
				for _, causal := range []bool{false, true} {
					want, err := ops.FlashAttention(q, k, v, causal)
					if err != nil {
						t.Fatal(err)
					}
					got, err := ops.FlashAttention(toGPU1(t, q, gpu), toGPU1(t, k, gpu), toGPU1(t, v, gpu), causal)
					if err != nil {
						t.Fatal(err)
					}
					assertClose(t, fmt.Sprintf("flash_attention %+v causal %v", c, causal), toCPUF32(t, want), toCPUF32(t, got), 1e-4)
				}
			}
		})
	}
}

// TestAttentionSplit forces runAttention to split a call into many
// dispatches, each submitted on its own (one per work item), for both
// kernels and for AttnDecode, eagerly and inside a recorded plan, and
// checks the results against the CPU and that the split happened.
func TestAttentionSplit(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	d, err := wgpudev.Get()
	if err != nil {
		t.Fatal(err)
	}
	defer webgpu.SetAttnBudget(1, 1)()
	const B, H, S, D = 1, 3, 70, 32
	n := B * H * S * D
	q := mustNew(t, randF32(n, 901), []int{B, H, S, D}, cpu)
	k := mustNew(t, randF32(n, 902), []int{B, H, S, D}, cpu)
	v := mustNew(t, randF32(n, 903), []int{B, H, S, D}, cpu)
	qg, kg, vg := toGPU1(t, q, gpu), toGPU1(t, k, gpu), toGPU1(t, v, gpu)
	for _, kern := range []string{"", "old"} {
		// Tiled: 3 heads x 3 query blocks; row kernel: 210 rows.
		items := map[string]int{"": B * H * 3, "old": B * H * S}[kern]
		t.Run("kernel "+kern, func(t *testing.T) {
			t.Setenv("LIGHT_WEBGPU_ATTN", kern)
			for _, causal := range []bool{false, true} {
				want, err := ops.FlashAttention(q, k, v, causal)
				if err != nil {
					t.Fatal(err)
				}
				s0, d0, _ := d.Counters()
				got, err := ops.FlashAttention(qg, kg, vg, causal)
				if err != nil {
					t.Fatal(err)
				}
				s1, d1, _ := d.Counters()
				if int(d1-d0) < items || int(s1-s0) < items {
					t.Fatalf("causal %v: %d dispatches, %d submits, want at least %d each", causal, d1-d0, s1-s0, items)
				}
				assertClose(t, fmt.Sprintf("split causal %v", causal), toCPUF32(t, want), toCPUF32(t, got), 1e-4)

				// Recorded: the plan keeps the submission boundaries.
				if err := d.BeginRecord(); err != nil {
					t.Fatal(err)
				}
				y, err := ops.FlashAttention(qg, kg, vg, causal)
				if err != nil {
					d.AbortRecord()
					t.Fatal(err)
				}
				plan, err := d.EndRecord()
				if err != nil {
					t.Fatal(err)
				}
				if st := plan.Stats(); st.Submits < items || st.Dispatches < items {
					t.Fatalf("plan: %d submits, %d dispatches, want at least %d", st.Submits, st.Dispatches, items)
				}
				// Clobber the output, then replay into it.
				if err := d.Clear(y.Storage().WebGPUBuffer().Buf, 0, uint64(4*n)); err != nil {
					t.Fatal(err)
				}
				if err := plan.Run(); err != nil {
					t.Fatal(err)
				}
				syncOK(t, d, "replay")
				assertClose(t, fmt.Sprintf("replayed causal %v", causal), toCPUF32(t, want), toCPUF32(t, y), 1e-4)
				plan.Release()
			}
		})
	}
	t.Run("decode", func(t *testing.T) {
		qd := mustNew(t, randF32(B*H*D, 904), []int{B, H, 1, D}, cpu)
		for _, nk := range []int{1, 69, 70} {
			want, err := ops.AttnDecode(qd, k, v, nk, 0.2)
			if err != nil {
				t.Fatal(err)
			}
			s0, _, _ := d.Counters()
			got, err := ops.AttnDecode(toGPU1(t, qd, gpu), kg, vg, nk, 0.2)
			if err != nil {
				t.Fatal(err)
			}
			if s1, _, _ := d.Counters(); s1-s0 < B*H {
				t.Fatalf("n %d: %d submits, want at least %d", nk, s1-s0, B*H)
			}
			assertClose(t, fmt.Sprintf("attn_decode n %d", nk), toCPUF32(t, want), toCPUF32(t, got), 1e-4)
		}
	})
}
