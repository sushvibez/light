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

// TestAttentionAdaptiveSplit checks the measured attention split
// (attention_split.go) for both kernels: at the device's real speed, and
// with LIGHT_WEBGPU_ATTN_SLOW=1000 (every measured time taken as 1000 times
// longer, a GPU far slower than any real one), where the budget must settle
// below its small start and the call must run as many short dispatches,
// eagerly and while recording a plan. Results are checked against the CPU
// every time.
func TestAttentionAdaptiveSplit(t *testing.T) {
	gpu := gpuOrSkip(t)
	cpu := device.CPU()
	d, err := wgpudev.Get()
	if err != nil {
		t.Fatal(err)
	}
	webgpu.ResetAttnSplit()
	t.Cleanup(webgpu.ResetAttnSplit)
	// 2.7e8 multiply-adds: above both starting budgets, so the call splits.
	const B, H, S, D = 1, 2, 1024, 64
	n := B * H * S * D
	q := mustNew(t, randF32(n, 911), []int{B, H, S, D}, cpu)
	k := mustNew(t, randF32(n, 912), []int{B, H, S, D}, cpu)
	v := mustNew(t, randF32(n, 913), []int{B, H, S, D}, cpu)
	want, err := ops.FlashAttention(q, k, v, false)
	if err != nil {
		t.Fatal(err)
	}
	wantF := toCPUF32(t, want)
	qg, kg, vg := toGPU1(t, q, gpu), toGPU1(t, k, gpu), toGPU1(t, v, gpu)
	call := func(name string) int {
		t.Helper()
		_, d0, _ := d.Counters()
		got, err := ops.FlashAttention(qg, kg, vg, false)
		if err != nil {
			t.Fatal(err)
		}
		_, d1, _ := d.Counters()
		assertClose(t, name, wantF, toCPUF32(t, got), 1e-4)
		return int(d1 - d0)
	}
	for _, kern := range []string{"", "old"} {
		tiled := kern == ""
		// Work items: query blocks of 32 (tiled) or query rows (old).
		items := map[bool]int{true: B * H * S / 32, false: B * H * S}[tiled]
		t.Run("kernel "+kern, func(t *testing.T) {
			t.Setenv("LIGHT_WEBGPU_ATTN", kern)

			webgpu.ResetAttnSplit()
			if n := call("real speed"); n < 2 {
				t.Fatalf("real speed: %d dispatches, want a split", n)
			}
			b, settled := webgpu.AttnSplitState(tiled)
			t.Logf("real speed: budget %d multiply-adds (start %d), settled %v", b, webgpu.AttnSplitStart(tiled), settled)

			t.Setenv("LIGHT_WEBGPU_ATTN_SLOW", "1000")
			webgpu.ResetAttnSplit()
			n1 := call("forced slow, first call")
			b, settled = webgpu.AttnSplitState(tiled)
			t.Logf("forced slow: budget %d multiply-adds, settled %v, %d dispatches", b, settled, n1)
			if !settled || b >= webgpu.AttnSplitStart(tiled) {
				t.Fatalf("forced slow: budget %d settled %v, want settled below the start %d", b, settled, webgpu.AttnSplitStart(tiled))
			}
			mac := S * D * 2 // per query row
			if tiled {
				mac *= 32
			}
			per := max(1, b/mac)
			wantN := (items + per - 1) / per
			if n2 := call("forced slow, settled"); n2 != wantN {
				t.Fatalf("forced slow, settled: %d dispatches, want %d (%d items of %d per dispatch)", n2, wantN, items, per)
			}

			// Calibrating while a plan is recorded: the plan keeps the sizes.
			webgpu.ResetAttnSplit()
			if err := d.BeginRecord(); err != nil {
				t.Fatal(err)
			}
			y, err := ops.FlashAttention(qg, kg, vg, false)
			if err != nil {
				d.AbortRecord()
				t.Fatal(err)
			}
			plan, err := d.EndRecord()
			if err != nil {
				t.Fatal(err)
			}
			defer plan.Release()
			if st := plan.Stats(); st.Submits < 2 {
				t.Fatalf("plan: %d submits, want a split", st.Submits)
			}
			if err := d.Clear(y.Storage().WebGPUBuffer().Buf, 0, uint64(4*n)); err != nil {
				t.Fatal(err)
			}
			if err := plan.Run(); err != nil {
				t.Fatal(err)
			}
			syncOK(t, d, "replay")
			assertClose(t, fmt.Sprintf("forced slow, replayed (%d submits)", plan.Stats().Submits), wantF, toCPUF32(t, y), 1e-4)
		})
	}
}
