package models

import (
	"fmt"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// The loop table's rows equal torch's (scripts/verify/ref_torch_randn.py),
// at the release's width and a tiny one, up to the table's last row.
func TestAceLoopTableMatchesTorch(t *testing.T) {
	for _, width := range []int{2048, 32} {
		x, err := npy.ReadFile(fmt.Sprintf("testdata/ace-music-loop/initial_%d.npy", width), device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		r, err := npy.ReadFile(fmt.Sprintf("testdata/ace-music-loop/initial_%d_rows.npy", width), device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		want := tensor.MustSlice[float32](x)
		tab := newAceLoopTable(width)
		worst, bits := 0.0, 0
		for k, row := range tensor.MustSlice[int64](r) {
			got := tab.slice(int(row), 1)
			for i, g := range got {
				w := want[k*width+i]
				if g != w {
					bits++
				}
				worst = max(worst, math.Abs(float64(g-w)))
			}
		}
		t.Logf("width %d: %d of %d values differ, worst %.3g", width, bits, len(want), worst)
		if worst > 1e-6 {
			t.Errorf("width %d: worst difference %.3g", width, worst)
		}
	}
}
