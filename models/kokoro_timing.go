package models

import (
	"fmt"
	"os"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// kStageTimer prints how long each Kokoro stage took to stderr when
// LIGHT_TIMINGS is set (a profiling aid): a stage's mark reads one element
// of a tensor it produced back to the host, so the time is the device's.
type kStageTimer struct {
	on    bool
	t, t0 time.Time
}

func newKStageTimer() *kStageTimer {
	now := time.Now()
	return &kStageTimer{on: os.Getenv("LIGHT_TIMINGS") != "", t: now, t0: now}
}

func (st *kStageTimer) mark(name string, x *tensor.Tensor) {
	if !st.on {
		return
	}
	if x != nil && x.Device().Kind() != device.KindCPU && x.NumElements() > 0 {
		if c, err := contig(x); err == nil {
			if f, err := c.Reshape(c.NumElements()); err == nil {
				if one, err := f.Narrow(0, 0, 1); err == nil {
					_, _ = one.To(device.CPU())
				}
			}
		}
	}
	now := time.Now()
	fmt.Fprintf(os.Stderr, "kokoro %-16s %7.1f ms  (total %.1f ms)\n", name, now.Sub(st.t).Seconds()*1e3, now.Sub(st.t0).Seconds()*1e3)
	st.t = now
}
