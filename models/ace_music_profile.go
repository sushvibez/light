package models

import (
	"fmt"
	"os"
	"strconv"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
)

// aceGPUTrace brackets the call-th call of a part of ACE Music (counted in
// *count) with the CUDA per-kernel GPU-time trace when LIGHT_PROFILE_GPU is
// set (a number picks the call, anything else the third) and prints the
// top kernels after it; it returns the function to call once the part is
// done. A profiling aid: off by default.
func aceGPUTrace(name string, count *int, dev device.Device) func() {
	v := os.Getenv("LIGHT_PROFILE_GPU")
	if v == "" || !device.IsCUDA(dev) {
		return func() {}
	}
	*count++
	call := 3
	if n, err := strconv.Atoi(v); err == nil && n > 1 {
		call = n
	}
	if *count != call {
		return func() {}
	}
	_ = cudart.DeviceSynchronize()
	t0 := time.Now()
	cudart.StartGPUTrace()
	return func() {
		t, err := cudart.StopGPUTrace()
		if err != nil {
			fmt.Fprintf(os.Stderr, "gpu trace: %v\n", err)
			return
		}
		fmt.Fprintf(os.Stderr, "gpu trace, %s call %d (%.1f ms on the clock):\n%s\n", name, call, time.Since(t0).Seconds()*1e3, cudart.GPUTraceTop(t, 30))
	}
}
