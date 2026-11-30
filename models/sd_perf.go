package models

import (
	"fmt"
	"os"
	"time"

	"light/device"
	"light/internal/cudart"
)

// sdStepTrace brackets a denoising step with the per-kernel CUDA GPU-time
// trace when LIGHT_PROFILE_GPU is set (the second step: the first warms
// plans and allocations), printing the top kernels to stderr; it returns
// the function to call once the step is done.
func sdStepTrace(step, first int, dev device.Device) func() {
	if step != first+1 || os.Getenv("LIGHT_PROFILE_GPU") == "" || !device.IsCUDA(dev) {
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
		fmt.Fprintf(os.Stderr, "gpu trace, SD step %d (%.0f ms on the clock):\n%s\n", step, time.Since(t0).Seconds()*1e3, cudart.GPUTraceTop(t, 60))
	}
}
