package cli

import (
	"flag"
	"fmt"
	"os"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
)

// nativeFPFlag is -native-fp of the commands that run diffusion transformers.
func nativeFPFlag(fs *flag.FlagSet) *bool {
	return fs.Bool("native-fp", false, "CUDA: multiply FP8 transformer weights on the FP8 tensor cores (RTX 40, Hopper, Blackwell) and NVFP4 ones on the FP4 cores (Blackwell), rounding the activations to the same format, instead of widening the weights to BF16; faster, less exact")
}

// useNativeFP turns native FP8 / NVFP4 compute on for a run on d.
func useNativeFP(on bool, d device.Device) {
	if !on {
		return
	}
	nn.SetNativeFP(true)
	if !device.IsCUDA(d) {
		fmt.Fprintln(os.Stderr, "note: -native-fp is for CUDA; elsewhere it changes the results without the speed")
		return
	}
	if major, minor, err := device.CUDAComputeCapability(d.Ordinal()); err == nil && major < 10 {
		which := "NVFP4 weights are widened to BF16"
		if major*10+minor < 89 {
			which = "FP8 and NVFP4 weights are widened to BF16"
		}
		fmt.Fprintf(os.Stderr, "note: -native-fp: this GPU (compute capability %d.%d) is older than Blackwell: %s\n", major, minor, which)
	}
}
