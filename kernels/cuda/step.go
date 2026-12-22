//go:build !nocuda && cgo

package cuda

import (
	"bytes"
	_ "embed"
	"errors"
	"fmt"
	"os"
	"regexp"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/qstep"
)

//go:embed ptx/step.ptx
var stepPTX []byte

// The kernels of the fused decode step have a module of their own outside
// modules: its JIT is paid by the models that use it only.
var step struct {
	mu  sync.Mutex
	mod *lazyModule
	dep bool // the kernels wait for the launch before theirs themselves
	err error
	fns map[string]*cudart.Function
}

func init() { qstep.Launch = launchStep }

// stepDependentOff is LIGHT_STEP_PDL=0: no programmatic dependent launch.
func stepDependentOff() bool { return os.Getenv("LIGHT_STEP_PDL") == "0" }

var ptxTarget = regexp.MustCompile(`(?m)^\.target sm_\d+`)

// dependentStepPTX is the module for compute capability 9.0 and newer, with
// the dependent-launch instructions where the source marks their places.
func dependentStepPTX(ptx []byte) []byte {
	ptx = bytes.ReplaceAll(ptx, []byte("//STEP_WAIT"), []byte("griddepcontrol.wait;"))
	ptx = bytes.ReplaceAll(ptx, []byte("//STEP_NEXT"), []byte("griddepcontrol.launch_dependents;"))
	return ptxTarget.ReplaceAll(ptx, []byte(".target sm_90"))
}

func stepKernel(name string) (*cudart.Function, bool, error) {
	step.mu.Lock()
	defer step.mu.Unlock()
	if fn := step.fns[name]; fn != nil {
		return fn, step.dep, nil
	}
	if step.err != nil {
		return nil, false, step.err
	}
	if step.mod == nil {
		major, _, err := device.CUDAComputeCapability(0)
		if err == nil && major >= 9 && !stepDependentOff() && cudart.DependentLaunchOK() {
			lm := &lazyModule{name: "step (dependent launch)", data: dependentStepPTX(stepPTX)}
			if _, err := lm.load(); err == nil {
				step.mod, step.dep = lm, true
			}
		}
		if step.mod == nil {
			step.mod = &lazyModule{name: "step", data: stepPTX}
		}
		step.fns = map[string]*cudart.Function{}
	}
	mod, err := step.mod.load()
	if err != nil {
		step.err = err
		return nil, false, err
	}
	fn, err := mod.GetFunction(name)
	if err != nil {
		return nil, false, err
	}
	step.fns[name] = fn
	return fn, step.dep, nil
}

func launchStep(name string, grid [3]int, threads, shared int, args ...unsafe.Pointer) error {
	if min(grid[0], grid[1], grid[2]) <= 0 || max(grid[1], grid[2]) > 65535 {
		return fmt.Errorf("cuda %s: grid %v", name, grid)
	}
	if threads%32 != 0 || threads <= 0 {
		return errors.New("cuda " + name + ": threads in warps of 32")
	}
	fn, dep, err := stepKernel(name)
	if err != nil {
		return err
	}
	launch := cudart.LaunchKernel
	if dep {
		launch = cudart.LaunchKernelDependent
	}
	return launch(fn, uint32(grid[0]), uint32(grid[1]), uint32(grid[2]), uint32(threads), 1, 1, uint32(shared), 0, args)
}
