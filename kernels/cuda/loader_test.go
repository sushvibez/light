//go:build !nocuda && cgo

package cuda

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
)

// Every module has a compute_75 build for Turing GPUs (T4) or is listed as
// needing sm_80; compute capability 8.0 and newer get the compute_80 PTX
// unchanged, and GPUs older than 7.5 a clear error. No GPU needed.
func TestModulePTXByComputeCapability(t *testing.T) {
	all := append([]*lazyModule{}, modules...)
	all = append(all, &lazyModule{name: "step", data: stepPTX})
	sm75Once.Do(loadSM75)
	if sm75Err != nil {
		t.Fatal(sm75Err)
	}
	if len(sm75Only8) == 0 {
		t.Error("sm80_only.txt lists no module; flash_attn_bf16 uses cp.async")
	}
	seen := map[string]bool{}
	for _, lm := range all {
		seen[lm.name] = true
		if tgt := ptxTargetCC(lm.data); tgt > 80 { // attn8_sm89: that GPU or newer only
			for _, cc := range []int{70, 75, 80, 86, 90, 120} {
				b, err := ptxForCC(lm.name, lm.data, cc)
				if cc >= tgt && (err != nil || !bytes.Equal(b, lm.data)) {
					t.Errorf("%s at %d: not its compute_%d PTX (%v)", lm.name, cc, tgt, err)
				}
				if want := fmt.Sprintf("%d.%d", tgt/10, tgt%10); cc < tgt && (err == nil || !strings.Contains(err.Error(), want)) {
					t.Errorf("%s at %d: error %v, want one naming compute capability %s", lm.name, cc, err, want)
				}
			}
			if _, ok := sm75PTX[lm.name]; ok {
				t.Errorf("sm75.zip has %s, built for compute_%d", lm.name, tgt)
			}
			continue
		}
		for _, cc := range []int{80, 86, 90, 120} {
			b, err := ptxForCC(lm.name, lm.data, cc)
			if err != nil || !bytes.Equal(b, lm.data) {
				t.Errorf("%s at %d: not the compute_80 PTX (%v)", lm.name, cc, err)
			}
		}
		b, err := ptxForCC(lm.name, lm.data, 75)
		if why, only8 := sm75Only8[lm.name]; only8 {
			if err == nil || !strings.Contains(err.Error(), "8.0") || !strings.Contains(err.Error(), why) {
				t.Errorf("%s at 7.5: error %v, want one naming compute capability 8.0 and %s", lm.name, err, why)
			}
		} else if err != nil {
			t.Errorf("%s at 7.5: %v", lm.name, err)
		} else if !bytes.Contains(b, []byte("\n.target sm_75")) {
			t.Errorf("%s at 7.5: not compute_75 PTX", lm.name)
		}
		if _, err := ptxForCC(lm.name, lm.data, 70); err == nil || !strings.Contains(err.Error(), "7.5") {
			t.Errorf("%s at 7.0: error %v, want one naming compute capability 7.5", lm.name, err)
		}
	}
	// PTX rebuilt for the GPU itself (LIGHT_PTX_ARCH=compute_75) loads as it is.
	own := sm75PTX["vision"]
	if b, err := ptxForCC("vision", own, 75); err != nil || !bytes.Equal(b, own) {
		t.Errorf("compute_75 PTX at 7.5: not loaded as it is (%v)", err)
	}
	if ptxTargetCC(stepPTX) != 80 {
		t.Errorf("step.ptx targets %d, want 80", ptxTargetCC(stepPTX))
	}
	for name := range sm75PTX {
		if !seen[name] {
			t.Errorf("sm75.zip has %s, which no module loads", name)
		}
	}
	t.Logf("%d modules: %d with a compute_75 build, sm_80 only: %v", len(all), len(sm75PTX), sm75Only8)
}

// A module whose PTX ISA is newer than the driver takes fails with an
// error naming the CUDA version it needs and the one the driver supports.
func TestPTXTooNewNamesDriver(t *testing.T) {
	isa90 := []byte("//\n.version 9.0\n.target sm_75\n")
	if h := ptxDriverHint(isa90, 12040); !strings.Contains(h, "CUDA 13.0 or newer (R580+)") || !strings.Contains(h, "supports CUDA 12.4") {
		t.Errorf("hint for ISA 9.0 on a CUDA 12.4 driver: %q", h)
	}
	if h := ptxDriverHint([]byte(".version 8.8\n"), 0); !strings.Contains(h, "ISA 8.8") || !strings.Contains(h, "an older CUDA") {
		t.Errorf("hint for ISA 8.8, driver unknown: %q", h)
	}
	if _, err := device.CUDA(0); err != nil {
		t.Skip("no CUDA device")
	}
	sm75Once.Do(loadSM75)
	if sm75Err != nil {
		t.Fatal(sm75Err)
	}
	good := sm75PTX["gated"]
	if !bytes.Contains(good, []byte("\n.version 9.0\n")) {
		t.Fatalf("gated compute_75 PTX is not ISA 9.0")
	}
	v, err := cudart.DriverVersion()
	if err != nil {
		t.Fatal(err)
	}
	if v >= 13090 {
		t.Skipf("the driver supports CUDA %d.%d, so it takes ISA 9.9", v/1000, v%1000/10)
	}
	lm := &lazyModule{name: "gated_isa99", data: bytes.Replace(good, []byte("\n.version 9.0\n"), []byte("\n.version 9.9\n"), 1)}
	_, err = lm.load()
	if !errors.Is(err, cudart.ErrPTXTooNew) || !strings.Contains(err.Error(), "CUDA 13.9 or newer") ||
		!strings.Contains(err.Error(), fmt.Sprintf("supports CUDA %d.%d", v/1000, v%1000/10)) {
		t.Errorf("ISA 9.9 on a CUDA %d driver: %v", v, err)
	}
	t.Logf("%v", err)
}

// On a GPU below compute capability 8.0 a kernel of an sm_80-only module
// fails with that module's error (naming Ampere), not another module's.
func TestSM80OnlyKernelsRefuseClearly(t *testing.T) {
	if _, err := device.CUDA(0); err != nil {
		t.Skip("no CUDA device")
	}
	if cc, err := currentCC(); err != nil || cc >= 80 {
		t.Skipf("compute capability %d (want 7.x)", cc)
	}
	for kernel, module := range map[string]string{"flash_attn_bf16_d64": "flash_attn_bf16",
		"flash_attn_hopper_d128": "flash_attn_hopper", "moe_nvfp4_gemv_f32": "nvfp4"} {
		_, err := GetKernel(kernel)
		if err == nil || !strings.Contains(err.Error(), "module "+module+" needs a GPU of compute capability 8.0") {
			t.Errorf("GetKernel(%s): %v", kernel, err)
		}
		t.Logf("%s: %v", kernel, err)
	}
}
