//go:build !nocuda && cgo

package cuda

import (
	"bytes"
	"strings"
	"testing"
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
