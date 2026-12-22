package cli

import (
	"github.com/sushvibez/light/internal/testtmp"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestGroundLocateDispatch: cmdGround sends LocateAnything models (by name
// or by config.json model_type) to groundLocate and refuses WeVisOne-only
// flags for them; WeVisOne folders stay on the WeVisOne path.
func TestGroundLocateDispatch(t *testing.T) {
	dir := testtmp.Dir(t)
	la := filepath.Join(dir, "la")
	wv := filepath.Join(dir, "wv")
	for p, mt := range map[string]string{la: "locateanything", wv: "qwen3_vl"} {
		if err := os.MkdirAll(p, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(p, "config.json"), []byte(`{"model_type": "`+mt+`"}`), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for m, want := range map[string]bool{"nvidia/LocateAnything-3B": true, la: true, wv: false, "tencent/WeVisOne-VL-2B": false} {
		if got := isLocateAnything(m); got != want {
			t.Errorf("isLocateAnything(%q) = %v, want %v", m, got, want)
		}
	}
	img := filepath.Join(dir, "missing.png")
	for _, flags := range [][]string{{"-mask-png", "x.png"}, {"-dtype", "bf16"}, {"-ref-boxes", "1,2,3,4"}, {"-no-masks"}} {
		err := cmdGround(append(flags, la, img))
		if err == nil || !strings.Contains(err.Error(), "not for LocateAnything") {
			t.Errorf("%v: err %v, want a refusal", flags, err)
		}
	}
	// The shared and LocateAnything flags parse and reach groundLocate,
	// which stops at the missing image.
	err := cmdGround([]string{"-task", "point", "-query", "cup", "-mode", "fast", "-top-p", "0.8", "-seed", "3", la, img})
	if err == nil || strings.Contains(err.Error(), "not for LocateAnything") || strings.Contains(err.Error(), "flag") {
		t.Errorf("LocateAnything flags: err %v, want the missing image", err)
	}
	if err := cmdGround([]string{"-task", "gui", "-query", "ok button", la, img}); err == nil || strings.Contains(err.Error(), "unknown task") {
		t.Errorf("-task gui: err %v, want the missing image", err)
	}
}
