package models

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestDuplexReal compares Light with the release's code on the real
// RightNowAI/duplex-v0 checkpoints (scripts/verify/ref_duplex.py real):
// DUPLEX_V0_DIR is the release snapshot, DUPLEX_V0_REF the reference's
// output. Per scene: the log-mel and encoder features from the same 16 kHz
// input, the controller teacher-forced on the reference's features, Light's
// own offline run and its frame-by-frame session, every argmax label.
func TestDuplexReal(t *testing.T) {
	dir, refDir := os.Getenv("DUPLEX_V0_DIR"), os.Getenv("DUPLEX_V0_REF")
	if dir == "" || refDir == "" {
		t.Skip("DUPLEX_V0_DIR / DUPLEX_V0_REF not set")
	}
	t0 := time.Now()
	m, err := LoadDuplexV0(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.2fs", time.Since(t0).Seconds())
	scenes, _ := filepath.Glob(filepath.Join(refDir, "*.safetensors"))
	if len(scenes) == 0 {
		t.Fatalf("no scenes under %s", refDir)
	}
	for _, sp := range scenes {
		name := filepath.Base(sp[:len(sp)-len(".safetensors")])
		t.Run(name, func(t *testing.T) {
			ref := dxRef(t, sp)
			caller, own := ref["caller"].Data, ref["own"].Data
			nf := len(caller) / DuplexFrame
			mel, _ := m.Enc.LogMel(caller, nil)
			dxCheck(t, "log-mel", mel, ref["mel_caller"].Data, 1e-5)
			t1 := time.Now()
			fc := m.Enc.Forward(caller)
			fo := m.Enc.Forward(own)
			encS := time.Since(t1).Seconds()
			dxCheck(t, "encoder caller", fc, ref["feat_caller"].Data, 1e-4)
			dxCheck(t, "encoder own", fo, ref["feat_own"].Data, 1e-4)
			t1 = time.Now()
			tf := m.Ctl.Forward(ref["feat_caller"].Data, ref["feat_own"].Data)
			ctlS := time.Since(t1).Seconds()
			want := ref["logits"].Data
			dxCheck(t, "controller (teacher-forced)", tf, want, 1e-4)
			free := m.Ctl.Forward(fc, fo)
			dxCheck(t, "offline logits (Light's own features)", free, want, 1e-4)
			t1 = time.Now()
			st := dxSteps(m, caller, own)
			stepMS := 1000 * time.Since(t1).Seconds() / float64(nf)
			dxCheck(t, "session logits", st, ref["step_logits"].Data, 1e-4)
			for _, c := range []struct {
				what string
				got  []float32
			}{{"offline", free}, {"session", st}} {
				same := 0
				for f := 0; f < nf; f++ {
					if dxArgmax(c.got[4*f:4*f+4]) == dxArgmax(want[4*f:4*f+4]) {
						same++
					}
				}
				t.Logf("%s labels: %d / %d frames equal", c.what, same, nf)
				if same != nf {
					t.Errorf("%s labels: %d of %d frames differ", c.what, nf-same, nf)
				}
			}
			var runs []string
			for _, e := range DuplexTimeline(free) {
				runs = append(runs, e.Label)
			}
			t.Logf("%d frames (%.1f s): offline encoder %.2fs, controller %.2fs; session %.1f ms a frame; label runs %v",
				nf, float64(nf)*0.08, encS, ctlS, stepMS, runs)
		})
	}
}

func dxArgmax(r []float32) int {
	b := 0
	for i := 1; i < len(r); i++ {
		if r[i] > r[b] {
			b = i
		}
	}
	return b
}
