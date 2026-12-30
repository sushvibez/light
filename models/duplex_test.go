package models

import (
	"math"
	"path/filepath"
	"testing"
)

// dxCompare returns the largest absolute difference and the relative RMS
// difference of a against the reference b.
func dxCompare(a, b []float32) (maxAbs, relRMS float64) {
	var num, den float64
	for i := range b {
		d := float64(a[i]) - float64(b[i])
		maxAbs = math.Max(maxAbs, math.Abs(d))
		num += d * d
		den += float64(b[i]) * float64(b[i])
	}
	return maxAbs, math.Sqrt(num / math.Max(den, 1e-30))
}

func dxRef(t *testing.T, path string) dxWeights {
	t.Helper()
	w := dxWeights{}
	if err := readF32Safetensors(path, w); err != nil {
		t.Fatal(err)
	}
	return w
}

func dxCheck(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	ma, rr := dxCompare(got, want)
	t.Logf("%s: max abs %.2e, rel RMS %.2e", what, ma, rr)
	if rr > tol {
		t.Errorf("%s: rel RMS %.2e over %.0e", what, rr, tol)
	}
}

// dxSteps runs a session over whole frames and returns the logits.
func dxSteps(m *DuplexV0, caller, own []float32) []float32 {
	s := m.NewSession()
	var out []float32
	for i := 0; i+DuplexFrame <= len(caller); i += DuplexFrame {
		l := s.Step(caller[i:i+DuplexFrame], own[i:i+DuplexFrame])
		out = append(out, l[:]...)
	}
	return out
}

// TestDuplexTiny compares a tiny random encoder and controller with the
// release's code (scripts/verify/ref_duplex.py tiny): log-mel, encoder
// features, offline logits and the frame-by-frame session, on a clip longer
// than both attention windows.
func TestDuplexTiny(t *testing.T) {
	dir := filepath.Join("testdata", "duplex-tiny")
	m, err := LoadDuplexV0(dir)
	if err != nil {
		t.Fatal(err)
	}
	ref := dxRef(t, filepath.Join(dir, "ref.safetensors"))
	caller, own := ref["caller"].Data, ref["own"].Data
	mel, _ := m.Enc.LogMel(caller, nil)
	dxCheck(t, "log-mel", mel, ref["mel_caller"].Data, 1e-5)
	fc := m.Enc.Forward(caller)
	fo := m.Enc.Forward(own)
	dxCheck(t, "encoder caller", fc, ref["feat_caller"].Data, 1e-5)
	dxCheck(t, "encoder own", fo, ref["feat_own"].Data, 1e-5)
	dxCheck(t, "controller (teacher-forced)", m.Ctl.Forward(ref["feat_caller"].Data, ref["feat_own"].Data), ref["logits"].Data, 1e-5)
	lg, _, _ := m.Logits(caller, own)
	dxCheck(t, "offline logits", lg, ref["logits"].Data, 1e-5)
	dxCheck(t, "session logits", dxSteps(m, caller, own), ref["step_logits"].Data, 1e-5)
}
