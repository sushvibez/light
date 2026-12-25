package models

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
)

// TestDeFormerReal compares Light with the release on a real checkpoint:
//
//	DEFORMER_CKPT=deformer_paper.pt DEFORMER_REF=<out dir of scripts/verify/ref_deformer_real.py>
//	[DEFORMER_DEVICE=cuda] go test ./models -run TestDeFormerReal -v
//
// The first window stage by stage (STFT, encoder, De-Mix, stems) and the
// whole excerpt's overlap-add, as relative RMS and max |diff|.
func TestDeFormerReal(t *testing.T) {
	ckpt, dir := os.Getenv("DEFORMER_CKPT"), os.Getenv("DEFORMER_REF")
	if ckpt == "" || dir == "" {
		t.Skip("set DEFORMER_CKPT and DEFORMER_REF")
	}
	dev := device.CPU()
	if os.Getenv("DEFORMER_DEVICE") == "cuda" {
		d, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		dev = d
	}
	m, err := LoadDeFormer(ckpt, dev)
	if err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	report := func(name string, got, want []float32) {
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		var num, den float64
		for i := range got {
			d := float64(got[i] - want[i])
			num += d * d
			den += float64(want[i]) * float64(want[i])
		}
		rel := math.Sqrt(num / max(den, 1e-30))
		t.Logf("%s: relative RMS %.3g, max |diff| %.3g", name, rel, maxAbsDiff(got, want))
		if rel > 1e-3 {
			t.Errorf("%s: relative RMS %.3g", name, rel)
		}
	}
	song := deformerHost(t, ref["song"])
	n := len(song) / 2
	seg := m.Cfg.SegmentSamples
	var tr deformerTrace
	t0 := time.Now()
	stems, err := m.separateWindow([][]float32{song[:seg], song[n : n+seg]}, &tr)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("first window (with trace): %.2f s", time.Since(t0).Seconds())
	report("w0.spec", deformerHost(t, tr.spec), deformerHost(t, ref["w0.spec"]))
	report("w0.latent", deformerHost(t, tr.latent), deformerHost(t, ref["w0.latent"]))
	report("w0.slots", deformerHost(t, tr.slots), deformerHost(t, ref["w0.slots"]))
	report("w0.stems", stemsFlat(stems), deformerHost(t, ref["w0.stems"]))
	t0 = time.Now()
	windows := 0
	sep, err := m.SeparateSong([][]float32{song[:n], song[n:]}, 0.5, func(done, total int) { windows = total })
	if err != nil {
		t.Fatal(err)
	}
	el := time.Since(t0).Seconds()
	t.Logf("song: %d windows in %.2f s (%.2f s per window)", windows, el, el/float64(max(windows, 1)))
	want := deformerHost(t, ref["sep"])
	report("sep", stemsFlat(sep), want)
	// Per stem, logged only: a near-silent stem's relative RMS is noise.
	for k, name := range m.Cfg.Sources {
		got, w := stemsFlat(sep[k:k+1]), want[k*2*n:(k+1)*2*n]
		var num, den float64
		for i := range got {
			d := float64(got[i] - w[i])
			num += d * d
			den += float64(w[i]) * float64(w[i])
		}
		t.Logf("  %-12s rms %.3g, relative RMS %.3g, max |diff| %.3g", name, math.Sqrt(den/float64(len(w))), math.Sqrt(num/max(den, 1e-30)), maxAbsDiff(got, w))
	}
}
