package models

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestStemFissionReal compares a release model with the release's own code
// (scripts/verify/ref_stemfission_real.py): the first chunk stage by stage
// (encoder log-mel and features, each separator's spectral encoder, masks
// and refinement passes, also with the reference's features fed in), then
// the whole excerpt's stems.
//
//	STEMFISSION_DIR=<weights> STEMFISSION_MODEL=v1-Large STEMFISSION_REF=<ref dir> go test ./models -run TestStemFissionReal -v
//
// STEMFISSION_DEVICE=cpu keeps it on the CPU (default: CUDA when present).
func TestStemFissionReal(t *testing.T) {
	dir, model, refDir := os.Getenv("STEMFISSION_DIR"), os.Getenv("STEMFISSION_MODEL"), os.Getenv("STEMFISSION_REF")
	if dir == "" || model == "" || refDir == "" {
		t.Skip("set STEMFISSION_DIR, STEMFISSION_MODEL and STEMFISSION_REF")
	}
	dev := device.CPU()
	if device.CUDAAvailable() && os.Getenv("STEMFISSION_DEVICE") != "cpu" {
		var err error
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	m, err := LoadStemFission(dir, model, nil, "", dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded %s on %v in %.1f s (passes %d, overlap %d)", model, dev, time.Since(t0).Seconds(), m.Passes, m.Overlap)

	// The first chunk, stage by stage.
	chunk := sfSong(t, ref, "chunk0")
	var tr sfChunkTrace
	t0 = time.Now()
	est, err := m.separateChunk(chunk, &tr)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("chunk 0 (%d samples) in %.1f s", len(chunk[0]), time.Since(t0).Seconds())
	sfCheck(t, "c0 mel", tr.enc.mel, sfRef(t, ref, "c0.mel"), 1e-5)
	feat, err := kHost(tr.feat)
	if err != nil {
		t.Fatal(err)
	}
	sfCheck(t, "c0 features", feat, sfRef(t, ref, "c0.features"), 1e-3)
	for i, st := range tr.seps {
		p := fmt.Sprintf("c0.s%d.", i)
		tok, err := kHost(st.tokens[0])
		if err != nil {
			t.Fatal(err)
		}
		sfCheck(t, p+"tokens", tok, sfRef(t, ref, p+"tokens"), 1e-3)
		mk, err := kHost(st.masks[0])
		if err != nil {
			t.Fatal(err)
		}
		sfCheck(t, p+"masks", mk, sfRef(t, ref, p+"masks"), 1e-3)
		for j, ps := range st.passes {
			sfCheck(t, fmt.Sprintf("%spass%d", p, j), stemsFlat(ps), sfRef(t, ref, fmt.Sprintf("%spass%d", p, j)), 1e-3)
		}
	}
	sfCheck(t, "c0 stems", stemsFlat(est), sfRef(t, ref, "c0.est"), 1e-3)

	// Teacher-forced separators: the reference's features in.
	rf := ref["c0.features"]
	feats, err := tensor.New(sfRef(t, ref, "c0.features"), rf.Shape().Dims(), dev)
	if err != nil {
		t.Fatal(err)
	}
	padded := make([][]float32, 2)
	n := len(chunk[0])
	for c, x := range chunk {
		padded[c] = make([]float32, sfChunk)
		copy(padded[c], x)
		if m.Release.ExtendEdges && n > sfChunk/2 {
			for i := n; i < sfChunk; i++ {
				padded[c][i] = x[2*(n-1)-i]
			}
		}
	}
	var forced [][][]float32
	for _, s := range m.seps {
		e, err := s.separate(padded, feats, m.Passes, nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range e {
			for c := range x {
				x[c] = x[c][:n]
			}
			forced = append(forced, x)
		}
	}
	sfCheck(t, "c0 stems (reference features)", stemsFlat(forced), sfRef(t, ref, "c0.est"), 1e-3)

	// The whole excerpt.
	song := sfSong(t, ref, "song")
	rate := int(sfRef(t, ref, "rate")[0])
	t0 = time.Now()
	out, err := m.Separate(song, rate, func(done, total int) { t.Logf("chunk %d / %d", done, total) })
	if err != nil {
		t.Fatal(err)
	}
	el := time.Since(t0).Seconds()
	t.Logf("separated %.1f s of audio in %.1f s", float64(len(song[0]))/float64(rate), el)
	all := sfRef(t, ref, "stems")
	N := len(song[0])
	for k, name := range m.Stems {
		sfCheck(t, "stem "+name, stemsFlat(out[k:k+1]), all[k*2*N:(k+1)*2*N], 1e-3)
	}
	sfCheck(t, "stems", stemsFlat(out), all, 1e-3)
}
