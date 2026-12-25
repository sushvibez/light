package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// bf16ScoresRef is the JSON of scripts/verify/ref_bf16_scores.py.
type bf16ScoresRef struct {
	Transformers string `json:"transformers"`
	Lengths      map[string]struct {
		IDs      []int64   `json:"ids"`
		F32Last  []float32 `json:"f32_last"`
		BF16SDPA float64   `json:"bf16_sdpa"`
		Top1SDPA float64   `json:"top1_sdpa"`
		BF16Eagr float64   `json:"bf16_eager"`
		Top1Eagr float64   `json:"top1_eager"`
	} `json:"lengths"`
}

// TestLlamaBF16ScoresReal measures, for Llama-family checkpoints on CUDA,
// how far a BF16 prefill's logits (every position) are from Light's F32
// forward with the unfused attention's scores in BF16 (LlamaConfig.BF16Scores)
// and in F32 (the default), next to transformers' own BF16 error on the same
// ids (scripts/verify/ref_bf16_scores.py <dir> <ref>/<base dir>.json
// <text>). LIGHT_BF16_SCORES_MODELS lists the snapshot directories
// (os.PathListSeparator), LIGHT_BF16_SCORES_REF the reference folder. Both
// prompts (200 and 900 ids) are under the flash prefill threshold. Bars:
// Light's F32 last logits within 1e-3 of transformers' F32; with F32
// scores, Light's BF16 error at most 1.25 times transformers' (SDPA) and
// not above the BF16-scores error (5 % slack). Also times the 900-id
// prefill both ways.
func TestLlamaBF16ScoresReal(t *testing.T) {
	list := os.Getenv("LIGHT_BF16_SCORES_MODELS")
	refDir := os.Getenv("LIGHT_BF16_SCORES_REF")
	if list == "" || refDir == "" {
		t.Skip("LIGHT_BF16_SCORES_MODELS / LIGHT_BF16_SCORES_REF not set (scripts/verify/ref_bf16_scores.py output)")
	}
	if !device.CUDAAvailable() {
		t.Skip("needs CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	for _, dir := range filepath.SplitList(list) {
		name := filepath.Base(dir)
		t.Run(name, func(t *testing.T) {
			raw, err := os.ReadFile(filepath.Join(refDir, name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			var ref bf16ScoresRef
			if err := json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			bf16ScoresRun(t, dir, &ref, dev)
		})
	}
}

func bf16ScoresRun(t *testing.T, dir string, ref *bf16ScoresRef, dev device.Device) {
	lengths := []string{"200", "900"}
	forward := func(m *Llama, ids []int64, all bool) []float32 {
		t.Helper()
		x, err := tensor.New(ids, []int{1, len(ids)}, dev)
		if err != nil {
			t.Fatal(err)
		}
		lg, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		if !all {
			if lg, err = narrowContig(lg, 1, len(ids)-1, 1); err != nil {
				t.Fatal(err)
			}
		}
		v, err := qwen25OmniHostF32(lg)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	argmaxRows := func(v []float32, V int) []int {
		out := make([]int, len(v)/V)
		for r := range out {
			row, best := v[r*V:(r+1)*V], 0
			for i, x := range row {
				if x > row[best] {
					best = i
				}
			}
			out[r] = best
		}
		return out
	}
	agree := func(a, b []int) float64 {
		n := 0
		for i := range a {
			if a[i] == b[i] {
				n++
			}
		}
		return float64(n) / float64(len(a))
	}
	free := func() {
		runtime.GC()
		runtime.GC()
	}

	// F32 forward: the reference logits, every position.
	t0 := time.Now()
	m, err := LoadCausalLMFromHF(dir, dev, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("F32 loaded in %.1f s (%d layers, head dim %d, %d / %d heads)", time.Since(t0).Seconds(),
		m.Cfg.NumLayers, m.Cfg.HeadDim, m.Cfg.NumHeads, m.Cfg.NumKVHeads)
	want := map[string][]float32{}
	V := 0
	for _, n := range lengths {
		r := ref.Lengths[n]
		want[n] = forward(m, r.IDs, true)
		V = len(want[n]) / len(r.IDs)
		last := want[n][len(want[n])-V:]
		if d := relRMS(last, r.F32Last); !(d <= 1e-3) {
			t.Errorf("T=%s: Light's F32 last logits are %.3g from transformers' F32", n, d)
		} else {
			t.Logf("T=%s: Light's F32 last logits %.3g from transformers' F32", n, d)
		}
	}
	m = nil
	free()

	t0 = time.Now()
	if m, err = LoadCausalLMFromHF(dir, dev, dtype.BF16); err != nil {
		t.Fatal(err)
	}
	t.Logf("BF16 loaded in %.1f s", time.Since(t0).Seconds())
	for _, n := range lengths {
		r := ref.Lengths[n]
		top := argmaxRows(want[n], V)
		errs := map[bool]float64{}
		line := "T=" + n + ":"
		for _, on := range []bool{false, true} {
			m.Cfg.BF16Scores = !on
			got := forward(m, r.IDs, true)
			errs[on] = relRMS(got, want[n])
			label := "BF16 scores"
			if on {
				label = "F32 scores"
			}
			line += " " + label + " " + fmtG(errs[on]) + " (top-1 " + fmtG(agree(argmaxRows(got, V), top)) + ");"
		}
		t.Logf("%s transformers BF16 sdpa %s (top-1 %s), eager %s (top-1 %s)", line,
			fmtG(r.BF16SDPA), fmtG(r.Top1SDPA), fmtG(r.BF16Eagr), fmtG(r.Top1Eagr))
		if errs[true] > 1.25*r.BF16SDPA || errs[true] > 1.05*errs[false] {
			t.Errorf("T=%s: F32 scores %.3g, BF16 scores %.3g, transformers' BF16 %.3g", n, errs[true], errs[false], r.BF16SDPA)
		}
	}

	// The unfused 900-id prefill, timed both ways (best of 3 after a warm-up).
	ids := ref.Lengths["900"].IDs
	var times []string
	for _, on := range []bool{false, true} {
		m.Cfg.BF16Scores = !on
		forward(m, ids, false)
		best := math.Inf(1)
		for range 3 {
			t1 := time.Now()
			forward(m, ids, false)
			best = math.Min(best, time.Since(t1).Seconds())
		}
		times = append(times, fmtG(best*1000)+" ms")
	}
	t.Logf("prefill of %d ids: BF16 scores %s, F32 scores %s", len(ids), times[0], times[1])
	m = nil
	free()
}

func fmtG(x float64) string { return strconv.FormatFloat(x, 'g', 4, 64) }
