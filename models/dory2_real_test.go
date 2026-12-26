package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/chattemplate"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// TestDory2RealMatchesReference checks Nemotron Dory2.0 4B on its real
// weights (nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16; LIGHT_DORY2_DIR is
// the snapshot) against the release's vLLM model code run on the CPU in
// float64 (scripts/verify/ref_dory2_real.py; LIGHT_DORY2_REF names its
// output folder):
//   - the prompt: Light's chat template render and tokenizer against
//     transformers' ids;
//   - the prefill's logits at every position at 1 and 4 loops (relative
//     RMS, top-1);
//   - greedy decoding at 4 loops through Dory2Cache (per-loop KV): each
//     token, and each step's logits while the tokens agree.
//
// The weights load at F32 on the CPU; LIGHT_DORY2_W16=1 keeps them at BF16
// (light run's CPU default), LIGHT_DORY2_CUDA=1 runs on CUDA (BF16 storage).
func TestDory2RealMatchesReference(t *testing.T) {
	refDir, dir := os.Getenv("LIGHT_DORY2_REF"), os.Getenv("LIGHT_DORY2_DIR")
	if refDir == "" || dir == "" {
		t.Skip("LIGHT_DORY2_REF / LIGHT_DORY2_DIR not set (scripts/verify/ref_dory2_real.py)")
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Question   string    `json:"question"`
		Prompt     string    `json:"prompt"`
		IDs        []int64   `json:"ids"`
		Vocab      int       `json:"vocab"`
		Steps      int       `json:"steps"`
		Greedy     []int64   `json:"greedy"`
		Margins    []float64 `json:"margins"`
		GreedyText string    `json:"greedy_text"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}

	// The prompt through Light's chat template and tokenizer.
	tmpl, err := chattemplate.LoadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	text, err := tmpl.Render([]chattemplate.Message{{Role: "user", Content: ref.Question}}, chattemplate.Options{AddGenerationPrompt: true})
	if err != nil {
		t.Fatal(err)
	}
	if text != ref.Prompt {
		t.Errorf("chat template render %q, transformers %q", text, ref.Prompt)
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	ids := tok.Encode(text)
	same := len(ids) == len(ref.IDs)
	for i := 0; same && i < len(ids); i++ {
		same = int64(ids[i]) == ref.IDs[i]
	}
	if !same {
		t.Fatalf("prompt ids %v, transformers %v", ids, ref.IDs)
	}
	t.Logf("prompt: %d ids equal transformers'", len(ids))

	dev := device.CPU()
	w16 := os.Getenv("LIGHT_DORY2_W16") == "1"
	if os.Getenv("LIGHT_DORY2_CUDA") == "1" {
		if !device.CUDAAvailable() {
			t.Skip("no CUDA")
		}
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
		w16 = true
	}
	t0 := time.Now()
	var m *Dory2
	load := func() (err error) { m, err = LoadDory2(dir, dev); return err }
	if w16 {
		err = nn.WithWeightStorage16(dtype.BF16, load)
	} else {
		err = load()
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded on %v (16-bit storage %v) in %.1fs%s", dev, w16, time.Since(t0).Seconds(), dory2Mem())
	defer func() { t.Logf("at the end:%s", dory2Mem()) }()
	V, N := ref.Vocab, len(ref.IDs)
	if m.Cfg.VocabSize != V {
		t.Fatalf("vocab %d, reference %d", m.Cfg.VocabSize, V)
	}
	// Light's F32 against the float64 reference: up to 5.2e-6 relative RMS
	// at 4 loops on the CPU (F32 and BF16 storage alike, the checkpoint
	// being BF16). CUDA's GEMMs round differently; it is held to 2e-3.
	tol := 5e-5
	if device.IsCUDA(dev) {
		tol = 2e-3
	}
	fwd := func(c *Dory2Cache, ids []int64) []float32 {
		x, err := tensor.New(ids, []int{1, len(ids)}, dev)
		if err != nil {
			t.Fatal(err)
		}
		out, err := m.ForwardWithCache(x, c)
		if err != nil {
			t.Fatal(err)
		}
		return ink2Host(t, out)
	}
	prefill := func(K int, c *Dory2Cache) []float32 {
		want := ink2ReadF32(t, filepath.Join(refDir, fmt.Sprintf("prefill_%d.f32", K)), N*V)
		tp := time.Now()
		got := fwd(c, ref.IDs)
		pt := time.Since(tp)
		worst, worstAt, top1, ties := 0.0, 0, 0, 0
		for p := range N {
			g, w := got[p*V:(p+1)*V], want[p*V:(p+1)*V]
			if r := ink2RelRMS(g, w); r > worst {
				worst, worstAt = r, p
			}
			gb, _ := ink2Top2(g)
			wb, wm := ink2Top2(w)
			switch {
			case gb == wb:
				top1++
			case wm < 1e-2:
				ties++
			default:
				t.Errorf("K=%d position %d: top-1 %d, reference %d (margin %.3g)", K, p, gb, wb, wm)
			}
		}
		t.Logf("K=%d prefill %d tokens (%.1fs): relative RMS %.3g overall, worst %.3g at position %d, max diff %.3g; top-1 equal at %d of %d (%d near ties)",
			K, N, pt.Seconds(), ink2RelRMS(got, want), worst, worstAt, ink2RealMaxDiff(got, want), top1, N, ties)
		if !(worst <= tol) {
			t.Errorf("K=%d prefill logits: relative RMS up to %.3g", K, worst)
		}
		return got
	}

	m.Loops = 1
	prefill(1, nil)

	m.Loops, m.LastLoopKV = 4, false
	c := m.NewCache()
	got := prefill(4, c)
	steps := ink2ReadF32(t, filepath.Join(refDir, "steps_4.f32"), (ref.Steps-1)*V)
	last := got[(N-1)*V:]
	var gen []int64
	stepWorst, compared := 0.0, 0
	td := time.Now()
	for j := range ref.Steps {
		b, _ := ink2Top2(last)
		gen = append(gen, int64(b))
		if int64(b) != ref.Greedy[j] {
			t.Errorf("greedy token %d: %d, reference %d (its margin %.3g)", j, b, ref.Greedy[j], ref.Margins[j])
			break
		}
		if j == ref.Steps-1 {
			break
		}
		last = fwd(c, []int64{int64(b)})
		stepWorst = math.Max(stepWorst, ink2RelRMS(last, steps[j*V:(j+1)*V]))
		compared++
	}
	dt := time.Since(td)
	t.Logf("K=4 greedy %d tokens (%.2f tok/s with the cache): %q; decode logits over %d steps: relative RMS up to %.3g",
		len(gen), float64(len(gen)-1)/dt.Seconds(), tok.Decode(int64sTo32(gen)), compared, stepWorst)
	if !(stepWorst <= tol) {
		t.Errorf("decode logits: relative RMS up to %.3g", stepWorst)
	}
}

func int64sTo32(v []int64) []int32 {
	out := make([]int32, len(v))
	for i, x := range v {
		out[i] = int32(x)
	}
	return out
}

// dory2Mem is the process's memory from /proc/self/status (Linux): peak and
// current resident set, and how much of it is file-backed (mapped weights)
// and anonymous (heap).
func dory2Mem() string {
	raw, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return ""
	}
	out := ""
	for _, line := range strings.Split(string(raw), "\n") {
		for _, k := range []string{"VmHWM:", "VmRSS:", "RssAnon:", "RssFile:"} {
			if strings.HasPrefix(line, k) {
				out += " " + strings.Join(strings.Fields(line), " ")
			}
		}
	}
	return out
}
