package models

import (
	"encoding/json"
	"math"
	"os"
	"sort"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
)

// Qwen4-35B-A3B NVFP4 (RadixArk/Qwen4-35B-A3B-NVFP4, a Model Optimizer
// checkpoint) on real weights against scripts/verify/ref_qwen4_nvfp4.py
// (transformers in BF16 with the same experts and n-gram table widened):
// the prompt's last logits, top-1 and the greedy continuation with a cache.
// LIGHT_QWEN4_NVFP4 names the checkpoint and LIGHT_QWEN4_NVFP4_REF the
// reference JSON; it runs on CUDA (CPU with LIGHT_QWEN4_NVFP4_CPU=1).
func TestQwen4NVFP4MatchesTransformers(t *testing.T) {
	dir, refPath := os.Getenv("LIGHT_QWEN4_NVFP4"), os.Getenv("LIGHT_QWEN4_NVFP4_REF")
	if dir == "" || refPath == "" {
		t.Skip("LIGHT_QWEN4_NVFP4 / LIGHT_QWEN4_NVFP4_REF not set")
	}
	raw, err := os.ReadFile(refPath)
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs        []int64   `json:"ids"`
		LastLogits []float32 `json:"last_logits"`
		Top10      []int     `json:"top10"`
		Greedy     []int64   `json:"greedy"`
		GreedyText string    `json:"greedy_text"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if os.Getenv("LIGHT_QWEN4_NVFP4_CPU") != "1" {
		if !device.CUDAAvailable() {
			t.Skip("no CUDA")
		}
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	m := loadQwen4(t, dir, dev, dtype.BF16)
	fp4 := 0
	for _, b := range m.Blocks {
		if b.MoE != nil && b.MoE.GateUpFP4 != nil {
			fp4++
		}
	}
	t.Logf("%d of %d layers with NVFP4 experts; %.2f GB of them in pinned host memory", fp4, len(m.Blocks), float64(NVFP4HostBytes.Load())/1e9)
	if fp4 != len(m.Blocks) {
		t.Errorf("%d of %d layers have NVFP4 experts", fp4, len(m.Blocks))
	}

	cache := NewKVCache(m.NumLayers())
	logits := qwen4Forward(t, m, ref.IDs, cache, dev)
	V := len(ref.LastLogits)
	last := logits[len(logits)-V:]
	md, mr := 0.0, 0.0
	for i, v := range last {
		md = math.Max(md, math.Abs(float64(v-ref.LastLogits[i])))
		mr = math.Max(mr, math.Abs(float64(ref.LastLogits[i])))
	}
	idx := make([]int, V)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return last[idx[a]] > last[idx[b]] })
	t.Logf("last logits: largest difference %.3g (|ref| up to %.3g); top10 %v, reference %v", md, mr, idx[:10], ref.Top10)
	if idx[0] != ref.Top10[0] {
		t.Errorf("top-1 %d, reference %d", idx[0], ref.Top10[0])
	}
	if md > 0.1*mr { // both BF16, summed in other orders
		t.Errorf("last logits differ by %.3g of %.3g", md, mr)
	}

	// Greedy with the cache: the first tokens must agree; later ones may part
	// at a near tie between BF16 engines.
	got, rows := []int64{int64(idx[0])}, [][]float32{last}
	for len(got) < len(ref.Greedy) {
		l := qwen4Forward(t, m, got[len(got)-1:], cache, dev)
		row := l[len(l)-V:]
		rows = append(rows, row)
		got = append(got, int64(top2(row)[0]))
	}
	same := 0
	for same < len(got) && got[same] == ref.Greedy[same] {
		same++
	}
	t.Logf("greedy: %d of %d tokens as the reference (%q); Light %v", same, len(ref.Greedy), ref.GreedyText, got)
	if same < len(got) {
		// Where they part: the cached step's top two and their margin, and what
		// one forward over the whole prefix (no cache, the reference's way) picks.
		// The same pick as the cached step with a wide margin points at the
		// prompt path (compare layers at F32), the reference's pick at the
		// decode path.
		whole := qwen4Forward(t, m, append(append([]int64{}, ref.IDs...), got[:same]...), NewKVCache(m.NumLayers()), dev)
		a, b := rows[same], whole[len(whole)-V:]
		ta, tb := top2(a), top2(b)
		t.Logf("token %d: cached decode %d (%.3f) over %d (%.3f); one forward over the prefix %d (%.3f) over %d (%.3f); the reference's token %d: %.3f cached, %.3f whole",
			same, ta[0], a[ta[0]], ta[1], a[ta[1]], tb[0], b[tb[0]], tb[1], b[tb[1]], ref.Greedy[same], a[ref.Greedy[same]], b[ref.Greedy[same]])
	}
	if want := min(8, len(ref.Greedy)); same < want {
		t.Errorf("greedy agrees on %d tokens, want at least %d", same, want)
	}
}

// top2 is the indices of the two largest values of row.
func top2(row []float32) [2]int {
	a, b := 0, -1
	for i, v := range row[1:] {
		i++
		switch {
		case v > row[a]:
			a, b = i, a
		case b < 0 || v > row[b]:
			b = i
		}
	}
	return [2]int{a, b}
}
