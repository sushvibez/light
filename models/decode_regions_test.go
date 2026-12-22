package models

import (
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/tensor"
)

// LIGHT_PROFILE_DECODE on CUDA: the profiled eager step and graph replay,
// and the replays after it (of a graph captured again without the events),
// give the logits of decoding without a profile.
func TestDecodeProfileCUDA(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	step, out := profileDecodeStep, regionOut
	defer func() { profileDecodeStep, regionOut = step, out }()
	var report strings.Builder
	regionOut = &report
	ids := tensor.MustSlice[int64](qwen4Ref(t)["bf16.ids"])[:16]
	m := loadQwen4(t, qwen4Tiny, dev, dtype.F32)
	const steps = 8
	decode := func(profile int) ([]int64, [][]float32) {
		profileDecodeStep = func() int { return profile }
		m.eagerSteps = 0
		cache := NewKVCache(m.NumLayers())
		row := lastLogits(t, m, ids, cache, dev)
		toks, rows := []int64{argmaxF32(row)}, [][]float32{row}
		for i := range steps {
			rows = append(rows, lastLogits(t, m, toks[i:i+1], cache, dev))
			toks = append(toks, argmaxF32(rows[i+1]))
		}
		return toks, rows
	}
	toks, rows := decode(0)
	if _, got := decode(3); maxAbsDiff(got[4], rows[4]) > 1e-5 || maxAbsDiff(got[steps], rows[steps]) > 1e-5 {
		t.Errorf("the profiled eager step changes the logits")
	}
	// Six layers: four Gated DeltaNet, two attention, all with MoE.
	checkReport := func(what string) {
		t.Helper()
		r := report.String()
		report.Reset()
		t.Logf("%s", r)
		if !strings.Contains(r, what) {
			t.Errorf("no %q in the report", what)
		}
		counts := map[string]string{}
		for _, line := range strings.Split(r, "\n") {
			if f := strings.Fields(line); len(f) > 1 {
				counts[f[0]] = f[1]
			}
		}
		for part, n := range map[string]string{"deltanet": "4", "attention": "2", "moe": "6", "hyper-connections": "18", "head": "1"} {
			if counts[part] != n {
				t.Errorf("%s: %q times, want %s", part, counts[part], n)
			}
		}
	}
	checkReport("eager step 3, position 18")

	profileDecodeStep = func() int { return 3 }
	cache := NewKVCache(m.NumLayers())
	lastLogits(t, m, ids, cache, dev)
	g, err := NewDecodeGraph(m, cache, dev, len(ids)+steps+1)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if !g.traced {
		t.Fatal("the graph was captured without the region events")
	}
	for i := range steps {
		logits, err := g.Step(toks[i])
		if err != nil {
			t.Fatal(err)
		}
		if d := maxAbsDiff(hostF32s(t, logits), rows[i+1]); d > 1e-4 {
			t.Errorf("graph step %d: logits differ from eager by %g", i+1, d)
		}
		if i == 2 && (g.traced || !g.stale) {
			t.Errorf("step 3 was not profiled")
		}
	}
	if !g.profiled || g.traced || g.stale {
		t.Errorf("after the profile: profiled %v, traced %v, stale %v", g.profiled, g.traced, g.stale)
	}
	checkReport("graph step 3, position 18")
}

func TestFormatRegions(t *testing.T) {
	s := formatRegions("graph step 3", map[string]cudart.RegionTime{
		"moe": {Count: 2, Launches: 8, Micros: 30}, "attention": {Count: 1, Launches: 20, Micros: 60},
		"attention.indexer": {Count: 1, Launches: 9, Micros: 25}, "step": {Count: 1, Launches: 30, Micros: 95},
	})
	for _, want := range []string{"parts 90 µs, 28 launches; whole step 95 µs, 30 launches", "attention", "66.7%", "attention.indexer"} {
		if !strings.Contains(s, want) {
			t.Errorf("no %q in\n%s", want, s)
		}
	}
	if strings.Index(s, "  attention ") > strings.Index(s, "  moe ") {
		t.Errorf("not by time:\n%s", s)
	}
}
