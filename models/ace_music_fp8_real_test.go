package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/sushvibez/light/dtype"
)

// TestAceMusicRealLMFP8 runs the release's lm-fp8 folder (FP8 E4M3 weights
// with a scale a row, widened inside each matmul) and lm in BF16 over the
// real check's text on the cache, as TestAceMusicRealLM does, and compares
// both with the release's float32 logits: the relative RMS difference and
// where the top token agrees. LIGHT_ACE_MUSIC must hold lm-fp8 as well.
func TestAceMusicRealLMFP8(t *testing.T) {
	release, ref, dev := aceRealSetup(t)
	if _, err := os.Stat(filepath.Join(release, "lm-fp8", "model.safetensors")); err != nil {
		t.Skip("no lm-fp8 folder in LIGHT_ACE_MUSIC")
	}
	var c struct {
		Text      string
		Positions int
	}
	raw, err := os.ReadFile(filepath.Join(ref, "lm", "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	ids := aceReadI64(t, filepath.Join(ref, "lm", "ids.npy"))
	want, shape := aceReadF32(t, filepath.Join(ref, "lm", "logits.npy"))
	V := shape[1]
	n := len(ids) - c.Positions

	run := func(folder string) [][]float32 {
		lm, err := LoadAceMusicLM(filepath.Join(release, folder), dev, dtype.BF16, 0)
		if err != nil {
			t.Fatal(err)
		}
		cache := NewKVCache(lm.NumLayers())
		var out [][]float32
		start := time.Now()
		for i := 0; i < c.Positions; i++ {
			in := ids[n+i : n+i+1]
			if i == 0 {
				in = ids[:n+1]
			}
			got, err := lm.lastLogits(in, cache)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, got[:V])
		}
		t.Logf("%s: %d positions in %.2f s (eager, the first with the prompt)", folder, c.Positions, time.Since(start).Seconds())
		lm = nil
		runtime.GC()
		return out
	}
	bf16, fp8 := run("lm"), run("lm-fp8")
	type stat struct {
		worst float64
		agree int
	}
	var vsRef16, vsRef8, vs16 stat
	for i := range c.Positions {
		w := want[i*V : (i+1)*V]
		for _, s := range []struct {
			st   *stat
			a, b []float32
		}{{&vsRef16, bf16[i], w}, {&vsRef8, fp8[i], w}, {&vs16, fp8[i], bf16[i]}} {
			rel, _ := aceRel(s.a, s.b)
			s.st.worst = max(s.st.worst, rel)
			if argmax32(s.a) == argmax32(s.b) {
				s.st.agree++
			}
		}
	}
	t.Logf("BF16 against the release's F32: worst rel %.3g, top token equal at %d of %d", vsRef16.worst, vsRef16.agree, c.Positions)
	t.Logf("FP8 against the release's F32: worst rel %.3g, top token equal at %d of %d", vsRef8.worst, vsRef8.agree, c.Positions)
	t.Logf("FP8 against Light's BF16: worst rel %.3g, top token equal at %d of %d", vs16.worst, vs16.agree, c.Positions)
	// A sanity bar for 8-bit weights, not a parity one: FP8 stays a usable
	// model of the same distribution.
	if vsRef8.worst > 0.25 || vsRef8.agree < c.Positions*3/4 {
		t.Errorf("FP8: worst rel %.3g (limit 0.25), top token equal at %d of %d (at least 3/4)", vsRef8.worst, vsRef8.agree, c.Positions)
	}
}
