package models

import (
	"encoding/json"
	"os"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// A tiny Dory2.0 (scripts/verify/ref_dory2.py: the release's vLLM model
// file run on the CPU in float64, with its gated delta product kernel's
// arithmetic; 18 layers split 6 + 8 + 4, GDP with 3 Householder steps,
// 6 value heads over 2 key groups, attention 4 / 2 heads) stored in the
// release's naming in BF16. Reference logits for a 12-token sequence at
// loop counts 1-4, cached decodes (7-token prefill, then single tokens) at
// 1 and 3 loops, and a last-loop-KV decode at 3 loops. The reference's own
// float32 run is up to 3.2e-5 from its float64 one (logits up to 6), so
// Light's F32 is held to 5e-5.
type dory2Ref struct {
	IDs                    []int64
	Prompt                 int
	Full, Decode, LastLoop map[string][]float32
}

func loadDory2Ref(t *testing.T) (*Dory2, dory2Ref) {
	t.Helper()
	raw, err := os.ReadFile("testdata/dory2-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref dory2Ref
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	m, err := LoadDory2("testdata/dory2-tiny", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return m, ref
}

func dory2Run(t *testing.T, m *Dory2, c *Dory2Cache, ids []int64) []float32 {
	t.Helper()
	tok, err := tensor.New(ids, []int{1, len(ids)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.ForwardWithCache(tok, c)
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](out)
}

// Every position's logits of one forward over the sequence, at each loop
// count, against the release's code.
func TestDory2TinyMatchesReference(t *testing.T) {
	m, ref := loadDory2Ref(t)
	if m.Loops != 4 {
		t.Fatalf("default loop count %d, want n_recurrent_loops 4", m.Loops)
	}
	for K := 1; K <= 4; K++ {
		m.Loops = K
		got := dory2Run(t, m, nil, ref.IDs)
		want := ref.Full[strconv.Itoa(K)]
		if len(got) != len(want) {
			t.Fatalf("K=%d: %d logits, want %d", K, len(got), len(want))
		}
		md := ink2MaxDiff(got, want)
		t.Logf("K=%d: full forward logits max diff %.3g over %d", K, md, len(got))
		if !(md <= 5e-5) {
			t.Errorf("K=%d: logits differ by %.3g", K, md)
		}
	}
}

// The prompt's prefill, then one token at a time through Dory2Cache (per-loop
// caches, and last-loop KV at 3 loops), against the release's cached decode;
// then uneven chunks against the reference's full forward.
func TestDory2CacheMatchesReference(t *testing.T) {
	m, ref := loadDory2Ref(t)
	decode := func(K int, last bool) []float32 {
		m.Loops, m.LastLoopKV = K, last
		c := m.NewCache()
		got := dory2Run(t, m, c, ref.IDs[:ref.Prompt])
		for s := ref.Prompt; s < len(ref.IDs); s++ {
			got = append(got, dory2Run(t, m, c, ref.IDs[s:s+1])...)
		}
		if c.Pos() != len(ref.IDs) {
			t.Fatalf("cache at %d, want %d", c.Pos(), len(ref.IDs))
		}
		return got
	}
	for _, K := range []int{1, 3} {
		md := ink2MaxDiff(decode(K, false), ref.Decode[strconv.Itoa(K)])
		t.Logf("K=%d: per-loop cached decode logits max diff %.3g", K, md)
		if !(md <= 5e-5) {
			t.Errorf("K=%d: cached logits differ by %.3g", K, md)
		}
	}
	last := decode(3, true)
	md := ink2MaxDiff(last, ref.LastLoop["3"])
	t.Logf("K=3: last-loop KV decode logits max diff %.3g (vs the per-loop full forward: %.3g)", md, ink2MaxDiff(last, ref.Full["3"]))
	if !(md <= 5e-5) {
		t.Errorf("K=3 last-loop: cached logits differ by %.3g", md)
	}
	m.Loops, m.LastLoopKV = 2, false
	c := m.NewCache()
	var got []float32
	for _, ch := range [][2]int{{0, 3}, {3, 2}, {5, 4}, {9, 1}, {10, 2}} {
		got = append(got, dory2Run(t, m, c, ref.IDs[ch[0]:ch[0]+ch[1]])...)
	}
	md = ink2MaxDiff(got, ref.Full["2"])
	t.Logf("K=2: uneven chunks vs the reference full forward: max diff %.3g", md)
	if !(md <= 5e-5) {
		t.Errorf("K=2 chunked: logits differ by %.3g", md)
	}
	m.Loops = 3
	if _, err := m.ForwardWithCache(nil, c); err == nil {
		t.Error("a 2-loop cache was accepted at 3 loops")
	}
}

// Under 16-bit storage (light run's CPU default) the BF16 checkpoint's
// weights serve in place, unconverted; the logits must be the F32 load's.
func TestDory2W16InPlaceMatchesF32(t *testing.T) {
	m, ref := loadDory2Ref(t)
	var w *Dory2
	if err := nn.WithWeightStorage16(dtype.BF16, func() (err error) {
		w, err = LoadDory2("testdata/dory2-tiny", device.CPU())
		return err
	}); err != nil {
		t.Fatal(err)
	}
	if dt := w.LMHead.W.DType(); dt != dtype.BF16 {
		t.Fatalf("lm_head at %v under 16-bit storage", dt)
	}
	if dt := w.Embed.Weight.DType(); dt != dtype.BF16 {
		t.Fatalf("embeddings at %v under 16-bit storage", dt)
	}
	m.Loops, w.Loops = 2, 2
	md := ink2MaxDiff(dory2Run(t, w, nil, ref.IDs), dory2Run(t, m, nil, ref.IDs))
	t.Logf("K=2: 16-bit storage vs F32 logits max diff %.3g", md)
	if !(md <= 1e-5) {
		t.Errorf("16-bit storage logits differ from F32 by %.3g", md)
	}
}
