package models

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// A tiny Inkling-2-Mini (scripts/verify/ref_inkling2.py: transformers' own
// Inkling2LoopForCausalLM in float32, 8 layers with 3 global ones, layers
// 2-5 looped 3 times, sliding window 4, relative extent 5) in the release's
// naming and storage (BF16, F32 residual / message queries and router bias;
// routed experts NVFP4, MXFP8 and BF16), loaded back through transformers'
// conversion mapping for the reference.
func ink2Ref(t *testing.T) (ids []int64, prompt int, full, dec []float32) {
	t.Helper()
	raw, err := os.ReadFile("testdata/inkling2-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs          []int64
		Prompt       int
		Full, Decode []float32
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	return ref.IDs, ref.Prompt, ref.Full, ref.Decode
}

func ink2MaxDiff(got, want []float32) float64 {
	md := 0.0
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d != d {
			return math.Inf(1)
		}
		md = math.Max(md, d)
	}
	return md
}

// Every position's logits of the whole sequence (no cache) against
// transformers' full forward.
func TestInkling2TinyMatchesReference(t *testing.T) {
	ids, _, full, _ := ink2Ref(t)
	m, err := LoadInkling2("testdata/inkling2-tiny", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tensor.New(ids, []int{1, len(ids)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Forward(tok)
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](out)
	if len(got) != len(full) {
		t.Fatalf("%d logits, want %d", len(got), len(full))
	}
	md := ink2MaxDiff(got, full)
	t.Logf("full forward: logits max diff %.3g over %d", md, len(got))
	if !(md <= 2e-4) {
		t.Errorf("logits differ by %.3g", md)
	}
}

// The prompt's prefill, then the greedy tokens one at a time through
// Inkling2Cache, against transformers' DynamicCache decode; then the same
// sequence in uneven chunks against Light's own full forward.
func TestInkling2CacheMatchesReference(t *testing.T) {
	ids, prompt, full, dec := ink2Ref(t)
	m, err := LoadInkling2("testdata/inkling2-tiny", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	V := m.Cfg.Unpadded
	run := func(c *Inkling2Cache, a, n int) []float32 {
		tok, err := tensor.New(ids[a:a+n], []int{1, n}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		out, err := m.ForwardWithCache(tok, c)
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](out)
	}
	c := m.NewCache()
	var got []float32
	got = append(got, run(c, 0, prompt)...)
	for s := prompt; s < len(ids); s++ {
		step := run(c, s, 1)
		got = append(got, step...)
		if s+1 < len(ids) { // the reference decoded greedily
			best := 0
			for v := range V {
				if step[v] > step[best] {
					best = v
				}
			}
			if int64(best) != ids[s+1] {
				t.Errorf("step %d: greedy token %d, reference %d", s, best, ids[s+1])
			}
		}
	}
	if c.Pos() != len(ids) {
		t.Fatalf("cache at %d, want %d", c.Pos(), len(ids))
	}
	md := ink2MaxDiff(got, dec)
	t.Logf("cached decode: logits max diff %.3g over %d", md, len(got))
	if !(md <= 2e-4) {
		t.Errorf("cached logits differ by %.3g", md)
	}
	lf := run(nil, 0, len(ids))
	md = ink2MaxDiff(got, lf)
	t.Logf("cached decode vs Light's full forward: max diff %.3g", md)
	if !(md <= 1e-4) {
		t.Errorf("cached logits differ from the full forward by %.3g", md)
	}
	c = m.NewCache()
	got = got[:0]
	for _, ch := range [][2]int{{0, 3}, {3, 2}, {5, 4}, {9, 1}, {10, 2}} {
		got = append(got, run(c, ch[0], ch[1])...)
	}
	md = ink2MaxDiff(got, full)
	t.Logf("chunked decode vs reference full forward: max diff %.3g (vs Light's: %.3g)", md, ink2MaxDiff(got, lf))
	if !(md <= 2e-4) {
		t.Errorf("chunked logits differ by %.3g", md)
	}
}

// The tiny models on CUDA (skipped without it): the text model's full
// forward and cached decode, and the vision tower's features and the
// logits with images, against transformers. The attention-residual softmax
// once ran over a middle axis, which the CUDA kernel rejects.
func TestInkling2TinyCUDAMatchesReference(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	host := func(x *tensor.Tensor, err error) []float32 {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		h, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](h)
	}
	ids, prompt, full, dec := ink2Ref(t)
	m, err := LoadInkling2("testdata/inkling2-tiny", dev)
	if err != nil {
		t.Fatal(err)
	}
	toks := func(a []int64) *tensor.Tensor {
		x, err := tensor.New(a, []int{1, len(a)}, dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	md := ink2MaxDiff(host(m.Forward(toks(ids))), full)
	t.Logf("full forward on CUDA: max diff %.3g", md)
	if !(md <= 2e-4) {
		t.Errorf("full forward on CUDA differs by %.3g", md)
	}
	c := m.NewCache()
	got := host(m.ForwardWithCache(toks(ids[:prompt]), c))
	for s := prompt; s < len(ids); s++ {
		got = append(got, host(m.ForwardWithCache(toks(ids[s:s+1]), c))...)
	}
	md = ink2MaxDiff(got, dec)
	t.Logf("cached decode on CUDA: max diff %.3g", md)
	if !(md <= 2e-4) {
		t.Errorf("cached decode on CUDA differs by %.3g", md)
	}

	raw, err := os.ReadFile("testdata/inkling2-vl-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var vr struct {
		Pixels, Features, Logits []float32
		Grid                     [][2]int
		IDs                      []int64
	}
	if err := json.Unmarshal(raw, &vr); err != nil {
		t.Fatal(err)
	}
	v, err := LoadInkling2Vision("testdata/inkling2-vl-tiny", dev)
	if err != nil {
		t.Fatal(err)
	}
	tile := v.Cfg.Tile()
	pt, err := tensor.New(vr.Pixels, []int{len(vr.Pixels) / (tile * tile * 3), tile, tile, 3}, dev)
	if err != nil {
		t.Fatal(err)
	}
	feats, err := v.Encode(pt, vr.Grid)
	md = ink2MaxDiff(host(feats, err), vr.Features)
	t.Logf("vision features on CUDA: max diff %.3g", md)
	if !(md <= 1e-4) {
		t.Errorf("features on CUDA differ by %.3g", md)
	}
	vm, err := LoadInkling2("testdata/inkling2-vl-tiny", dev)
	if err != nil {
		t.Fatal(err)
	}
	md = ink2MaxDiff(host(vm.ForwardWithImages(toks(vr.IDs), nil, feats, v.Cfg.ImageToken)), vr.Logits)
	t.Logf("logits with images on CUDA: max diff %.3g", md)
	if !(md <= 2e-4) {
		t.Errorf("logits with images on CUDA differ by %.3g", md)
	}
}
