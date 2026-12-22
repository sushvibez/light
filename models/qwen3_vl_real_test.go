package models

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// qwen3VLRealRef is ref.json of scripts/colab/qwen3vl_check.py.
type qwen3VLRealRef struct {
	Repo     string     `json:"repo"`
	IDs      []int64    `json:"ids"`
	Grid     [][3]int   `json:"grid_thw"`
	PVS      []int      `json:"pixel_values_shape"`
	PVSHA    string     `json:"pixel_values_sha256"`
	Pos      [3][]int64 `json:"position_ids"`
	Delta    int64      `json:"delta"`
	Top5     []int      `json:"top5_ids"`
	Greedy   []int64    `json:"greedy"`
	GreedyTx string     `json:"greedy_text"`
	TextIDs  []int64    `json:"text_ids"`
	TextTop5 []int      `json:"text_top5_ids"`
	TextGen  []int64    `json:"text_greedy"`
	TextTx   string     `json:"text_greedy_text"`
}

// qwen3VLRealSetup reads LIGHT_QWEN3VL_REF (the folder the Colab script
// wrote), LIGHT_QWEN3VL_DEVICE (cpu, the default, or cuda) and
// LIGHT_QWEN3VL_DTYPE (f32, the default, or w16: the decoder's weights kept
// in BF16, which widen exactly to F32, under F32 activations).
func qwen3VLRealSetup(t *testing.T) (string, qwen3VLRealRef, device.Device, dtype.DType) {
	t.Helper()
	dir := os.Getenv("LIGHT_QWEN3VL_REF")
	if dir == "" {
		t.Skip("LIGHT_QWEN3VL_REF not set (scripts/colab/qwen3vl_check.py output)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref qwen3VLRealRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	if os.Getenv("LIGHT_QWEN3VL_DEVICE") == "cuda" {
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	wdt := dtype.F32
	if os.Getenv("LIGHT_QWEN3VL_DTYPE") == "w16" {
		wdt = dtype.BF16
	}
	return dir, ref, dev, wdt
}

// Qwen3-VL-2B-Instruct (real weights) against transformers F32 on a real
// image + question and a text-only prompt: the Go patches against the
// processor's, the vision tower's merged and deepstack features, MRoPE
// positions, the prefill's top-5 and last logits, and the greedy reply with
// each step's logits (Light's own tokens fed back, so a divergence shows as
// a greedy mismatch rather than drifting logits).
func TestQwen3VLRealMatchesTransformers(t *testing.T) {
	dir, ref, dev, wdt := qwen3VLRealSetup(t)
	f, err := os.Open(filepath.Join(dir, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	vis, err := LoadQwen35VisionFromHF(ref.Repo, dev)
	if err != nil {
		t.Fatal(err)
	}
	pv, grid, err := Qwen35ImagePatches(img, vis.ImageConfig())
	if err != nil {
		t.Fatal(err)
	}
	pb := make([]byte, 4*len(pv))
	for i, v := range pv {
		binary.LittleEndian.PutUint32(pb[4*i:], math.Float32bits(v))
	}
	sum := sha256.Sum256(pb)
	wantPV := readF32File(t, filepath.Join(dir, "pixel_values.f32"))
	pvMD := maxAbsDiff32(pv, wantPV)
	t.Logf("patches: grid %v (ref %v), sha256 equal %v, max |Δ| %.3g", grid, ref.Grid[0], hex.EncodeToString(sum[:]) == ref.PVSHA, pvMD)
	if grid != ref.Grid[0] || len(pv) != len(wantPV) || pvMD > 1e-6 {
		t.Fatalf("preprocessing differs")
	}

	x, err := tensor.New(pv, ref.PVS, dev)
	if err != nil {
		t.Fatal(err)
	}
	merged, deep, err := vis.ForwardDeepstack(x, ref.Grid)
	if err != nil {
		t.Fatal(err)
	}
	toCPU := func(v *tensor.Tensor) []float32 {
		c, err := v.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	wantM, wantD := readF32File(t, filepath.Join(dir, "merged.f32")), readF32File(t, filepath.Join(dir, "deepstack.f32"))
	gm := toCPU(merged)
	mdM := maxAbsDiff32(gm, wantM)
	t.Logf("%v: vision merged %v within %.3g (max |ref| %.3g)", dev, merged.Shape(), mdM, maxAbs32(wantM))
	tol := 2e-3 // the ViT's massive activations: F32 summation order alone moves the merged tokens ~1e-3 (Qwen3.5)
	if !device.IsCPU(dev) {
		tol = 2e-2
	}
	if len(gm) != len(wantM) || mdM > tol {
		t.Errorf("%v: merged tokens differ", dev)
	}
	n := len(wantD) / len(deep)
	for i, d := range deep {
		g := toCPU(d)
		w := wantD[i*n : (i+1)*n]
		md := maxAbsDiff32(g, w)
		t.Logf("%v: deepstack %d within %.3g (max |ref| %.3g)", dev, i, md, maxAbs32(w))
		if len(g) != n || md > tol {
			t.Errorf("%v: deepstack %d differs", dev, i)
		}
	}

	lm, err := LoadCausalLMFromHF(ref.Repo, dev, wdt)
	if err != nil {
		t.Fatal(err)
	}
	if !lm.IsQwen3VL() {
		t.Fatalf("not loaded as Qwen3-VL: mrope %v image token %d", lm.Cfg.MRoPESection, lm.Cfg.ImageTokenID)
	}
	pos, delta, err := Qwen35RopeIndex(ref.IDs, lm.Cfg.ImageTokenID, ref.Grid, vis.Cfg.SpatialMergeSize)
	if err != nil {
		t.Fatal(err)
	}
	for s := range 3 {
		if !slices.Equal(pos[s], ref.Pos[s]) {
			t.Fatalf("MRoPE stream %d differs", s)
		}
	}
	if delta != ref.Delta {
		t.Fatalf("delta %d, want %d", delta, ref.Delta)
	}
	ids, err := tensor.New(ref.IDs, []int{1, len(ref.IDs)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	cache := NewKVCache(lm.NumLayers())
	logits, err := lm.ForwardQwen3VL(ids, merged, deep, pos, cache)
	if err != nil {
		t.Fatal(err)
	}
	step := func(tok int64) []float32 {
		p := int64(cache.Len) + delta
		x, err := tensor.New([]int64{tok}, []int{1, 1}, dev)
		if err != nil {
			t.Fatal(err)
		}
		lg, err := lm.ForwardQwen3VL(x, nil, nil, [3][]int64{{p}, {p}, {p}}, cache)
		if err != nil {
			t.Fatal(err)
		}
		return lastLogitsRow(t, lg)
	}
	checkGreedy(t, dev, "image", lastLogitsRow(t, logits), dir, "", ref.Top5, ref.Greedy, ref.GreedyTx, step)

	// Text only: the plain-RoPE path (MRoPE on equal streams).
	tids, err := tensor.New(ref.TextIDs, []int{1, len(ref.TextIDs)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	cache = NewKVCache(lm.NumLayers())
	tl, err := lm.ForwardWithCache(tids, cache)
	if err != nil {
		t.Fatal(err)
	}
	tstep := func(tok int64) []float32 {
		x, err := tensor.New([]int64{tok}, []int{1, 1}, dev)
		if err != nil {
			t.Fatal(err)
		}
		lg, err := lm.ForwardWithCache(x, cache)
		if err != nil {
			t.Fatal(err)
		}
		return lastLogitsRow(t, lg)
	}
	checkGreedy(t, dev, "text", lastLogitsRow(t, tl), dir, "text_", ref.TextTop5, ref.TextGen, ref.TextTx, tstep)
}

// checkGreedy compares a prefill's last row with <prefix>last_logits.f32
// (top-5 order and max |Δ|), then decodes len(want) greedy tokens through
// step, comparing each step's logits with <prefix>step_logits.f32.
func checkGreedy(t *testing.T, dev device.Device, name string, last []float32, dir, prefix string, top []int, want []int64, wantTx string, step func(int64) []float32) {
	t.Helper()
	refLast := readF32File(t, filepath.Join(dir, prefix+"last_logits.f32"))
	got5 := top5(last)
	md := maxAbsDiff32(last, refLast)
	md5 := 0.0
	for _, id := range top {
		md5 = math.Max(md5, math.Abs(float64(last[id]-refLast[id])))
	}
	t.Logf("%v %s: prefill top-5 %v (ref %v), top-5 logits within %.3g, all %d within %.3g", dev, name, got5, top, md5, len(last), md)
	if got5[0] != top[0] {
		t.Errorf("%v %s: prefill argmax differs", dev, name)
	} else if !slices.Equal(got5, top) {
		t.Logf("%v %s: top-5 order differs after the first", dev, name)
	}
	steps := readF32File(t, filepath.Join(dir, prefix+"step_logits.f32"))
	V := len(last)
	var gen []int64
	next := int64(got5[0])
	smd := 0.0
	for i := range want {
		gen = append(gen, next)
		if i+1 == len(want) {
			break
		}
		row := step(next)
		if (i+1)*V <= len(steps) {
			smd = math.Max(smd, maxAbsDiff32(row, steps[i*V:(i+1)*V]))
		}
		next = int64(top5(row)[0])
	}
	agree := 0
	for agree < len(gen) && agree < len(want) && gen[agree] == want[agree] {
		agree++
	}
	t.Logf("%v %s: greedy %d/%d agree, step logits within %.3g\n  light %v\n  ref   %v (%q)", dev, name, agree, len(want), smd, gen, want, wantTx)
	if agree != len(want) {
		t.Errorf("%v %s: greedy reply differs", dev, name)
	}
}

func maxAbsDiff32(a, b []float32) float64 {
	md := 0.0
	for i := range min(len(a), len(b)) {
		md = math.Max(md, math.Abs(float64(a[i]-b[i])))
	}
	return md
}

func maxAbs32(a []float32) float64 {
	m := 0.0
	for _, v := range a {
		m = math.Max(m, math.Abs(float64(v)))
	}
	return m
}
