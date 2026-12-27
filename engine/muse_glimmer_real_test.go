package engine

import (
	"encoding/binary"
	"encoding/json"
	"image"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// Muse Glimmer 1.5 image chat on real weights against
// scripts/verify/ref_muse_glimmer_15_image_real.py (LIGHT_MUSE15_REF names
// its folder; LIGHT_MUSE15_DEVICE=cuda runs on the GPU). The image path in
// F32 on the reference's patches is held to its F32 features; Light's own
// patches to the reference's; the expanded prompt ids to the processor's;
// and the greedy reply (BF16 text model, F32 image path) to transformers'
// generate() in the same setting.
func TestMuseGlimmer15RealImage(t *testing.T) {
	dir := os.Getenv("LIGHT_MUSE15_REF")
	if dir == "" {
		t.Skip("LIGHT_MUSE15_REF not set (ref_muse_glimmer_15_image_real.py output)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Repo     string
		Question string
		Grid     [3]int
		Text     string
		IDs      []int64
		FeatShp  []int `json:"features_shape"`
		Greedy   []int64
		GreedyTx string `json:"greedy_text"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := "cpu"
	if os.Getenv("LIGHT_MUSE15_DEVICE") == "cuda" {
		dev = "gpu"
	}
	m, err := Load(Spec{ID: ref.Repo, Repo: ref.Repo, DType: "bf16", Device: dev})
	if err != nil {
		t.Fatal(err)
	}
	img, err := LoadImage(filepath.Join(dir, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	msgs := []Message{{Role: "user", Content: ref.Question, Images: []image.Image{img}}}
	prompt := m.Prompt(msgs)
	date := regexp.MustCompile(`Current date: [0-9-]+\.`)
	prompt = date.ReplaceAllString(prompt, date.FindString(ref.Text))
	ids := m.Tok.Encode(prompt)
	_, expanded, err := m.multimodal(msgs, ids, models.NewKVCache(m.LM.NumLayers()))
	if err != nil {
		t.Fatal(err)
	}
	want := ref.IDs
	if len(want) > 1 && want[0] == want[1] { // the processor's BOS before the template's
		want = want[1:]
	}
	if !slices.Equal(expanded, want) {
		t.Errorf("expanded prompt: %d ids, transformers %d\n got %v\nwant %v", len(expanded), len(want), expanded, want)
	}

	// Patches and features.
	v := m.muse
	px, grid, err := models.MuseGlimmerImagePatches(img, v.Cfg, 0)
	if err != nil {
		t.Fatal(err)
	}
	refPx := readF32File(t, filepath.Join(dir, "pixels.f32"))
	if grid != ref.Grid {
		t.Fatalf("grid %v, reference %v", grid, ref.Grid)
	}
	if r, w := relMax(px, refPx); w > 2.5/127.5 {
		t.Errorf("patches: rel %.2e, max |diff| %.3g (over two levels)", r, w)
	} else {
		t.Logf("patches: rel %.2e, max |diff| %.3g", r, w)
	}
	pt, err := tensor.New(refPx, []int{len(refPx) / v.Cfg.PatchDim(), v.Cfg.PatchDim()}, m.Dev)
	if err != nil {
		t.Fatal(err)
	}
	f, err := v.Forward(pt, [][3]int{grid})
	if err != nil {
		t.Fatal(err)
	}
	if f, err = f.To(device.CPU()); err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](f)
	r, w := relMax(got, readF32File(t, filepath.Join(dir, "features.f32")))
	t.Logf("features vs the F32 reference: rel %.2e, max |diff| %.3g", r, w)
	if r > 1e-3 {
		t.Errorf("features: rel %.2e (limit 1e-3)", r)
	}
	// The released BF16 image path is itself about 20 % from its F32 run
	// (the late layers amplify rounding), so it is only reported.
	r, _ = relMax(got, readF32File(t, filepath.Join(dir, "features_bf16.f32")))
	t.Logf("features vs the BF16 reference: rel %.2e", r)

	text, st, err := m.Generate(t.Context(), msgs, GenOpts{Temperature: 0, MaxTokens: len(ref.Greedy)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d prompt tokens; reply %q (reference %q)", st.PromptTokens, text, ref.GreedyTx)
	wantIDs := make([]int32, 0, len(ref.Greedy))
	for _, id := range ref.Greedy {
		if m.eos[id] {
			break
		}
		wantIDs = append(wantIDs, int32(id))
	}
	if wantTx := m.Tok.Decode(wantIDs); strings.TrimSpace(text) != strings.TrimSpace(wantTx) {
		t.Errorf("reply %q\n want %q", text, wantTx)
	}
}

func readF32File(t *testing.T, path string) []float32 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func relMax(got, want []float32) (rel, worst float64) {
	if len(got) != len(want) {
		return math.Inf(1), math.Inf(1)
	}
	var num, den float64
	for i := range got {
		d := float64(got[i]) - float64(want[i])
		num += d * d
		den += float64(want[i]) * float64(want[i])
		worst = max(worst, math.Abs(d))
	}
	return math.Sqrt(num / max(den, 1e-30)), worst
}

// Muse Glimmer 1.5 video chat on real weights against
// scripts/verify/ref_muse_glimmer_15_video_real.py (LIGHT_MUSE15_VIDEO_REF
// names its folder; LIGHT_MUSE15_DEVICE=cuda runs on the GPU): Light's own
// patches of the drawn clip against the processor's, the vision path in F32
// on the reference's patches against its F32 features, the expanded prompt
// ids against the processor's, the last prompt position's logits, and the
// greedy reply (BF16 text model, F32 vision path) against transformers'
// generate() in the same setting.
func TestMuseGlimmer15RealVideo(t *testing.T) {
	dir := os.Getenv("LIGHT_MUSE15_VIDEO_REF")
	if dir == "" {
		t.Skip("LIGHT_MUSE15_VIDEO_REF not set (ref_muse_glimmer_15_video_real.py output)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Repo     string
		Question string
		FPS      float64
		Grid     [3]int
		Text     string
		IDs      []int64
		Greedy   []int64
		GreedyTx string `json:"greedy_text"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dev := "cpu"
	if os.Getenv("LIGHT_MUSE15_DEVICE") == "cuda" {
		dev = "gpu"
	}
	m, err := Load(Spec{ID: ref.Repo, Repo: ref.Repo, DType: "bf16", Device: dev})
	if err != nil {
		t.Fatal(err)
	}
	clip := Video{Frames: museClipFrames(t, filepath.Join(dir, "frames.npy")), FPS: ref.FPS}
	msgs := []Message{{Role: "user", Content: ref.Question, Videos: []Video{clip}}}
	prompt := m.Prompt(msgs)
	date := regexp.MustCompile(`Current date: [0-9-]+\.`)
	prompt = date.ReplaceAllString(prompt, date.FindString(ref.Text))
	if prompt != ref.Text {
		t.Errorf("rendered prompt differs\n got %q\nwant %q", prompt, ref.Text)
	}
	ids := m.Tok.Encode(prompt)
	t0 := time.Now()
	mm, expanded, err := m.multimodal(msgs, ids, models.NewKVCache(m.LM.NumLayers()))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("clip sampled, encoded and expanded in %.1f s", time.Since(t0).Seconds())
	want := ref.IDs
	if len(want) > 1 && want[0] == want[1] { // the processor's BOS before the template's
		want = want[1:]
	}
	if !slices.Equal(expanded, want) {
		t.Errorf("expanded prompt: %d ids, transformers %d", len(expanded), len(want))
	}
	t1 := time.Now()
	logits, err := mm(expanded)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("prefill of %d tokens in %.1f s", len(expanded), time.Since(t1).Seconds())
	refLogits := readF32File(t, filepath.Join(dir, "logits.f32"))
	firstLogits := slices.Clone(logits)
	r, w := relMax(logits, refLogits)
	ga, wa := slices.Index(logits, slices.Max(logits)), slices.Index(refLogits, slices.Max(refLogits))
	t.Logf("last-position logits: rel %.2e, max |diff| %.3g, argmax %d (reference %d)", r, w, ga, wa)
	if ga != wa {
		t.Errorf("logits: argmax %d, reference %d", ga, wa)
	}
	// Teacher-forced over the reference's greedy tokens: Light's choice at
	// each step, and its margin (top 1 minus top 2) where it differs.
	agree, near, firstNear := 0, 0, len(ref.Greedy)
	for i, g := range ref.Greedy {
		if i > 0 {
			if logits, err = mm([]int64{ref.Greedy[i-1]}); err != nil {
				t.Fatal(err)
			}
		}
		top := slices.Index(logits, slices.Max(logits))
		if int64(top) == g {
			agree++
			continue
		}
		margin := logits[top] - logits[g]
		t.Logf("teacher-forced step %d: Light %q, reference %q, Light's margin %.3f", i, m.Tok.Decode([]int32{int32(top)}), m.Tok.Decode([]int32{int32(g)}), margin)
		if margin < 0.25 {
			near++
			firstNear = min(firstNear, i)
		} else {
			t.Errorf("teacher-forced step %d differs by %.3f (not a near tie)", i, margin)
		}
	}
	t.Logf("teacher-forced: %d of %d greedy tokens equal, %d near ties (margin under 0.25)", agree, len(ref.Greedy), near)

	// Patches and features.
	v := m.muse
	px, grid, _, err := MuseGlimmerVideoInput(clip, v.Cfg, v.Video)
	if err != nil {
		t.Fatal(err)
	}
	if grid != ref.Grid {
		t.Fatalf("grid %v, reference %v", grid, ref.Grid)
	}
	refPx := readF32File(t, filepath.Join(dir, "pixels.f32"))
	if r, w := relMax(px, refPx); w > 2.5/127.5 {
		t.Errorf("patches: rel %.2e, max |diff| %.3g (over two levels)", r, w)
	} else {
		t.Logf("patches: rel %.2e, max |diff| %.3g", r, w)
	}
	pt, err := tensor.New(refPx, []int{len(refPx) / v.Cfg.PatchDim(), v.Cfg.PatchDim()}, m.Dev)
	if err != nil {
		t.Fatal(err)
	}
	f, err := v.Forward(pt, [][3]int{grid})
	if err != nil {
		t.Fatal(err)
	}
	// The prefill again on the features of the reference's patches: how
	// much of the logits' difference comes from the preprocessing.
	if lm, ok := m.LM.(*models.Gemma3); ok {
		x, err := tensor.New(expanded, []int{1, len(expanded)}, m.Dev)
		if err != nil {
			t.Fatal(err)
		}
		h, err := lm.Embed(x)
		if err != nil {
			t.Fatal(err)
		}
		if h, err = models.ScatterImage(h, expanded, int64(m.Tok.TokenToID(museVideoToken)), f); err != nil {
			t.Fatal(err)
		}
		lg, err := lm.ForwardEmbeds(h, models.NewKVCache(m.LM.NumLayers()), 0)
		if err != nil {
			t.Fatal(err)
		}
		row, err := m.lastLogits(lg, len(expanded))
		if err != nil {
			t.Fatal(err)
		}
		r, w := relMax(row, refLogits)
		r2, _ := relMax(row, firstLogits)
		t.Logf("logits on the reference's patches: rel %.2e, max |diff| %.3g (vs Light's own patches: rel %.2e)", r, w, r2)
	}
	if f, err = f.To(device.CPU()); err != nil {
		t.Fatal(err)
	}
	r, w = relMax(tensor.MustSlice[float32](f), readF32File(t, filepath.Join(dir, "features.f32")))
	t.Logf("features vs the F32 reference: rel %.2e, max |diff| %.3g", r, w)
	if r > 1e-3 {
		t.Errorf("features: rel %.2e (limit 1e-3)", r)
	}

	text, st, err := m.Generate(t.Context(), msgs, GenOpts{Temperature: 0, MaxTokens: len(ref.Greedy)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d prompt tokens, prefill %.0f ms, %.1f tok/s; reply %q (reference %q)", st.PromptTokens, st.PrefillMS, st.TokPerSec, text, ref.GreedyTx)
	wantIDs := make([]int32, 0, len(ref.Greedy))
	for _, id := range ref.Greedy {
		if m.eos[id] {
			break
		}
		wantIDs = append(wantIDs, int32(id))
	}
	wantTx := m.Tok.Decode(wantIDs)
	if strings.TrimSpace(text) == strings.TrimSpace(wantTx) {
		return
	}
	// The free run may leave the reference only at a near tie found above:
	// up to that step it must agree.
	if firstNear >= len(wantIDs) {
		t.Errorf("reply %q\n want %q", text, wantTx)
		return
	}
	if prefix := m.Tok.Decode(wantIDs[:firstNear]); !strings.HasPrefix(text, prefix) {
		t.Errorf("reply %q\n leaves the reference before its near tie at step %d: want the prefix %q", text, firstNear, prefix)
	} else {
		t.Logf("the free run equals the reference for its first %d tokens, then parts at the near tie", firstNear)
	}
}
