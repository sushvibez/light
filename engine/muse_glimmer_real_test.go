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
