package diffusion

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Released Jeveration against upstream's JeverationPipeline at F32
// (scripts/colab/jeveration_check.py writes <dir>/jeveration.ref.safetensors
// and jeveration.ref.json). Two runs from the shared Hugging Face cache:
// upstream's random state + t injected (prompt ids, code logits: max |Δ|,
// top-1 agreement per position), then upstream's sampled codes injected
// (CLIP ids and text guidance, decoded pixels). Runs when
// LIGHT_JEVERATION_REF names that folder; LIGHT_JEVERATION_DEVICE = cpu
// (default) | cuda | webgpu, LIGHT_JEVERATION_STORAGE16=1 for F16 weights.
// Writes <dir>/light_<device>_<f32|f16>.json and .png (upstream's codes).
func TestJeverationRealMatchesUpstream(t *testing.T) {
	dir := os.Getenv("LIGHT_JEVERATION_REF")
	if dir == "" {
		t.Skip("LIGHT_JEVERATION_REF not set")
	}
	var meta struct {
		Prompt string  `json:"prompt"`
		Seed   uint64  `json:"seed"`
		T      float32 `json:"t"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "jeveration.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "jeveration.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	devName := os.Getenv("LIGHT_JEVERATION_DEVICE")
	var dev device.Device
	switch devName {
	case "", "cpu":
		devName, dev = "cpu", device.CPU()
	case "cuda":
		dev, err = device.CUDA(0)
	case "webgpu":
		dev, err = device.WebGPU(0)
	default:
		t.Fatalf("LIGHT_JEVERATION_DEVICE=%q", devName)
	}
	if err != nil {
		t.Fatal(err)
	}
	half := os.Getenv("LIGHT_JEVERATION_STORAGE16") == "1"
	tag := devName + map[bool]string{false: "_f32", true: "_f16"}[half]
	ints := func(n string) []int64 {
		v := ref[n]
		if v == nil {
			t.Fatalf("reference has no %s", n)
		}
		return tensor.MustSlice[int64](v)
	}
	floats := func(n string) []float32 { return tensor.MustSlice[float32](ref[n]) }
	diff := func(got, want []float32) (mx, mean float64) {
		if len(got) != len(want) {
			t.Fatalf("length %d, want %d", len(got), len(want))
		}
		for i := range want {
			d := math.Abs(float64(got[i] - want[i]))
			mx, mean = max(mx, d), mean+d
		}
		return mx, mean / float64(len(want))
	}
	summary := map[string]any{"device": devName, "storage16": half, "prompt": meta.Prompt}

	// 1. Upstream's random state: the code logits.
	o := JeverationOptions{Device: dev, Storage16: half, State: floats("state"), T: meta.T,
		Progress: func(s string) { t.Logf("%s: %s", tag, s) }}
	t0 := time.Now()
	res, err := GenerateJeveration(context.Background(), o, meta.Prompt, meta.Seed)
	if err != nil {
		t.Fatal(err)
	}
	total := time.Since(t0)
	if want := ints("prompt_ids"); !slices.Equal(res.PromptIDs, want) {
		t.Errorf("prompt ids %v, want %v", res.PromptIDs, want)
	}
	want := floats("logits")
	lmax, lmean := diff(res.Logits, want)
	k := len(want) / len(res.Codes)
	agree, scale := 0, 0.0
	for i := range res.Codes {
		g, w := res.Logits[i*k:(i+1)*k], want[i*k:(i+1)*k]
		if argmax(g) == argmax(w) {
			agree++
		}
		for _, v := range w {
			scale = max(scale, math.Abs(float64(v)))
		}
	}
	summary["logits_max_abs"], summary["logits_mean_abs"], summary["logits_ref_max_abs"] = lmax, lmean, scale
	summary["top1_agree"], summary["positions"] = agree, len(res.Codes)
	summary["full"] = jevTimings(res.Timings, total)
	t.Logf("%s: logits max|Δ| %.4g mean|Δ| %.4g (|ref| ≤ %.1f), top-1 agreement %d/%d; timings %v",
		tag, lmax, lmean, scale, agree, len(res.Codes), summary["full"])

	// 2. Upstream's codes: CLIP guidance and pixels.
	codes64 := ints("codes")
	o.State, o.Codes = nil, make([]int, len(codes64))
	for i, c := range codes64 {
		o.Codes[i] = int(c)
	}
	t0 = time.Now()
	res, err = GenerateJeveration(context.Background(), o, meta.Prompt, meta.Seed)
	if err != nil {
		t.Fatal(err)
	}
	total = time.Since(t0)
	if want := ints("clip_ids"); !slices.Equal(res.CLIPIDs, want) {
		t.Errorf("CLIP ids %v, want %v", res.CLIPIDs, want)
	}
	tmax, tmean := diff(res.TextGuidance, floats("text_guidance"))
	px, err := res.Image.Pixels.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	pmax, pmean := diff(tensor.MustSlice[float32](px), floats("pixels"))
	// 8-bit levels after upstream's clamp + round.
	gotU8, wantU8 := jevU8(tensor.MustSlice[float32](px)), jevU8(floats("pixels"))
	u8max, u8mean := 0, 0.0
	for i := range gotU8 {
		d := max(gotU8[i]-wantU8[i], wantU8[i]-gotU8[i])
		u8max, u8mean = max(u8max, d), u8mean+float64(d)
	}
	u8mean /= float64(len(gotU8))
	summary["text_max_abs"], summary["text_mean_abs"] = tmax, tmean
	summary["pixels_max_abs"], summary["pixels_mean_abs"] = pmax, pmean
	summary["u8_max"], summary["u8_mean"] = u8max, u8mean
	summary["decode_only"] = jevTimings(res.Timings, total)
	t.Logf("%s: text guidance max|Δ| %.3g mean %.3g; pixels max|Δ| %.3g mean %.3g; 8-bit max %d mean %.3f; timings %v",
		tag, tmax, tmean, pmax, pmean, u8max, u8mean, summary["decode_only"])
	if err = res.Image.SavePNG(filepath.Join(dir, "light_"+tag+".png")); err != nil {
		t.Fatal(err)
	}
	js, _ := json.MarshalIndent(summary, "", "  ")
	if err = os.WriteFile(filepath.Join(dir, "light_"+tag+".json"), append(js, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}

	// F32 weights must reproduce upstream's decisions; F16 storage is looser.
	minAgree, maxPixel := 0.95, 1e-3
	if half {
		minAgree, maxPixel = 0.8, 1e-2
	}
	if float64(agree) < minAgree*float64(len(res.Codes)) {
		t.Errorf("top-1 agreement %d/%d below %.0f%%", agree, len(res.Codes), 100*minAgree)
	}
	if pmean > maxPixel {
		t.Errorf("mean pixel |Δ| %.3g above %.g", pmean, maxPixel)
	}
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func jevU8(v []float32) []int {
	out := make([]int, len(v))
	for i, x := range v {
		out[i] = int(math.Round(float64(min(max(x, 0), 1)) * 255))
	}
	return out
}

func jevTimings(tm JeverationTimings, total time.Duration) map[string]string {
	f := func(d time.Duration) string { return fmt.Sprintf("%.2fs", d.Seconds()) }
	return map[string]string{"generator_load": f(tm.GeneratorLoad), "decision": f(tm.Decision),
		"decoder_load": f(tm.DecoderLoad), "decode": f(tm.Decode), "total": f(total)}
}
