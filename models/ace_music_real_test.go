package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// ACE Music V1 Flash on the real weights against the release's own code
// (scripts/verify/ref_ace_music_real.py). LIGHT_ACE_MUSIC is the release
// folder, LIGHT_ACE_MUSIC_REF the reference's output folder.
func aceRealSetup(t *testing.T) (release, ref string, dev device.Device) {
	release, ref = os.Getenv("LIGHT_ACE_MUSIC"), os.Getenv("LIGHT_ACE_MUSIC_REF")
	if release == "" || ref == "" {
		t.Skip("set LIGHT_ACE_MUSIC and LIGHT_ACE_MUSIC_REF")
	}
	dev = device.CPU()
	if device.CUDAAvailable() && os.Getenv("LIGHT_ACE_MUSIC_CPU") != "1" {
		var err error
		if dev, err = device.CUDA(0); err != nil {
			t.Fatal(err)
		}
	}
	return release, ref, dev
}

func aceReadF32(t *testing.T, p string) ([]float32, []int) {
	t.Helper()
	x, err := npy.ReadFile(p, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if x.DType() != dtype.F32 {
		t.Fatalf("%s: %v, want float32", p, x.DType())
	}
	return tensor.MustSlice[float32](x), x.Shape().Dims()
}

func aceReadI64(t *testing.T, p string) []int64 {
	t.Helper()
	x, err := npy.ReadFile(p, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[int64](x)
}

// aceRel is the RMS of a − b over the RMS of b, and the largest |a − b|.
func aceRel(a, b []float32) (rel, worst float64) {
	var d2, b2 float64
	for i := range b {
		d := float64(a[i] - b[i])
		d2 += d * d
		b2 += float64(b[i]) * float64(b[i])
		worst = max(worst, math.Abs(d))
	}
	return math.Sqrt(d2 / max(b2, 1e-30)), worst
}

func TestAceMusicRealLM(t *testing.T) {
	release, ref, dev := aceRealSetup(t)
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

	tok, err := tokenizer.Load(filepath.Join(release, "lm", "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Encode(c.Text); len(got) != len(ids) {
		t.Errorf("tokenizer: %d ids, the release %d", len(got), len(ids))
	} else {
		for i := range got {
			if int64(got[i]) != ids[i] {
				t.Errorf("tokenizer: id %d is %d, the release %d", i, got[i], ids[i])
				break
			}
		}
	}

	lm, err := LoadAceMusicLM(filepath.Join(release, "lm"), dev, dtype.F32, 0)
	if err != nil {
		t.Fatal(err)
	}
	// The prompt on the cache, then the last positions one token at a time,
	// as Compose runs it.
	n := len(ids) - c.Positions
	cache := NewKVCache(lm.NumLayers())
	worstRel, agree := 0.0, 0
	for i := 0; i < c.Positions; i++ {
		var got []float32
		if i == 0 {
			got, err = lm.lastLogits(ids[:n+1], cache)
		} else {
			got, err = lm.lastLogits(ids[n+i:n+i+1], cache)
		}
		if err != nil {
			t.Fatal(err)
		}
		w := want[i*V : (i+1)*V]
		rel, worst := aceRel(got[:V], w)
		worstRel = max(worstRel, rel)
		if argmax32(got[:V]) == argmax32(w) {
			agree++
		}
		if i < 3 || i == c.Positions-1 {
			t.Logf("position %d: rel %.2e, max |diff| %.2e", n+i, rel, worst)
		}
	}
	t.Logf("worst rel %.2e; top token equal at %d of %d positions", worstRel, agree, c.Positions)
	if worstRel > 2e-3 || agree < c.Positions {
		t.Errorf("logits: worst rel %.2e (limit 2e-3), top token equal at %d of %d", worstRel, agree, c.Positions)
	}
}

func argmax32(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func TestAceMusicRealDiTAndDecoder(t *testing.T) {
	release, ref, dev := aceRealSetup(t)
	var c struct {
		Condition struct {
			Caption         string  `json:"caption"`
			Lyrics          string  `json:"lyrics"`
			DurationSeconds float64 `json:"duration_seconds"`
			BPM             int     `json:"bpm"`
			TimeSignature   string  `json:"timesignature"`
			KeyScale        string  `json:"keyscale"`
			VocalLanguage   string  `json:"vocal_language"`
		}
		Seed uint64
	}
	raw, err := os.ReadFile(filepath.Join(ref, "dit", "case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	music := aceReadI64(t, filepath.Join(ref, "dit", "music.npy"))
	act := dtype.BF16
	if os.Getenv("LIGHT_ACE_MUSIC_F32") == "1" {
		act = dtype.F32
	}
	dit, err := LoadAceMusicDiT(filepath.Join(release, "dit"), dev, act)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(filepath.Join(release, "dit", "tokenizer", "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	cond := AceMusicCondition{
		Caption: c.Condition.Caption, Lyrics: c.Condition.Lyrics, DurationSeconds: c.Condition.DurationSeconds,
		BPM: itoaACE(c.Condition.BPM), TimeSignature: c.Condition.TimeSignature, KeyScale: c.Condition.KeyScale,
		VocalLanguage: c.Condition.VocalLanguage,
	}
	prompt, lyric, err := dit.EncodeCondition(tok, cond)
	if err != nil {
		t.Fatal(err)
	}
	var latent16 []float32
	for _, steps := range []int{2, 16} {
		want, _ := aceReadF32(t, filepath.Join(ref, "dit", "latent"+itoaACE(steps)+".npy"))
		seed := c.Seed
		got, err := dit.Generate(music, prompt, lyric, AceMusicGenerateOptions{Steps: steps, Seed: &seed, FullContext: true})
		if err != nil {
			t.Fatal(err)
		}
		rel, worst := aceRel(got[:len(want)], want)
		t.Logf("DiT, %d intervals: rel %.2e, max |diff| %.3g", steps, rel, worst)
		if rel > 0.05 {
			t.Errorf("DiT, %d intervals: rel %.2e (limit 5e-2)", steps, rel)
		}
		if steps == 16 {
			latent16 = want
		}
	}
	dit = nil

	dec, err := LoadAceMusicDecoder(filepath.Join(release, "decoder"), dev)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := aceReadF32(t, filepath.Join(ref, "decoder", "pcm.npy"))
	got, err := dec.Decode(latent16, len(music))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("decoder: %d samples, the release %d", len(got), len(want))
	}
	rel, worst := aceRel(got, want)
	t.Logf("decoder: rel %.2e, max |diff| %.3g", rel, worst)
	if rel > 1e-2 {
		t.Errorf("decoder: rel %.2e (limit 1e-2)", rel)
	}
}

func itoaACE(n int) string {
	if n == 0 {
		return ""
	}
	return strconv.Itoa(n)
}
