package diffusion

import (
	"encoding/json"
	"fmt"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// NextStep on real weights against the release's own code (scripts/
// verify/ref_nextstep_real.py <release> <out> [<image>]), BF16 on CUDA as
// the release runs, each stage judged against the F32 yardstick next to
// the release's own BF16 error: the VAE (Light decodes and encodes in F32),
// the head on the release's conditions with the release's noise (every
// token), the decoder teacher-forced on the release's tokens (prefill and
// every 64th position), then Light's own run from the release's noise
// (reported: an autoregressive run drifts once rounding picks other
// tokens). LIGHT_NEXTSTEP_REF names <out>, LIGHT_NEXTSTEP_REPO the release
// folder; writes <out>/light.png.
func TestNextStepRealMatchesRelease(t *testing.T) {
	dir, repo := os.Getenv("LIGHT_NEXTSTEP_REF"), os.Getenv("LIGHT_NEXTSTEP_REPO")
	if dir == "" || repo == "" {
		t.Skip("LIGHT_NEXTSTEP_REF / LIGHT_NEXTSTEP_REPO not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var S struct {
		Release, Prompt, Negative, Schedule string
		Positive                            *string
		CFG                                 float64 `json:"cfg"`
		CFGImg                              float64 `json:"cfg_img"`
		Norm                                bool
		Steps                               int
		Shift                               float64
		HW                                  [2]int `json:"hw"`
		Tokens, Rows                        int
		GenS                                float64 `json:"gen_s"`
	}
	if err := json.Unmarshal(raw, &S); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f32 := func(k string) []float32 {
		x := ref[k]
		if x == nil {
			t.Fatalf("no reference %q", k)
		}
		return tensor.MustSlice[float32](x)
	}
	rel := func(got, want []float32) float64 {
		if len(got) != len(want) {
			t.Fatalf("%d values, want %d", len(got), len(want))
		}
		var d, s float64
		for i, w := range want {
			e := float64(got[i] - w)
			d += e * e
			s += float64(w) * float64(w)
		}
		return math.Sqrt(d / s)
	}
	judge := func(stage string, own, theirs float64, slack float64) {
		t.Logf("%s: %.4g from F32 (the release's BF16: %.4g)", stage, own, theirs)
		if !(own <= 2*theirs+slack) {
			t.Errorf("%s: %.4g from F32, over twice the release's BF16 error %.4g", stage, own, theirs)
		}
	}
	dev, wdt := device.Device(device.CPU()), dtype.F32 // LIGHT_NEXTSTEP_CPU: a smoke test on tiny weights
	if os.Getenv("LIGHT_NEXTSTEP_CPU") == "" {
		if dev, err = device.CUDA(0); err != nil {
			t.Skip("needs CUDA")
		}
		wdt = dtype.BF16
	}
	start := time.Now()
	p, err := LoadNextStep(repo, dev, wdt)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.0f s", time.Since(start).Seconds())
	p.Edit = S.Release == "edit"
	n, G, Z := S.Tokens, S.Rows, p.AR.Cfg.TokenDim()

	// VAE.
	lat, err := ref["latent"].To(dev)
	if err != nil {
		t.Fatal(err)
	}
	px, err := p.VAE.Decode(lat)
	if err != nil {
		t.Fatal(err)
	}
	pv, err := nextstepHost(px)
	if err != nil {
		t.Fatal(err)
	}
	judge("VAE decode", rel(pv, f32("image32")), rel(f32("image"), f32("image32")), 1e-4)
	var refTok []float32
	if p.Edit {
		x, err := ref["pixels"].To(dev)
		if err != nil {
			t.Fatal(err)
		}
		z, err := p.VAE.Encode(x)
		if err != nil {
			t.Fatal(err)
		}
		zv, err := nextstepHost(z)
		if err != nil {
			t.Fatal(err)
		}
		judge("VAE encode", rel(zv, f32("ref32")), rel(f32("reflat"), f32("ref32")), 1e-4)
		rl := ref["reflat"]
		refTok = models.NextStepPatchify(f32("reflat"), rl.Dim(1), rl.Dim(2), rl.Dim(3), p.AR.Cfg.LatentPatch)
	}

	// Head: every token from the release's conditions and noise.
	cond, noise, cfgs := f32("cond"), f32("noise"), f32("cfgs")
	D := len(cond) / (n * G)
	per := len(noise) / n
	tok := make([]float32, 0, n*Z)
	start = time.Now()
	for i := range n {
		c, err := tensor.New(cond[i*G*D:(i+1)*G*D], []int{G, D}, dev)
		if err != nil {
			t.Fatal(err)
		}
		q := noise[i*per : (i+1)*per]
		y, err := p.AR.Head.Sample(c, models.NextStepGuidance{Text: cfgs[2*i], Image: cfgs[2*i+1]}, S.Steps, float32(S.Shift), func(k int) []float32 {
			v := q[:k]
			q = q[k:]
			return v
		})
		if err != nil {
			t.Fatal(err)
		}
		tok = append(tok, y...)
	}
	t.Logf("head: %d tokens in %.1f s", n, time.Since(start).Seconds())
	judge("head (all tokens)", rel(tok, f32("tok32")), rel(f32("tok"), f32("tok32")), 1e-3)

	// Decoder teacher-forced on the release's fed-back tokens; conditions
	// at the prefill's end and every 64th token.
	feed := f32("feed")
	c32, c32r := f32("cond32"), f32("cond32r")
	var own, theirs, theirsR, ownR []float32
	start = time.Now()
	for g := range G {
		ids := tensor.MustSlice[int64](ref[fmt.Sprintf("ids%d", g)])
		var toks []float32
		if slices.Contains(ids, p.AR.Cfg.ImagePlaceholder) {
			toks = refTok
		}
		h, err := p.AR.Embed(ids, toks)
		if err != nil {
			t.Fatal(err)
		}
		cache := models.NewKVCache(p.AR.LM.NumLayers())
		at := 0
		for {
			st, err := p.AR.Run(h, cache)
			if err != nil {
				t.Fatal(err)
			}
			v, err := nextstepHost(st)
			if err != nil {
				t.Fatal(err)
			}
			o := (at*G + g) * D
			own = append(own, v...)
			theirs = append(theirs, cond[o:o+D]...)
			ownR = append(ownR, c32[o:o+D]...)
			theirsR = append(theirsR, c32r[o:o+D]...)
			if at == n-1 {
				break
			}
			next := min(at+64, n-1)
			if h, err = p.AR.Project(feed[at*Z : next*Z]); err != nil {
				t.Fatal(err)
			}
			at = next
		}
		cache.Reset()
	}
	t.Logf("decoder teacher-forced in %.1f s", time.Since(start).Seconds())
	judge("decoder conditions", rel(own, ownR), rel(theirs, ownR), 1e-3)
	t.Logf("  against the F32 pass with the release's BF16-rounded RoPE frequencies: Light %.4g, release %.4g", rel(own, theirsR), rel(theirs, theirsR))

	// Light's own run from the release's noise.
	q := noise
	neg, norm := S.Negative, S.Norm
	o := NextStepOptions{Prompt: S.Prompt, Negative: &neg, Norm: &norm, Width: S.HW[1], Height: S.HW[0], Steps: S.Steps,
		Guidance: S.CFG, ImageGuidance: S.CFGImg, Linear: S.Schedule == "linear", Shift: S.Shift,
		Noise: func(k int) []float32 { v := q[:k]; q = q[k:]; return v }}
	if S.Positive != nil {
		o.Positive = *S.Positive
	}
	if p.Edit {
		f, err := os.Open(filepath.Join(dir, "refimg.png"))
		if err != nil {
			t.Fatal(err)
		}
		if o.Ref, err = png.Decode(f); err != nil {
			t.Fatal(err)
		}
		f.Close()
	}
	o.OnPrompt = func(rows [][]int64) {
		for g, ids := range rows {
			if want := tensor.MustSlice[int64](ref[fmt.Sprintf("ids%d", g)]); !slices.Equal(ids, want) {
				t.Errorf("row %d: %d ids differ from the release's %d", g, len(ids), len(want))
			}
		}
		if len(rows) != G {
			t.Errorf("%d rows, the release %d", len(rows), G)
		}
	}
	rtok := f32("tok")
	first := -1
	o.OnHead = func(i int, _, y []float32) {
		if first < 0 && rel(y, rtok[i*Z:(i+1)*Z]) > 0.05 {
			first = i
		}
	}
	start = time.Now()
	res, err := p.GenerateLatent(o)
	if err != nil {
		t.Fatal(err)
	}
	el := time.Since(start).Seconds()
	t.Logf("Light's run: %.1f s (%.0f ms/token; the release %.1f s), first token over 5%% from the release's: %d of %d; image %.4g from the release's, %.4g from F32-decoded",
		el, el/float64(n)*1000, S.GenS, first, n, rel(tensor.MustSlice[float32](res.Pixels), f32("image")), rel(tensor.MustSlice[float32](res.Pixels), f32("image32")))
	for _, v := range tensor.MustSlice[float32](res.Pixels) {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatal("Light's image has NaN or Inf values")
		}
	}
	f, err := os.Create(filepath.Join(dir, "light.png"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := png.Encode(f, res.Image); err != nil {
		t.Fatal(err)
	}
}
