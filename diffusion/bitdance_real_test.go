package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// bdRel is ‖a − b‖ / ‖b‖.
func bdRel(a, b []float32) float64 {
	var d, s float64
	for i, w := range b {
		e := float64(a[i] - w)
		d += e * e
		s += float64(w) * float64(w)
	}
	return math.Sqrt(d / max(s, 1e-30))
}

// bdSigns is the fraction of equal signs.
func bdSigns(a, b []float32) float64 {
	n := 0
	for i, w := range b {
		if (a[i] > 0) == (w > 0) {
			n++
		}
	}
	return float64(n) / float64(len(b))
}

// TestBitDanceRealMatchesRelease checks BitDance-14B on real weights
// against the release's own code at BF16 on CUDA (scripts/verify/
// ref_bitdance_real.py <BitDance checkout> <release folder> <out>), teacher
// forced since the release draws its noise from the CUDA generator: Light
// replays the release's draws and keeps the release's bits at every step,
// and every step's head condition (decoder state + position) and head
// output are compared, with the release's F32-compute yardstick telling
// BF16 rounding from errors. Then the head alone on the release's
// conditions, and the decoded image. Runs when LIGHT_BITDANCE_REPO names the
// release folder and LIGHT_BITDANCE_REF the reference's <out>.
func TestBitDanceRealMatchesRelease(t *testing.T) {
	repo, dir := os.Getenv("LIGHT_BITDANCE_REPO"), os.Getenv("LIGHT_BITDANCE_REF")
	if repo == "" || dir == "" {
		t.Skip("LIGHT_BITDANCE_REPO / LIGHT_BITDANCE_REF not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Prompt        string
		Height, Width int
		Steps         int
		Guidance      float64
		YardSteps     []int   `json:"yard_steps"`
		DecodeSteps   int     `json:"decode_steps"`
		GenS          float64 `json:"gen_s"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	ref32, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref32.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f32 := func(m map[string]*tensor.Tensor, name string) []float32 {
		x := m[name]
		if x == nil {
			t.Fatalf("no reference %q", name)
		}
		return tensor.MustSlice[float32](x)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("needs CUDA")
	}
	t0 := time.Now()
	p, err := LoadBitDance(repo, dev, dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.1f s", time.Since(t0).Seconds())

	// Token ids.
	for _, c := range []struct{ name, text string }{
		{"ids.cond", "<|im_start|>user\n" + meta.Prompt + "<|im_end|>\n<|im_start|>assistant\n"},
		{"ids.uncond", "<|im_start|>assistant\n"},
	} {
		var got []int64
		for _, id := range p.Tok.Encode(c.text) {
			got = append(got, int64(id))
		}
		if want := tensor.MustSlice[int64](ref[c.name]); !slices.Equal(got, want) {
			t.Errorf("%s: %v, want %v", c.name, got, want)
		} else {
			t.Logf("%s: %d tokens equal", c.name, len(got))
		}
	}

	P, Z, D := p.P, p.Head.Cfg.ChTarget, p.AR.LM.Cfg.HiddenSize
	n := meta.DecodeSteps
	noise := f32(ref, "noise")
	per := len(noise) / n // draws per decoding step
	conds, conds32 := f32(ref, "cond"), f32(ref32, "cond")
	preds, bits := f32(ref, "pred"), f32(ref, "tokens")
	cs := 2 * P * D
	cur := 0
	draw := func(k int) []float32 {
		out := append([]float32(nil), noise[cur:cur+k]...)
		cur += k
		return out
	}
	var worstC, worstC32, worstR32, worstP, sumC32, sumR32 float64
	minSign := 1.0
	steps := 0
	o := BitDanceOptions{Prompt: meta.Prompt, Width: meta.Width, Height: meta.Height, Steps: meta.Steps, Guidance: meta.Guidance,
		Noise: draw,
		Bits:  func(i int) []float32 { return append([]float32(nil), bits[i*P*Z:(i+1)*P*Z]...) },
		OnHead: func(i int, cond, pred []float32) {
			steps++
			if cur != (i+1)*per {
				t.Errorf("step %d: %d draws used, want %d", i, cur, (i+1)*per)
			}
			rc, rc32 := conds[i*cs:(i+1)*cs], conds32[i*cs:(i+1)*cs]
			c, c32, r32 := bdRel(cond, rc), bdRel(cond, rc32), bdRel(rc, rc32)
			pr := preds[i*P*Z : (i+1)*P*Z]
			pe, sg := bdRel(pred, pr), bdSigns(pred, pr)
			worstC, worstC32, worstR32, worstP = max(worstC, c), max(worstC32, c32), max(worstR32, r32), max(worstP, pe)
			sumC32 += c32
			sumR32 += r32
			minSign = min(minSign, sg)
			if i%8 == 0 || i == n-1 {
				t.Logf("step %d: cond rel %.4f to the release, %.4f to F32 (the release's %.4f); head rel %.4f, signs equal %.4f", i, c, c32, r32, pe, sg)
			}
		}}
	t1 := time.Now()
	res, err := p.GenerateBits(o)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("teacher-forced run in %.1f s (the release: %.1f s free running)", time.Since(t1).Seconds(), meta.GenS)
	if steps != n {
		t.Fatalf("%d steps, want %d", steps, n)
	}
	t.Logf("cond over %d steps: worst rel %.4f to the release; to F32 worst %.4f mean %.4f (the release's BF16: worst %.4f mean %.4f)",
		n, worstC, worstC32, sumC32/float64(n), worstR32, sumR32/float64(n))
	t.Logf("head outputs from Light's own conditions: worst rel %.4f, signs equal at least %.4f", worstP, minSign)
	if sumC32 > 2*sumR32+0.002*float64(n) {
		t.Errorf("decoder states: mean rel to F32 %.4f, more than twice the release's BF16 %.4f", sumC32/float64(n), sumR32/float64(n))
	}

	// The head alone on the release's conditions with its draws.
	for _, i := range meta.YardSteps {
		if i >= n {
			continue
		}
		c, err := tensor.New(append([]float32(nil), conds[i*cs:(i+1)*cs]...), []int{2, P, D}, dev)
		if err != nil {
			t.Fatal(err)
		}
		cur = i * per
		x, err := p.Head.Sample(c, float32(meta.Guidance), meta.Steps, draw)
		if err != nil {
			t.Fatal(err)
		}
		pr, p32 := preds[i*P*Z:(i+1)*P*Z], f32(ref32, "pred."+strconv.Itoa(i))
		t.Logf("head step %d on the release's condition: rel %.4f / signs %.4f to the release, %.4f / %.4f to F32 (the release's BF16: %.4f / %.4f)",
			i, bdRel(x, pr), bdSigns(x, pr), bdRel(x, p32), bdSigns(x, p32), bdRel(pr, p32), bdSigns(pr, p32))
		if bdSigns(x, p32) < bdSigns(pr, p32)-0.02 {
			t.Errorf("head step %d: signs equal to F32 %.4f, the release's %.4f", i, bdSigns(x, p32), bdSigns(pr, p32))
		}
	}

	// The image from the release's bits.
	got := tensor.MustSlice[float32](res.Pixels)
	img, img32 := f32(ref, "image"), f32(ref32, "image")
	wd, _ := maxDiff(got, img)
	wd32, _ := maxDiff(got, img32)
	rd32, _ := maxDiff(img, img32)
	t.Logf("image: rel %.4f (max %.4f) to the release, %.4f (max %.4f) to F32; the release's BF16 %.4f (max %.4f)",
		bdRel(got, img), wd, bdRel(got, img32), wd32, bdRel(img, img32), rd32)
	if bdRel(got, img32) > 2*bdRel(img, img32)+1e-3 {
		t.Errorf("image: rel to F32 %.4f, the release's %.4f", bdRel(got, img32), bdRel(img, img32))
	}
	if err := savePNGTest(filepath.Join(dir, "light_forced.png"), res.Image); err != nil {
		t.Log(err)
	}
}
