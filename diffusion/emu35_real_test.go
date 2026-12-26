package diffusion

import (
	"encoding/json"
	"fmt"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestEmu35RealMatchesRelease checks Emu3.5-Image at BF16 on a CUDA card
// against the release's own code (scripts/verify/ref_emu35_real.py <Emu3.5
// checkout> <BAAI/Emu3.5-Image> <BAAI/Emu3.5-VisionTokenizer> <out>):
//
//   - the prompt and unconditional prompt token ids, equal;
//   - the decoder teacher-forced on the release's whole run in one pass:
//     hidden states after layers 1, 16, 32, 48 and 64 and the logits at
//     the prompt and generated positions, each within twice the release's
//     own BF16 distance from an F32 yardstick (same weights) plus 1e-3;
//   - the sampler teacher-forced on the release's tokens step by step
//     (LIGHT_EMU35_STEPS, default all): forced steps (size, rows, end) keep
//     the same single token; on the guided image steps Light's processed
//     scores are as close to an F32 yardstick's (the same teacher-forced
//     steps through the F32 decoder) as the release's: argmax agreement
//     with F32 within 3 points of the release's, mean top-64 |diff| at
//     most 1.5x the release's (guidance 5 amplifies BF16 rounding of the
//     logits, so the two BF16 runs agree with each other less often);
//   - the vision tokenizer on the release's grid: within 5e-3 relative RMS.
//
// Runs when LIGHT_EMU35_REF (<out>), LIGHT_EMU35_REPO and LIGHT_EMU35_VQ
// (a folder with config.json and model.safetensors) are set; writes
// <out>/emu35_light_vq.png (the release's tokens through Light's decoder).
func TestEmu35RealMatchesRelease(t *testing.T) {
	dir, repo, vqDir := os.Getenv("LIGHT_EMU35_REF"), os.Getenv("LIGHT_EMU35_REPO"), os.Getenv("LIGHT_EMU35_VQ")
	if dir == "" || repo == "" || vqDir == "" {
		t.Skip("LIGHT_EMU35_REF, LIGHT_EMU35_REPO and LIGHT_EMU35_VQ not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "emu35.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Question  string
		Grid      int
		Guidance  float64
		Positions []int
		Layers    []int
		GenS      float64 `json:"gen_s"`
		GenTokens int     `json:"gen_tokens"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "emu35.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	get := func(name string) *tensor.Tensor {
		x := ref[name]
		if x == nil {
			t.Fatalf("no reference %q", name)
		}
		return x
	}
	f32 := func(name string) []float32 { return tensor.MustSlice[float32](get(name)) }
	i64 := func(name string) []int64 { return tensor.MustSlice[int64](get(name)) }
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("needs CUDA")
	}
	t0 := time.Now()
	p, err := LoadEmu35(repo, vqDir, dev, dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %.1f s", time.Since(t0).Seconds())

	// 1. prompts
	ids, uids, toks := i64("ids"), i64("uids"), i64("tokens")
	cond, unc := p.prompts(meta.Question, nil)
	if !slices.Equal(cond, ids) || !slices.Equal(unc, uids) {
		t.Fatalf("prompt ids differ:\n%v\n%v\nunconditional:\n%v\n%v", cond, ids, unc, uids)
	}
	t.Logf("prompt %d tokens, unconditional %d, run %d tokens: equal ids", len(ids), len(uids), len(toks))

	// 2. teacher-forced in one pass
	seq := append(slices.Clone(ids), toks...)
	x, err := tensor.New(seq, []int{1, len(seq)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	host := func(x *tensor.Tensor) []float32 {
		c, err := toF32Dev(x, device.CPU())
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	rows := func(all []float32, width int) []float32 {
		var out []float32
		for _, q := range meta.Positions {
			out = append(out, all[q*width:(q+1)*width]...)
		}
		return out
	}
	relErr := func(got, want []float32) float64 {
		var d, s float64
		for i, w := range want {
			e := float64(got[i] - w)
			d += e * e
			s += float64(w) * float64(w)
		}
		return math.Sqrt(d / s)
	}
	t1 := time.Now()
	hs, err := p.AR.LM.HiddenStates(x, meta.Layers, 0)
	if err != nil {
		t.Fatal(err)
	}
	D := p.AR.LM.Cfg.HiddenSize
	for i, k := range meta.Layers {
		got := rows(host(hs[i]), D)
		want := f32(fmt.Sprintf("hid.f32.L%d", k))
		rl, rr := relErr(got, want), relErr(f32(fmt.Sprintf("hid.bf16.L%d", k)), want)
		t.Logf("hidden after %d layers: Light vs F32 %.4g, release BF16 vs F32 %.4g, Light vs release %.4g", k, rl, rr,
			relErr(got, f32(fmt.Sprintf("hid.bf16.L%d", k))))
		if rl > 2*rr+1e-3 {
			t.Errorf("hidden after %d layers: %.4g from F32, release %.4g", k, rl, rr)
		}
	}
	hs = nil
	lg, err := p.AR.LM.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	V := p.AR.LM.Cfg.VocabSize
	got := rows(host(lg), V)
	lg = nil
	t.Logf("teacher-forced pass over %d tokens: %.1f s", len(seq), time.Since(t1).Seconds())
	want, rel := f32("logits.f32"), f32("logits.bf16")
	rl, rr := relErr(got, want), relErr(rel, want)
	argmax := func(v []float32) int { return slices.Index(v, slices.Max(v)) }
	agreeF, agreeR := 0, 0
	for i := range meta.Positions {
		g, w, r := got[i*V:(i+1)*V], want[i*V:(i+1)*V], rel[i*V:(i+1)*V]
		if argmax(g) == argmax(w) {
			agreeF++
		}
		if argmax(r) == argmax(w) {
			agreeR++
		}
	}
	t.Logf("logits at %d positions: Light vs F32 %.4g, release BF16 vs F32 %.4g; argmax as F32: Light %d, release %d",
		len(meta.Positions), rl, rr, agreeF, agreeR)
	if rl > 2*rr+1e-3 {
		t.Errorf("logits %.4g from F32, release %.4g", rl, rr)
	}

	// 3. the sampler, step by step on the release's tokens
	n := len(toks)
	if s := os.Getenv("LIGHT_EMU35_STEPS"); s != "" {
		if v, err := strconv.Atoi(s); err == nil && v > 0 && v < n {
			n = v
		}
	}
	kept, idx, val := i64("step.kept"), i64("step.idx"), f32("step.val")
	fSteps, fIdx, fVal := i64("f32step.steps"), i64("f32step.idx"), f32("f32step.val")
	fAt := map[int]int{}
	for j, k := range fSteps {
		fAt[int(k)] = j
	}
	const K = 64
	agree, forcedBad, guided, lightF, relF := 0, 0, 0, 0, 0
	var dLight, dRel float64
	o := models.Emu35Options{Guidance: meta.Guidance, Height: meta.Grid, Width: meta.Grid, MaxNewTokens: len(toks) + 1,
		Force: toks[:n]}
	o.OnScores = func(step int, s []float32) {
		fin := 0
		for _, v := range s {
			if !math.IsInf(float64(v), -1) {
				fin++
			}
		}
		wi, wv := idx[step*K:(step+1)*K], val[step*K:(step+1)*K]
		a := int64(argmax(s))
		if a == wi[0] {
			agree++
		}
		if kept[step] == 1 { // forced (size, row ends, image end) or a sure text token
			if a != wi[0] {
				forcedBad++
				t.Errorf("step %d: %d (%d kept), want the release's only token %d", step, a, fin, wi[0])
			}
			if fin != 1 {
				t.Logf("step %d: %d kept, the release 1", step, fin)
			}
			return
		}
		j, ok := fAt[step]
		if !ok {
			return
		}
		// a guided image step: Light and the release against the F32 yardstick
		guided++
		fi, fv := fIdx[j*K:(j+1)*K], fVal[j*K:(j+1)*K]
		if a == fi[0] {
			lightF++
		}
		if wi[0] == fi[0] {
			relF++
		}
		var dl, dr float64
		for m, id := range fi {
			dl = max(dl, math.Abs(float64(s[id]-fv[m])))
			if r := slices.Index(wi, id); r >= 0 {
				dr = max(dr, math.Abs(float64(wv[r]-fv[m])))
			}
		}
		dLight, dRel = dLight+dl, dRel+dr
	}
	t2 := time.Now()
	out, err := p.AR.Generate(ids, uids, o)
	if err != nil {
		t.Fatal(err)
	}
	el := time.Since(t2).Seconds()
	if len(out) != n {
		t.Fatalf("%d steps, want %d", len(out), n)
	}
	g := float64(max(guided, 1))
	t.Logf("sampler on %d steps (%.3f s/token, release %.3f): argmax as the release's on %d (%.1f%%), %d forced misses",
		n, el/float64(n), meta.GenS/float64(meta.GenTokens), agree, 100*float64(agree)/float64(n), forcedBad)
	t.Logf("%d guided image steps against F32: argmax as F32 Light %.1f%%, release %.1f%%; top-64 scores max |diff| mean Light %.3f, release %.3f",
		guided, 100*float64(lightF)/g, 100*float64(relF)/g, dLight/g, dRel/g)
	if forcedBad > 0 || float64(lightF) < float64(relF)-0.03*g || dLight > 1.5*dRel {
		t.Errorf("sampler: Light %d / release %d of %d guided steps as F32, mean diff %.3f / %.3f, %d forced misses",
			lightF, relF, guided, dLight/g, dRel/g, forcedBad)
	}

	// 4. the vision tokenizer on the release's grid
	codes := i64("vq.codes")
	if g, err := toks2codes(toks); err != nil || !slices.Equal(g, codes) {
		t.Fatalf("grid from the tokens: %v", err)
	}
	t3 := time.Now()
	img, err := p.VQ.Decode(codes, meta.Grid, meta.Grid)
	if err != nil {
		t.Fatal(err)
	}
	gi := host(img)
	wi := f32("vq.image")
	var worst float64
	for i := range wi {
		worst = max(worst, math.Abs(float64(gi[i]-wi[i])))
	}
	re := relErr(gi, wi)
	pix, err := Emu35Pixels(img)
	if err != nil {
		t.Fatal(err)
	}
	want8 := tensor.MustSlice[uint8](get("png"))
	off := 0
	b := pix.Bounds()
	for yy := range b.Dy() {
		for xx := range b.Dx() {
			c := pix.RGBAAt(xx, yy)
			i := (yy*b.Dx() + xx) * 3
			for j, v := range []uint8{c.R, c.G, c.B} {
				if d := int(v) - int(want8[i+j]); d > 1 || d < -1 {
					off++
				}
			}
		}
	}
	t.Logf("vision tokenizer (%.1f s): relative RMS %.3g, max |diff| %.3g; %d of %d uint8 values off by more than 1",
		time.Since(t3).Seconds(), re, worst, off, len(want8))
	if re > 5e-3 {
		t.Errorf("vision tokenizer relative RMS %.3g", re)
	}
	f, err := os.Create(filepath.Join(dir, "emu35_light_vq.png"))
	if err == nil {
		err = png.Encode(f, pix)
		f.Close()
	}
	if err != nil {
		t.Error(err)
	}
}

func toks2codes(toks []int64) ([]int64, error) {
	c, _, _, err := models.Emu35Grid(toks)
	return c, err
}
