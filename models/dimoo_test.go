package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// Tiny Lumina-DiMOO (scripts/verify/ref_dimoo.py: the release's own code on
// a seeded 3-layer LLaDAForMultiModalGeneration and a seeded 3-level
// VQModel).
type dimooRef struct {
	VQ struct {
		Image         []uint8 `json:"-"`
		ImageI        []int   `json:"image"`
		Height, Width int
		Latents       []float32
		Tokens        []int64
		Codes         []int64
		Decoded       []float32
		PNG           []int `json:"png"`
		Paint         map[string]struct {
			HRatio float64 `json:"h_ratio"`
			WRatio float64 `json:"w_ratio"`
			Tokens []int64
		}
	}
	Tokens struct {
		Mask, Newline, BOA, EOA, BOI, EOI, Uncondition int64
		ImageOffset                                    int64 `json:"image_offset"`
		Codebook                                       int
	}
	Logits struct {
		Input  []int64
		Logits []float32
		Vocab  int
	}
	MMU struct {
		Question    []int64
		Image       []int64
		CodeStart   int `json:"code_start"`
		GenLength   int `json:"gen_length"`
		BlockLength int `json:"block_length"`
		Steps       int
		Gens        map[string]struct {
			CFG    float64
			Tokens []int64
		}
	}
}

type dimooGenRef struct {
	Seq         []int64
	Uncond      []int64
	UncondText  []int64 `json:"uncond_text"`
	UncondImage []int64 `json:"uncond_image"`
	CodeStart   int     `json:"code_start"`
	Seed        uint32
	Steps       int
	CFG         float64
	CFGImg      float64 `json:"cfg_img"`
	Temperature float64
	States      [][]int64
	Codes       []int64
}

func loadDiMOORef(t *testing.T) (dimooRef, map[string]json.RawMessage) {
	raw, err := os.ReadFile("testdata/dimoo-tiny/ref.json")
	if err != nil {
		t.Skip("no fixture:", err)
	}
	var r dimooRef
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	var all map[string]json.RawMessage
	if err := json.Unmarshal(raw, &all); err != nil {
		t.Fatal(err)
	}
	for _, v := range r.VQ.ImageI {
		r.VQ.Image = append(r.VQ.Image, uint8(v))
	}
	return r, all
}

func (r dimooRef) tokens() DiMOOTokens {
	k := r.Tokens
	return DiMOOTokens{Mask: k.Mask, Newline: k.Newline, BOA: k.BOA, EOA: k.EOA, BOI: k.BOI, EOI: k.EOI,
		Uncondition: k.Uncondition, EOS: 1, ImageOffset: k.ImageOffset, Codebook: k.Codebook}
}

func dimooMaxDiff(a, b []float32) float64 {
	md := 0.0
	for i := range a {
		md = math.Max(md, math.Abs(float64(a[i]-b[i])))
	}
	return md
}

func TestDiMOOVQTinyMatchesReference(t *testing.T) {
	r, _ := loadDiMOORef(t)
	dev := device.CPU()
	vq, err := LoadDiMOOVQ("testdata/dimoo-tiny", dev)
	if err != nil {
		t.Fatal(err)
	}
	H, W := r.VQ.Height, r.VQ.Width
	img := image.NewNRGBA(image.Rect(0, 0, W, H))
	for i := range H * W {
		copy(img.Pix[4*i:], r.VQ.Image[3*i:3*i+3])
		img.Pix[4*i+3] = 255
	}
	x, err := dimooPixels(r.VQ.Image, W, H, dev)
	if err != nil {
		t.Fatal(err)
	}
	lat, err := vq.Latents(x)
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](lat)
	md := dimooMaxDiff(got, r.VQ.Latents)
	t.Logf("encoder latents %v: max diff %.3g", lat.Shape(), md)
	if md > 1e-5 {
		t.Errorf("latents differ by %.3g", md)
	}
	// encode_img_with_breaks with the release's ids.
	rel := DiMOOReleaseTokens()
	toks, gh, gw, err := vq.EncodeImage(img, rel)
	if err != nil {
		t.Fatal(err)
	}
	want := r.VQ.Tokens[1 : len(r.VQ.Tokens)-1]
	if fmt.Sprint(toks) != fmt.Sprint(want) || r.VQ.Tokens[0] != rel.BOI || r.VQ.Tokens[len(r.VQ.Tokens)-1] != rel.EOI {
		t.Errorf("tokens %v,\nreference %v", toks, r.VQ.Tokens)
	}
	t.Logf("encode: %d x %d grid, %d tokens match", gh, gw, len(toks))
	dec, err := vq.Decode(r.VQ.Codes, H/vq.Scale, W/vq.Scale)
	if err != nil {
		t.Fatal(err)
	}
	d := tensor.MustSlice[float32](dec)
	wantDec := make([]float32, len(r.VQ.Decoded))
	for i, v := range r.VQ.Decoded {
		wantDec[i] = min(max(v, 0), 1)
	}
	md = dimooMaxDiff(d, wantDec)
	t.Logf("decode %v: max diff %.3g", dec.Shape(), md)
	if md > 1e-5 {
		t.Errorf("decode differs by %.3g", md)
	}
	off := 0
	for i := range H * W {
		for c := range 3 {
			v := int(math.Round(float64(d[c*H*W+i]) * 255))
			if v != r.VQ.PNG[3*i+c] {
				off++
			}
		}
	}
	t.Logf("decode_vq_to_image bytes: %d of %d differ", off, len(r.VQ.PNG))
	if off > 0 {
		t.Errorf("%d PNG bytes differ", off)
	}
	for mode, p := range r.VQ.Paint {
		toks, _, _, err := vq.PaintTokens(img, p.HRatio, p.WRatio, mode == "outpainting", rel)
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprint(toks) != fmt.Sprint(p.Tokens) {
			t.Errorf("%s: %v,\nreference %v", mode, toks, p.Tokens)
		}
	}
}

func loadDiMOOTiny(t *testing.T, r dimooRef) *DiMOOModel {
	lm, err := LoadLLaDA("testdata/dimoo-tiny", device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	d, err := NewDiMOOModel(lm, r.tokens())
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestDiMOOTinyMatchesReference(t *testing.T) {
	r, all := loadDiMOORef(t)
	d := loadDiMOOTiny(t, r)
	tok := d.Tok
	pos := make([]int, len(r.Logits.Input))
	for i := range pos {
		pos[i] = i
	}
	lg, err := d.rows(r.Logits.Input, pos, nil)
	if err != nil {
		t.Fatal(err)
	}
	md := dimooMaxDiff(lg, r.Logits.Logits)
	t.Logf("joint text + image logits (%d x %d): max diff %.3g", len(pos), r.Logits.Vocab, md)
	if md > 1e-5 {
		t.Errorf("logits differ by %.3g", md)
	}
	img, err := d.ImageLogits(r.Logits.Input, pos[3:7])
	if err != nil {
		t.Fatal(err)
	}
	V, off := r.Logits.Vocab, int(tok.ImageOffset)
	var want []float32
	for _, p := range pos[3:7] {
		want = append(want, r.Logits.Logits[p*V+off:(p+1)*V]...)
	}
	if md := dimooMaxDiff(img, want); md > 1e-5 {
		t.Errorf("image-head logits differ by %.3g", md)
	}

	// Layouts: inference_t2i.py's canvas (the reference's t2i sequence).
	var t2 dimooGenRef
	if err := json.Unmarshal(all["t2i"], &t2); err != nil {
		t.Fatal(err)
	}
	prompt := t2.Seq[:t2.CodeStart-2]
	if got := append(append([]int64(nil), prompt...), DiMOOImageCanvas(4, 6, nil, tok)...); fmt.Sprint(got) != fmt.Sprint(t2.Seq) {
		t.Errorf("t2i canvas %v,\nreference %v", got, t2.Seq)
	}
	var i2 dimooGenRef
	if err := json.Unmarshal(all["i2i"], &i2); err != nil {
		t.Fatal(err)
	}
	inImg := i2.Seq[len(prompt)-1 : len(prompt)+4*7] // the input image's rows, after <IMAGE>
	seq, ut, ui, cs := DiMOOI2ISequences(prompt, t2.Uncond, inImg[1:], 4, 6, tok)
	if fmt.Sprint(seq) != fmt.Sprint(i2.Seq) || fmt.Sprint(ut) != fmt.Sprint(i2.UncondText) || fmt.Sprint(ui) != fmt.Sprint(i2.UncondImage) || cs != i2.CodeStart {
		t.Errorf("i2i layout differs:\n%v %v %v %d\n%v %v %v %d", seq, ut, ui, cs, i2.Seq, i2.UncondText, i2.UncondImage, i2.CodeStart)
	}

	for _, name := range []string{"t2i", "t2i_greedy", "inpaint", "i2i"} {
		t.Run(name, func(t *testing.T) {
			var g dimooGenRef
			if err := json.Unmarshal(all[name], &g); err != nil {
				t.Fatal(err)
			}
			o := DiMOOImageOpts{Steps: g.Steps, CFG: g.CFG, CFGImage: g.CFGImg, Temperature: g.Temperature, Seed: g.Seed}
			var states [][]int64
			o.OnStep = func(_ int, s []int64) { states = append(states, append([]int64(nil), s...)) }
			unText, unImg := g.Uncond, []int64(nil)
			if name == "i2i" {
				unText, unImg = g.UncondText, g.UncondImage
			}
			if g.Seed == 0 && g.Temperature == 0 {
				o.Uniform = func() float32 { return 0.5 } // drawn, multiplied by 0
			}
			codes, err := d.GenerateImage(g.Seq, g.CodeStart, unText, unImg, o)
			if err != nil {
				t.Fatal(err)
			}
			first := -1
			for i := range min(len(states), len(g.States)) {
				if fmt.Sprint(states[i]) != fmt.Sprint(g.States[i]) {
					first = i
					break
				}
			}
			want := make([]int64, len(g.Codes))
			for i, c := range g.Codes {
				want[i] = c - tok.ImageOffset
			}
			t.Logf("%d steps (reference %d), first differing step %d; codes %v", len(states), len(g.States), first, codes)
			if first >= 0 || len(states) != len(g.States) || fmt.Sprint(codes) != fmt.Sprint(want) {
				t.Errorf("codes %v,\nreference %v", codes, want)
			}
		})
	}

	// Understanding: inference_mmu.py's layout and generate_text_understanding.
	seq, cs = DiMOOUnderstandSequence(r.MMU.Question, mmuRows(r), 4, 6, r.MMU.GenLength, tok)
	q := r.MMU.Question
	wantSeq := append(append(append([]int64(nil), q[:len(q)-1]...), r.MMU.Image...), q[len(q)-1], tok.BOA)
	if cs != r.MMU.CodeStart || fmt.Sprint(seq[:cs]) != fmt.Sprint(wantSeq) {
		t.Errorf("mmu layout %v (code start %d),\nreference %v (%d)", seq[:cs], cs, wantSeq, r.MMU.CodeStart)
	}
	for name, g := range r.MMU.Gens {
		got, err := d.GenerateText(seq, cs, DiMOOTextOpts{GenLength: r.MMU.GenLength, BlockLength: r.MMU.BlockLength, Steps: r.MMU.Steps, CFG: g.CFG})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("mmu %s: %v", name, got)
		if fmt.Sprint(got) != fmt.Sprint(g.Tokens) {
			t.Errorf("mmu %s: %v,\nreference %v", name, got, g.Tokens)
		}
	}
}

// mmuRows is the reference's image (encode_img_with_breaks' rows, before
// the release wraps and re-cuts them).
func mmuRows(r dimooRef) []int64 {
	off, cb := r.Tokens.ImageOffset, int64(r.Tokens.Codebook)
	codes := make([]int64, 24)
	for i := range codes {
		codes[i] = off + (int64(i)*11+1)%cb
	}
	return DiMOOAddBreakLine(codes, 4, 6, r.Tokens.Newline)
}

// The release's prompt strings through Light's tokenizer and transformers'
// (prompt_ids.json): needs LIGHT_DIMOO_TOKENIZER, a folder with the
// release's tokenizer.json and tokenizer_config.json.
func TestDiMOOPromptTokens(t *testing.T) {
	dir := os.Getenv("LIGHT_DIMOO_TOKENIZER")
	if dir == "" {
		t.Skip("set LIGHT_DIMOO_TOKENIZER")
	}
	tk, err := LoadDiMOOTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/dimoo-tiny/prompt_ids.json")
	if err != nil {
		t.Fatal(err)
	}
	var want map[string][]int64
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	for s, ids := range want {
		got := DiMOOEncode(tk, s)
		if fmt.Sprint(got) != fmt.Sprint(ids) {
			t.Errorf("%q:\n%v\ntransformers %v", s, got, ids)
		}
	}
	t.Logf("%d prompts match", len(want))
}
