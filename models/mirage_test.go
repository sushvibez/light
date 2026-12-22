package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// miragePattern is ref_mirage.py's deterministic test image.
func miragePattern(h, w, seed int) []byte {
	img := make([]byte, h*w*3)
	for y := range h {
		for x := range w {
			for c := range 3 {
				img[(y*w+x)*3+c] = byte((x*(7+seed) + y*13 + c*50 + (x*y)%(29+seed)) % 256)
			}
		}
	}
	if seed == 1 {
		for y := 40; y < 120; y++ {
			for x := 60; x < 200; x++ {
				copy(img[(y*w+x)*3:], []byte{250, 30, 30})
			}
		}
	}
	return img
}

func mirageRel(t *testing.T, name string, got []float32, want *tensor.Tensor, tol float64) {
	t.Helper()
	w := tensor.MustSlice[float32](want)
	if len(got) != len(w) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(w))
	}
	md, ma := 0.0, 0.0
	for i := range w {
		md = math.Max(md, math.Abs(float64(got[i]-w[i])))
		ma = math.Max(ma, math.Abs(float64(w[i])))
	}
	rel := md / math.Max(ma, 1e-12)
	t.Logf("%s: max diff %.3g, max |ref| %.3g, relative %.3g", name, md, ma, rel)
	if rel > tol {
		t.Errorf("%s: relative difference %.3g > %.3g", name, rel, tol)
	}
}

func mirageHost(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	o := &iop{}
	v := o.toHost(x)
	if o.err != nil {
		t.Fatal(o.err)
	}
	return v
}

func utf32(t *tensor.Tensor) string {
	var r []rune
	for _, v := range tensor.MustSlice[uint32](t) {
		r = append(r, rune(v))
	}
	return string(r)
}

// TestMirageMatchesReference runs a tiny random Mirage (the released
// file's names and layouts, scripts/verify/ref_mirage.py) against a numpy
// transcription of swedishembedded/brain's CPU path: preprocessing, the
// encoder, the dense head, proposals, mask maps, the decoder memory, the
// reader (one window and whole lines), teacher-forced and incremental
// decoder logits, greedy generation, the tokenizer and form extraction.
// CPU and WebGPU.
func TestMirageMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/mirage-tiny/")
	ref, _, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	// The dense head sits behind ~30 RMS norms of narrow rows (8 channels at
	// stride 8), some near zero at the image edge, which amplify F32
	// rounding: its bar is 3e-5 (WebGPU reaches 1.4e-5), the rest 1e-5.
	const tol, tolDense = 1e-5, 3e-5
	for _, dev := range realtimeDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadMirage(dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			c := &m.Cfg
			// Preprocessing: bilinear up, area down.
			img := miragePattern(200, 300, 1)
			lb, err := MirageLetterbox(img, 200, 300)
			if err != nil {
				t.Fatal(err)
			}
			if sz := tensor.MustSlice[int64](ref["letterbox_size"]); lb.H != int(sz[0]) || lb.W != int(sz[1]) {
				t.Fatalf("letterbox %dx%d, want %dx%d", lb.W, lb.H, sz[1], sz[0])
			}
			want := tensor.MustSlice[uint8](ref["letterbox_sample"])
			i := 0
			for y := 0; y < lb.H; y += 7 {
				for x := 0; x < lb.W; x += 5 {
					for ch := range 3 {
						if lb.RGB[(y*lb.W+x)*3+ch] != want[i] {
							t.Fatalf("letterbox pixel (%d, %d) differs", x, y)
						}
						i++
					}
				}
			}
			big, err := MirageLetterbox(miragePattern(120, 600, 2), 120, 600)
			if err != nil {
				t.Fatal(err)
			}
			wb := ref["letterbox_big"]
			if big.H != wb.Dim(0) || big.W != wb.Dim(1) || string(big.RGB) != string(tensor.MustSlice[uint8](wb)) {
				t.Errorf("area letterbox differs (%dx%d)", big.W, big.H)
			}

			e, err := m.Encode(lb)
			if err != nil {
				t.Fatal(err)
			}
			mirageRel(t, "stage_3", mirageHost(t, e.Stages[3]), ref["stage_3"], tol)
			mirageRel(t, "stage_4", mirageHost(t, e.Stages[4]), ref["stage_4"], tol)
			mirageRel(t, "body", mirageHost(t, e.Body), ref["body"], tol)
			mirageRel(t, "top", mirageHost(t, e.Top), ref["top"], tol)
			mirageRel(t, "encoder", mirageHost(t, e.Encoder), ref["encoder"], tol)
			dn, err := m.Dense(e)
			if err != nil {
				t.Fatal(err)
			}
			mirageRel(t, "head_in", mirageHost(t, dn.HeadIn), ref["head_in"], tolDense)
			head := mirageHost(t, dn.Head)
			mirageRel(t, "head", head, ref["head"], tolDense)

			valid := mirageValid(lb.H, lb.W, c.side())
			objs := mirageProposals(head, c.side(), false, 0.3, c.Detections, valid)
			texts := mirageProposals(head, c.side(), true, 0.3, c.Regions, valid)
			for _, pc := range []struct {
				name string
				got  []MirageProposal
			}{{"objects", objs}, {"texts", texts}} {
				w := ref[pc.name]
				if len(pc.got) != w.Dim(0) {
					t.Fatalf("%s: %d proposals, want %d", pc.name, len(pc.got), w.Dim(0))
				}
				wv := tensor.MustSlice[float32](w)
				for k, p := range pc.got {
					r := wv[k*7:]
					if p.Y != int(r[1]) || p.X != int(r[2]) || math.Abs(float64(p.Score-r[0])) > 1e-4 {
						t.Errorf("%s %d: cell (%d, %d) score %v, want (%v, %v) %v", pc.name, k, p.Y, p.X, p.Score, r[1], r[2], r[0])
					}
					for j := range 4 {
						if math.Abs(float64(p.Box[j]-r[3+j])) > 1e-4 {
							t.Errorf("%s %d: box %v, want %v", pc.name, k, p.Box, r[3:7])
							break
						}
					}
				}
			}

			protos, coefs, err := m.MaskMaps(e, dn)
			if err != nil {
				t.Fatal(err)
			}
			stride := func(v []float32, step int) []float32 {
				var out []float32
				for r := 0; r*mirageMaskRank < len(v); r += step {
					out = append(out, v[r*mirageMaskRank:(r+1)*mirageMaskRank]...)
				}
				return out
			}
			mirageRel(t, "protos", stride(protos, 97), ref["protos_rows"], tolDense)
			mirageRel(t, "coefs", stride(coefs, 61), ref["coefs_rows"], tolDense)
			if len(objs) > 0 {
				b := mirageRound3(objs[0].Box)
				cy, cx := mirageCoefCell(b)
				f := mirageObjectField(protos, coefs[(cy*mirageCoefSide+cx)*mirageMaskRank:][:mirageMaskRank], b)
				mirageRel(t, "mask_field", f, ref["mask_field"], tolDense)
			}

			mem, err := m.Memory(e, dn, objs, texts)
			if err != nil {
				t.Fatal(err)
			}
			mirageRel(t, "memory", mirageHost(t, mem), ref["memory"], tol)

			lg, err := m.ReadWindow(miragePattern(48, 320, 3))
			if err != nil {
				t.Fatal(err)
			}
			mirageRel(t, "reader_logits", lg, ref["reader_logits"], tol)
			if s, err := m.ReadLine(img, 200, 300, [4]int{20, 30, 290, 70}); err != nil || s != utf32(ref["read_line"]) {
				t.Errorf("read_line %q (%v), want %q", s, err, utf32(ref["read_line"]))
			}
			if s, err := m.ReadLine(miragePattern(40, 700, 4), 40, 700, [4]int{0, 0, 700, 40}); err != nil || s != utf32(ref["read_line_long"]) {
				t.Errorf("read_line_long %q (%v), want %q", s, err, utf32(ref["read_line_long"]))
			}

			cr, err := m.Cross(mem)
			if err != nil {
				t.Fatal(err)
			}
			var seq []int
			for _, v := range tensor.MustSlice[int64](ref["dec_tokens"]) {
				seq = append(seq, int(v))
			}
			s, err := m.NewState()
			if err != nil {
				t.Fatal(err)
			}
			all, err := m.Forward(s, cr, seq, false)
			if err != nil {
				t.Fatal(err)
			}
			mirageRel(t, "dec_logits", all, ref["dec_logits"], tol)
			s, _ = m.NewState()
			inc, err := m.Forward(s, cr, seq[:3], true)
			if err != nil {
				t.Fatal(err)
			}
			for _, tok := range seq[3:] {
				row, err := m.Forward(s, cr, []int{tok}, true)
				if err != nil {
					t.Fatal(err)
				}
				inc = append(inc, row...)
			}
			mirageRel(t, "dec_logits_inc", inc, ref["dec_logits_inc"], tol)

			en, _ := m.Tok.LanguageTag("en")
			prompt := []int{c.BOS, en}
			gen, err := m.Generate(cr, prompt, m.absentReferences(len(objs), len(texts)), 12, 0, false)
			if err != nil {
				t.Fatal(err)
			}
			wantGen := tensor.MustSlice[int64](ref["gen_tokens"])
			for k := range wantGen {
				if k >= len(gen.Tokens) || gen.Tokens[k] != int(wantGen[k]) {
					t.Errorf("generated %v, want %v", gen.Tokens, wantGen)
					break
				}
			}
			if gen.Text != utf32(ref["gen_text"]) {
				t.Errorf("rendered %q, want %q", gen.Text, utf32(ref["gen_text"]))
			}

			lens, ids := tensor.MustSlice[int64](ref["tok_lens"]), tensor.MustSlice[int64](ref["tok_ids"])
			at := 0
			for k, text := range []string{"hello world", "a=x|yz; n#0..2", "? <think>ab</think> xyz 12.5", "qué tal"} {
				got := m.Tok.Encode(text)
				w := ids[at : at+int(lens[k])]
				at += int(lens[k])
				ok := len(got) == len(w)
				for j := range got {
					ok = ok && int64(got[j]) == w[j]
				}
				if !ok {
					t.Errorf("encode %q = %v, want %v", text, got, w)
				}
			}

			fields, err := parseMirageForm([]byte(`{"t":{"type":"string","maxLength":3},"n":{"type":"integer","minimum":0,"maximum":2},"a":{"enum":["x","yz"]}}`))
			if err != nil {
				t.Fatal(err)
			}
			ans, err := m.extract(cr, prompt, fields, 64)
			if err != nil {
				t.Fatal(err)
			}
			if len(ans) != 3 || ans[0].Field != "a" || ans[1].Field != "n" || ans[2].Field != "t" {
				t.Fatalf("form answers %+v", ans)
			}
			for k, name := range []string{"form_a", "form_n"} {
				var probs []float32
				for _, p := range ans[k].Probabilities {
					probs = append(probs, float32(p[1].(float64)))
				}
				mirageRel(t, name, probs, ref[name], tol)
			}
			if ans[2].Value != utf32(ref["form_t_text"]) || math.Abs(*ans[2].Probability-float64(tensor.MustSlice[float32](ref["form_t_prob"])[0])) > 1e-4*float64(tensor.MustSlice[float32](ref["form_t_prob"])[0]) {
				t.Errorf("form t = %q (p %v), want %q (p %v)", ans[2].Value, *ans[2].Probability, utf32(ref["form_t_text"]), tensor.MustSlice[float32](ref["form_t_prob"])[0])
			}
			if _, err := MirageFormJSON(ans); err != nil {
				t.Error(err)
			}
		})
	}
}

// TestMirageTextProtocol checks the line parser, the guard and the JSON
// assembly on a hand-written answer (no reference: the crate's own rules).
func TestMirageTextProtocol(t *testing.T) {
	text := "<think>lang: en</think>S background=street; light=day\nE1 car @left *0 {color=red}\nE2 sky @top\nT *0\nR 1 left of 2\nV parked\n"
	p := mirageParse(text)
	if p.reasoning == nil || *p.reasoning != "lang: en" || len(p.scene) != 2 || len(p.entities) != 2 || p.entities[0].slot != 0 || p.entities[1].slot != -1 {
		t.Fatalf("parsed %+v", p)
	}
	if *p.entities[0].position != "left" || p.entities[0].description[0] != (miragePair{"color", "red"}) || len(p.texts) != 1 || len(p.relations) != 1 || p.relations[0].Predicate != "left of" || p.events[0] != "parked" {
		t.Errorf("parsed %+v", p)
	}
	if g := mirageGuard("<think>x</think>S a=b\nE1 car *0\nS c=d\n", 5); g != "guard" {
		t.Errorf("guard on a repeated scene line: %q", g)
	}
	if g := mirageGuard("<think>x</think>S a=b\nT *0\nR", 2); g != "sections" {
		t.Errorf("guard past the requested sections: %q", g)
	}
	if g := mirageGuard("<think>x</think>S a=b\nE1 car *0\nE", 5); g != "" {
		t.Errorf("guard cut a valid partial line: %q", g)
	}
	attrs, _ := json.Marshal(MirageAttributes{{"b", "1"}, {"a", "2"}})
	if string(attrs) != `{"b":"1","a":"2"}` {
		t.Errorf("attributes %s", attrs)
	}
	// A filled disc: one outer ring around it.
	f := make([]float32, mirageFieldSide*mirageFieldSide)
	for r := range mirageFieldSide {
		for c := range mirageFieldSide {
			if (r-40)*(r-40)+(c-60)*(c-60) < 400 {
				f[r*mirageFieldSide+c] = 1
			}
		}
	}
	rings := mirageOuterContours(f, mirageFieldSide, 0.5)
	if len(rings) != 1 || math.Abs(float64(mirageArea(rings[0])))-math.Pi*400 > 60 {
		t.Errorf("%d rings, area %v", len(rings), mirageArea(rings[0]))
	}
}

// TestMirageRealWeights runs Cactus-Compute/mirage (LIGHT_MIRAGE_DIR: a
// folder with config.json, mirage.safetensors and mirage.cact): the
// tokenizer against the golden encodings of swedishembedded/brain
// (crates/mirage/tests/golden/tokenizer.json, Apache 2.0), then a describe
// request and a form on a synthetic image.
func TestMirageRealWeights(t *testing.T) {
	dir := os.Getenv("LIGHT_MIRAGE_DIR")
	if dir == "" {
		t.Skip("LIGHT_MIRAGE_DIR not set")
	}
	m, err := LoadMirage(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(testfix.Path(filepath.Join("testdata", "mirage-tokenizer-golden.json")))
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Pieces int `json:"pieces"`
		Cases  []struct {
			Text    string `json:"text"`
			IDs     []int  `json:"ids"`
			Decoded string `json:"decoded"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatal(err)
	}
	if m.Tok.VocabSize() != golden.Pieces {
		t.Fatalf("%d pieces, want %d", m.Tok.VocabSize(), golden.Pieces)
	}
	for _, cs := range golden.Cases {
		got := m.Tok.Encode(cs.Text)
		if len(got) != len(cs.IDs) || !func() bool {
			for i := range got {
				if got[i] != cs.IDs[i] {
					return false
				}
			}
			return true
		}() {
			t.Errorf("encode %q = %v, want %v", cs.Text, got, cs.IDs)
		}
		if d := m.Tok.Decode(cs.IDs); d != cs.Decoded {
			t.Errorf("decode %v = %q, want %q", cs.IDs, d, cs.Decoded)
		}
	}
	img := miragePattern(240, 320, 1)
	out, err := m.Describe(img, 240, 320, MirageOptions{MaxTokens: 256})
	if err != nil {
		t.Fatal(err)
	}
	js, _ := json.Marshal(out)
	t.Logf("raw: %q", out.Raw)
	t.Logf("json: %s", js)
	if out.Reasoning == nil || !strings.HasPrefix(*out.Reasoning, "lang: en") || out.Scene == nil || len(*out.Scene) == 0 {
		t.Errorf("describe: no reasoning or scene")
	}
	ans, err := m.Extract(img, 240, 320, []byte(`{"color":{"enum":["red","green","blue"]},"n":{"type":"integer","minimum":0,"maximum":5}}`), MirageOptions{})
	if err != nil {
		t.Fatal(err)
	}
	fj, _ := MirageFormJSON(ans)
	t.Logf("form: %s", fj)
}
