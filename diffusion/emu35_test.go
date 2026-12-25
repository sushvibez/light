package diffusion

import (
	"encoding/json"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// emu35Table is emu35_table in the reference script: a hash of (row, col)
// in [-0.5, 0.5).
func emu35Table(rows, cols int, salt uint64) []float32 {
	out := make([]float32, rows*cols)
	for r := range rows {
		for c := range cols {
			h := uint32(uint64(r)*2654435761 + uint64(c)*40503 + salt)
			h *= 2246822519
			h ^= h >> 13
			out[r*cols+c] = float32(float64(h)/4294967296.0 - 0.5)
		}
	}
	return out
}

// emu35TinyRepo writes the tiny release with its full decoder to a
// temporary folder (the vision tokenizer stays in the fixture).
func emu35TinyRepo(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	raw, err := os.ReadFile(filepath.Join(emu35Dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	var cfg struct {
		V int `json:"vocab_size"`
		D int `json:"hidden_size"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	w, _, err := safetensors.LoadFiles([]string{filepath.Join(emu35Dir, "lm.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	emb := emu35Table(cfg.V, cfg.D, 1)
	head := emu35Table(cfg.V, cfg.D, 2)
	for i := range head {
		head[i] *= 4
	}
	if w["model.embed_tokens.weight"], err = tensor.New(emb, []int{cfg.V, cfg.D}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	if w["lm_head.weight"], err = tensor.New(head, []int{cfg.V, cfg.D}, device.CPU()); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := safetensors.Write(f, w, nil); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestEmu35SamplerTiny runs the release's four generations teacher-forced:
// at every step the processed scores (text top-k / top-p; the image size,
// rows and end forced; guidance on the log-probabilities against the
// unconditional prompt, then top-k over the codes) must keep the same
// tokens with the same values, and the argmax must agree.
func TestEmu35SamplerTiny(t *testing.T) {
	r := loadEmu35Ref(t)
	ar, err := models.LoadEmu35AR(emu35TinyRepo(t), device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"text", "t2i", "auto", "x2i"} {
		t.Run(name, func(t *testing.T) {
			run := r.Runs[name]
			toks := r.i64(t, name+".tokens")
			idx, val, ptr := r.i64(t, name+".fidx"), r.f32(t, name+".fval"), r.i64(t, name+".fptr")
			o := models.Emu35Options{Guidance: run.Guidance, MaxNewTokens: run.MaxNewTokens, Force: toks}
			if run.Height != nil {
				o.Height, o.Width = *run.Height, *run.Width
			}
			worst, rel := 0.0, 0.0
			o.OnScores = func(step int, s []float32) {
				var gi []int64
				var gv []float32
				for i, v := range s {
					if !math.IsInf(float64(v), -1) {
						gi = append(gi, int64(i))
						gv = append(gv, v)
					}
				}
				wi, wv := idx[ptr[step]:ptr[step+1]], val[ptr[step]:ptr[step+1]]
				if !slices.Equal(gi, wi) {
					t.Errorf("step %d: %d tokens kept, want %d", step, len(gi), len(wi))
					return
				}
				d, sc := maxDiff(gv, wv)
				worst, rel = max(worst, d), max(rel, d/max(1, sc))
				if a, b := slices.Index(gv, slices.Max(gv)), slices.Index(wv, slices.Max(wv)); a != b {
					t.Errorf("step %d: argmax %d, want %d", step, gi[a], wi[b])
				}
			}
			got, err := ar.Generate(r.i64(t, name+".ids"), r.i64(t, name+".uids"), o)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(toks) {
				t.Fatalf("%d tokens, want %d", len(got), len(toks))
			}
			t.Logf("%d steps, kept scores: max |diff| %.3g, relative to the step's largest |score| %.3g", len(toks), worst, rel)
			if rel > 1e-5 {
				t.Errorf("relative max |diff| %.3g", rel)
			}
		})
	}
}

// TestEmu35ImageTiny decodes the generated images as decode_image does:
// the grid, the vision tokenizer, and the uint8 conversion.
func TestEmu35ImageTiny(t *testing.T) {
	r := loadEmu35Ref(t)
	vq, err := models.LoadEmu35VQ(filepath.Join(emu35Dir, "vq"), device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"t2i", "x2i"} {
		codes, h, w, err := models.Emu35Grid(r.i64(t, name+".tokens"))
		if err != nil {
			t.Fatal(err)
		}
		x, err := vq.Decode(codes, h, w)
		if err != nil {
			t.Fatal(err)
		}
		emu35Close(t, name+" image", tensor.MustSlice[float32](x), r.f32(t, name+".image"), 1e-5)
		img, err := Emu35Pixels(r.get(t, name+".image"))
		if err != nil {
			t.Fatal(err)
		}
		want := tensor.MustSlice[uint8](r.get(t, name+".png")) // (H, W, 3)
		b := img.Bounds()
		for y := range b.Dy() {
			for xx := range b.Dx() {
				c := img.RGBAAt(xx, y)
				i := (y*b.Dx() + xx) * 3
				if c.R != want[i] || c.G != want[i+1] || c.B != want[i+2] {
					t.Fatalf("%s pixel (%d, %d) %v, want %v", name, xx, y, c, want[i:i+3])
				}
			}
		}
	}
}

// emu35TokenizerDir is a folder with the release's emu3.tiktoken (2.6 MB,
// not kept here); the tokenizer and prompt tests skip without it.
func emu35TokenizerDir(t *testing.T) string {
	d := os.Getenv("LIGHT_EMU35_TOKENIZER")
	if d == "" {
		t.Skip("LIGHT_EMU35_TOKENIZER (a folder with emu3.tiktoken) not set")
	}
	return d
}

// TestEmu35Prompts builds the t2i and x2i prompts from text and the
// reference image (Pillow's bicubic resize, the encoder) as the release
// does, with the real tokenizer, and checks the tokenizer on other text.
func TestEmu35Prompts(t *testing.T) {
	tokDir := emu35TokenizerDir(t)
	r := loadEmu35Ref(t)
	repo := emu35TinyRepo(t)
	raw, err := os.ReadFile(filepath.Join(tokDir, "emu3.tiktoken"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "emu3.tiktoken"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := LoadEmu35(repo, filepath.Join(emu35Dir, "vq"), device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range r.Tokenizer {
		if strings.Contains(c.Text, "<|visual token") {
			continue // codes typed as text are not parsed (Light builds image tokens itself)
		}
		ids := p.Tok.Encode(c.Text)
		got := make([]int64, len(ids))
		for i, v := range ids {
			got[i] = int64(v)
		}
		if !slices.Equal(got, c.IDs) {
			t.Errorf("tokenize %q:\n got %v\nwant %v", c.Text, got, c.IDs)
		}
	}
	cond, unc := p.prompts(r.Runs["t2i"].Question, nil)
	ids := r.i64(t, "t2i.ids")
	if !slices.Equal(cond, ids[:len(ids)-1]) || !slices.Equal(unc, r.i64(t, "t2i.uids")) {
		t.Errorf("t2i prompts differ:\n got %v\n     %v\nwant %v\n     %v", cond, unc, ids, r.i64(t, "t2i.uids"))
	}
	src := r.get(t, "ref.src") // (50, 70, 3)
	H, W := src.Dim(0), src.Dim(1)
	sv := tensor.MustSlice[uint8](src)
	img := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range H * W {
		img.SetRGBA(i%W, i/W, color.RGBA{sv[3*i], sv[3*i+1], sv[3*i+2], 255})
	}
	x2i := r.Runs["x2i"]
	toks, err := p.ImageTokens(img, x2i.ImageArea)
	if err != nil {
		t.Fatal(err)
	}
	cond, unc = p.prompts(x2i.Question, toks)
	ids = r.i64(t, "x2i.ids")
	if !slices.Equal(cond, ids[:len(ids)-1]) || !slices.Equal(unc, r.i64(t, "x2i.uids")) {
		t.Errorf("x2i prompts differ:\n got %v\n     %v\nwant %v\n     %v", cond, unc, ids, r.i64(t, "x2i.uids"))
	}
	// the whole pipeline once (Light's own draws)
	out, err := p.Generate(Emu35Request{Prompt: "a cat", Width: 48, Height: 32, Seed: 1, startImage: true})
	if err != nil {
		t.Fatal(err)
	}
	if b := out.Bounds(); b.Dx() != 48 || b.Dy() != 32 {
		t.Errorf("image %v, want 48 x 32", b)
	}
}
