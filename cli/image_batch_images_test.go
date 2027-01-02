package cli

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
)

// runBatch runs light image -batch with a CSV of the given text and checks
// the pipeline loaded once.
func runBatch(t *testing.T, csvText string, args ...string) string {
	t.Helper()
	csv := filepath.Join(testtmp.Dir(t), "rows.csv")
	if err := os.WriteFile(csv, []byte(csvText), 0o644); err != nil {
		t.Fatal(err)
	}
	defer func(w io.Writer) { imageMsg = w }(imageMsg)
	var msg bytes.Buffer
	imageMsg = &msg
	loads := imageLoads
	n := len(args)
	if err := cmdImage(append(append(append([]string{}, args[:n-1]...), "-batch", csv), args[n-1])); err != nil {
		t.Fatalf("%v\n%s", err, msg.String())
	}
	if imageLoads != loads+1 {
		t.Errorf("the batch loaded the pipeline %d times", imageLoads-loads)
	}
	return msg.String()
}

// light image -batch's image and strength columns on the tiny Z-Image
// pipeline: each row's init image (and strength) is the row's, or the
// flags' when the cell is empty, with one model load, and each row's image
// equals the one-shot run with those flags.
func TestImageBatchTinyZImageImages(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	tok, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	pipe := filepath.Join(dir, "zimage")
	copyTree(t, testfix.Path("../diffusion/testdata/zimage-tiny-pipe"), pipe)
	if err := os.MkdirAll(filepath.Join(pipe, "tokenizer"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pipe, "tokenizer", "tokenizer.json"), readFile(t, tok), 0o644); err != nil {
		t.Fatal(err)
	}
	a, b, c := "../diffusion/testdata/flux2-ref.png", "../models/testdata/sd-edit-init.png", "../diffusion/testdata/sd3-init.png"
	flags := []string{"-device", "cpu", "-steps", "4", "-width", "64", "-height", "32", "-seed", "5"} // 4 steps: at strength 0.6 the first is skipped, so the image counts
	with := func(extra ...string) []string { return append(append([]string{}, flags...), extra...) }
	out := filepath.Join(dir, "z.png")
	runBatch(t, "prompt,image,strength\n"+
		tinyPrompt+","+a+",\n"+
		tinyPrompt+","+b+",0.5\n"+
		tinyPrompt+",,\n", with("-image", c, "-o", out, pipe)...)
	stem := strings.TrimSuffix(out, ".png")
	var got [][]byte
	for i, args := range [][]string{
		with("-image", a, pipe, tinyPrompt),
		with("-image", b, "-strength", "0.5", pipe, tinyPrompt),
		with("-image", c, pipe, tinyPrompt),
	} {
		g := readFile(t, stem+"_00"+string(rune('1'+i))+".png")
		if want := oneShot(t, filepath.Join(dir, "want.png"), args...); !bytes.Equal(g, want) {
			t.Errorf("row %d differs from the one-shot run %v", i+1, args)
		}
		got = append(got, g)
	}
	if bytes.Equal(got[0], got[1]) || bytes.Equal(got[0], got[2]) || bytes.Equal(got[1], got[2]) {
		t.Error("the rows' init images do not change the tiny image")
	}
	// Two images in a row: refused before the model loads.
	csv := filepath.Join(dir, "bad.csv")
	os.WriteFile(csv, []byte("prompt,image\nx,"+a+";"+b+"\n"), 0o644)
	loads := imageLoads
	if err := cmdImage(with("-batch", csv, pipe)); err == nil || !strings.Contains(err.Error(), "at most 1 image") || imageLoads != loads {
		t.Errorf("two init images: %v (loads %d)", err, imageLoads-loads)
	}
}

// light image -batch's image column on the tiny FLUX.2 klein pipeline: one
// reference image, two (separated by ;), none (text-to-image, no -image
// flag) and a reference with a strength (the init image), with one model
// load; each row's image equals the one-shot run with the same -image
// (and -strength) flags.
func TestImageBatchTinyFlux2Images(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	pipe := tinyFlux2(t, dir)
	a, b := "../diffusion/testdata/flux2-ref.png", "../models/testdata/sd-edit-init.png"
	flags := []string{"-device", "cpu", "-steps", "2", "-width", "32", "-height", "32", "-guidance", "3", "-seed", "4", "-text-layers", "1,2,3"}
	with := func(extra ...string) []string { return append(append([]string{}, flags...), extra...) }
	out := filepath.Join(dir, "f.png")
	msg := runBatch(t, "prompt,images,strength\n"+
		tinyPrompt+","+a+",\n"+
		tinyPrompt+",\" "+a+" ; "+b+"; \",\n"+
		tinyPrompt+",,\n"+
		tinyPrompt+","+a+",0.5\n", with("-o", out, pipe)...)
	if !strings.Contains(msg, "[4/4] "+tinyPrompt) {
		t.Errorf("no progress line for the fourth row:\n%s", msg)
	}
	stem := strings.TrimSuffix(out, ".png")
	var got [][]byte
	for i, args := range [][]string{
		with("-image", a, pipe, tinyPrompt),
		with("-image", a, "-image", b, pipe, tinyPrompt),
		with(pipe, tinyPrompt),
		with("-image", a, "-strength", "0.5", pipe, tinyPrompt),
	} {
		g := readFile(t, stem+"_00"+string(rune('1'+i))+".png")
		if want := oneShot(t, filepath.Join(dir, "want.png"), args...); !bytes.Equal(g, want) {
			t.Errorf("row %d differs from the one-shot run %v", i+1, args)
		}
		got = append(got, g)
	}
	for i := range got {
		for j := i + 1; j < len(got); j++ {
			if bytes.Equal(got[i], got[j]) {
				t.Errorf("rows %d and %d give the same image", i+1, j+1)
			}
		}
	}
}

// light image -batch's mask column on the tiny SD 1.5 pipeline: a row with
// a mask inpaints at the inpainting default strength (no -strength), a row
// without one is image-to-image at -strength's default, as the flags are.
func TestImageBatchTinySDMask(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	md := "../models/testdata/"
	pipe, init, mask := testfix.Path(md+"sd-tiny-pipe"), md+"sd-edit-init.png", md+"sd-edit-mask.png"
	flags := []string{"-device", "cpu", "-steps", "2", "-seed", "3"}
	with := func(extra ...string) []string { return append(append([]string{}, flags...), extra...) }
	out := filepath.Join(dir, "m.png")
	runBatch(t, "prompt,image,mask\n"+
		tinyPrompt+","+init+","+mask+"\n"+
		tinyPrompt+","+init+",\n", with("-o", out, pipe)...)
	stem := strings.TrimSuffix(out, ".png")
	for i, args := range [][]string{
		with("-image", init, "-mask", mask, pipe, tinyPrompt),
		with("-image", init, pipe, tinyPrompt),
	} {
		if got, want := readFile(t, stem+"_00"+string(rune('1'+i))+".png"), oneShot(t, filepath.Join(dir, "want.png"), args...); !bytes.Equal(got, want) {
			t.Errorf("row %d differs from the one-shot run %v", i+1, args)
		}
	}
	if bytes.Equal(readFile(t, stem+"_001.png"), readFile(t, stem+"_002.png")) {
		t.Error("the mask does not change the tiny image")
	}
}

// The image, mask and strength columns: ; separates files (spaces and
// empty parts dropped), images is another name for image, empty cells are
// nil (the flags'), and missing files and strengths outside (0, 1] are
// errors before a model loads.
func TestReadBatchCSVImages(t *testing.T) {
	dir := testtmp.Dir(t)
	a, b := filepath.Join(dir, "a.png"), filepath.Join(dir, "b b.png")
	for _, p := range []string{a, b} {
		os.WriteFile(p, []byte("x"), 0o644)
	}
	csv := filepath.Join(dir, "p.csv")
	os.WriteFile(csv, []byte("Images,prompt,Mask,strength\n"+
		a+",one,,\n"+
		"\""+a+" ;; "+b+" ;\",two,"+b+",0.25\n"+
		",three,,1\n"), 0o644)
	rows, parts, err := readBatchCSV(csv, ", ")
	if err != nil || len(rows) != 3 || strings.Join(parts, "|") != "prompt" {
		t.Fatalf("%v %+v %v", err, rows, parts)
	}
	if r := rows[0]; len(r.images) != 1 || r.images[0] != a || r.mask != "" || r.strength != nil {
		t.Errorf("row 1: %+v", r)
	}
	if r := rows[1]; strings.Join(r.images, "|") != a+"|"+b || r.mask != b || r.strength == nil || *r.strength != 0.25 {
		t.Errorf("row 2: %+v", r)
	}
	if r := rows[2]; r.images != nil || r.strength == nil || *r.strength != 1 {
		t.Errorf("row 3: %+v", r)
	}
	for _, c := range []struct{ text, want string }{
		{"prompt,image\nx," + filepath.Join(dir, "missing.png") + "\n", "no image file"},
		{"prompt,image\nx," + a + ";" + filepath.Join(dir, "missing.png") + "\n", "no image file"},
		{"prompt,mask\nx," + filepath.Join(dir, "missing.png") + "\n", "no image file"},
		{"prompt,strength\nx,0\n", "0 < strength <= 1"},
		{"prompt,strength\nx,1.5\n", "0 < strength <= 1"},
		{"prompt,strength\nx,half\n", "not a valid number"},
	} {
		os.WriteFile(csv, []byte(c.text), 0o644)
		if _, _, err := readBatchCSV(csv, ", "); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%q: %v, want %q", c.text, err, c.want)
		}
	}
}

// checkBatchImages: what each pipeline class takes from the image, mask
// and strength cells, counted with the -image flags for empty cells.
func TestCheckBatchImages(t *testing.T) {
	half := 0.5
	img, two := []string{"a.png"}, []string{"a.png", "b.png"}
	for _, c := range []struct {
		class      string
		row        batchRow
		flagImages int
		strength   bool
		want       string // "": accepted
	}{
		{"ZImagePipeline", batchRow{images: img, strength: &half}, 0, false, ""},
		{"ZImagePipeline", batchRow{images: two}, 0, false, "at most 1"},
		{"ZImagePipeline", batchRow{}, 2, false, "at most 1"},
		{"ZImagePipeline", batchRow{images: img, mask: "m.png"}, 0, false, "no mask"},
		{"ZImagePipeline", batchRow{strength: &half}, 0, false, "needs an image"},
		{"ZImagePipeline", batchRow{strength: &half}, 1, false, ""},
		{"Flux2KleinPipeline", batchRow{images: two}, 0, false, ""},
		{"Flux2KleinPipeline", batchRow{images: two, strength: &half}, 0, false, "one image"},
		{"Flux2KleinPipeline", batchRow{images: two}, 0, true, "one image"},
		{"Flux2KleinPipeline", batchRow{}, 0, false, ""},
		{"Flux3ModularPipeline", batchRow{images: img, strength: &half}, 0, false, "no strength"},
		{diffusion.MiniMaxH3ImageClass, batchRow{images: two}, 0, false, ""},
		{diffusion.GLMImageClass, batchRow{images: append(two, "c.png", "d.png")}, 0, false, ""},
		{"QwenImageEditPlusPipeline", batchRow{images: two}, 0, false, ""},
		{"QwenImageEditPlusPipeline", batchRow{}, 0, false, "needs 1 to 3"},
		{"QwenImageEditPlusPipeline", batchRow{}, 1, false, ""},
		{"QwenImageEditPlusPipeline", batchRow{images: append(two, "c.png", "d.png")}, 0, false, "at most 3"},
		{"StableDiffusionXLPipeline", batchRow{images: img, mask: "m.png"}, 0, false, ""},
		{"StableDiffusionInpaintPipeline", batchRow{mask: "m.png"}, 1, false, ""},
		{"StableDiffusionPipeline", batchRow{mask: "m.png"}, 0, false, "needs an image"},
		{"FluxFillPipeline", batchRow{images: img, mask: "m.png", strength: &half}, 0, false, ""},
		{"StableDiffusion3Pipeline", batchRow{images: img, mask: "m.png"}, 0, false, "no mask"},
		{"Krea2Pipeline", batchRow{images: img}, 0, false, "takes no image"},
		{diffusion.MingImageClass, batchRow{strength: &half}, 0, false, "takes no image"},
		{"Krea2Pipeline", batchRow{}, 0, false, ""},
	} {
		c.row.prompt = "p"
		ok := batchRow{prompt: "ok", images: img}
		if c.class == "Krea2Pipeline" || c.class == diffusion.MingImageClass {
			ok.images = nil
		}
		err := checkBatchImages(c.class, []batchRow{ok, c.row}, c.flagImages, c.strength)
		switch {
		case c.want == "" && err != nil:
			t.Errorf("%s %+v: %v", c.class, c.row, err)
		case c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want) || !strings.Contains(err.Error(), `row 2 ("p")`)):
			t.Errorf("%s %+v: %v, want %q in row 2", c.class, c.row, err, c.want)
		}
	}
}
