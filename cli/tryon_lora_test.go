package cli

import (
	"image"
	"image/color"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/internal/testtmp"
)

// light tryon -model klein9b-fal / klein9b-avisw / qwen-edit-tryon: the
// flags each refuses, the garment counts, the cards' defaults in the
// arguments handed to light image, and Qwen's stitched picture. Nothing is
// downloaded: every case stops before the pipeline loads.
func TestTryOnLoRAModels(t *testing.T) {
	dir := testtmp.Dir(t)
	solid := func(name string, w, h int, c color.RGBA) string {
		im := image.NewRGBA(image.Rect(0, 0, w, h))
		for i := 0; i < len(im.Pix); i += 4 {
			im.Pix[i], im.Pix[i+1], im.Pix[i+2], im.Pix[i+3] = c.R, c.G, c.B, 255
		}
		p := filepath.Join(dir, name)
		if err := writePNG(p, im); err != nil {
			t.Fatal(err)
		}
		return p
	}
	red, green, blue := color.RGBA{255, 0, 0, 255}, color.RGBA{0, 255, 0, 255}, color.RGBA{0, 0, 255, 255}
	person := solid("person.png", 200, 300, red)
	top := solid("top.png", 100, 100, green)
	bottom := solid("bottom.png", 100, 100, blue)

	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-model", "klein9b-fal", "-mask", person, person, top}, "-mask is not for -model klein9b-fal"},
		{[]string{"-model", "klein9b-avisw", "-part", "top", person, top}, "-part is not for"},
		{[]string{"-model", "klein9b-fal", "-class", "dress", person, top}, "-class is not for"},
		{[]string{"-model", "klein9b-fal", person, top, bottom, top}, "1 to 2 garments"},
		{[]string{"-model", "klein9b-fal", person}, "1 to 2 garments"},
		{[]string{"-model", "qwen-edit-tryon", person, top, top, top, top, top}, "1 to 4 garments"},
		{[]string{"-model", "qwen-edit-tryon", "-size", "512", person, top}, "-size is not for"},
		{[]string{"-model", "qwen-edit-tryon", "-agnostic", "a.png", person, top}, "-agnostic is not for"},
		{[]string{"-model", "qwen-edit-tryon", "-densepose", person, person, top}, "-densepose is not for"},
		{[]string{"-model", "klein9b-fal", "-pose", person, person, top}, "-pose is not for"},
		{[]string{"-model", "klein9b-fal", "-ref-once", person, top}, "-ref-once is not for"},
		{[]string{"-model", "qwen-edit-tryon", "-clip", "x", person, top}, "-clip is not for"},
		{[]string{"-model", "klein9b-fal", "-weights", "viton_hd", person, top}, "-weights is not for"},
		{[]string{"-model", "qwen-edit-tryon", "-ckpt", "x.ckpt", person, top}, "-ckpt is for -model stableviton"},
		{[]string{"-subject", "woman", person, top}, "-subject is for"},
		{[]string{"-model", "fitdit", "-subject", "woman", person, top}, "-subject is for"},
		{[]string{"-model", "klein9b", person, top}, "klein9b-fal"},
	} {
		if err := cmdTryOn(c.args); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: %v, want %q", c.args, err, c.want)
		}
	}

	// The cards' settings.
	fal, avisw, qwen := tryonLoRAModels["klein9b-fal"], tryonLoRAModels["klein9b-avisw"], tryonLoRAModels["qwen-edit-tryon"]
	if fal.repo != "black-forest-labs/FLUX.2-klein-base-9B" || fal.steps != 28 || fal.guidance != 2.5 ||
		!strings.HasPrefix(fal.lora, "fal/flux-klein-9b-virtual-tryon-lora/") || !strings.HasPrefix(avisw.lora, "avisw/") || avisw.repo != fal.repo {
		t.Errorf("klein9b: %+v / %+v", fal, avisw)
	}
	if qwen.repo != "Qwen/Qwen-Image-Edit" || qwen.steps != 30 || qwen.guidance != 2.5 || !qwen.qwen {
		t.Errorf("qwen-edit-tryon: %+v", qwen)
	}

	// klein9b: [person, top, bottom] as photographed, 28 steps at CFG 2.5,
	// the person's shape at -size; one garment fills both slots.
	args, err := tryonLoRAImageArgs(fal, person, []string{top, bottom}, "o.png", "", "7", 1024, 0, 0, dir)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"-image", person, "-image", top, "-image", bottom, "-width", "688", "-height", "1024", "-guidance", "2.5",
		"-o", "o.png", "-steps", "28", "-seed", "7"}
	if !slices.Equal(args, want) {
		t.Errorf("klein9b args %q, want %q", args, want)
	}
	args, err = tryonLoRAImageArgs(fal, person, []string{top}, "o.png", "cpu", "", 512, 4, 4, dir)
	if err != nil {
		t.Fatal(err)
	}
	want = []string{"-image", person, "-image", top, "-image", top, "-width", "336", "-height", "512", "-guidance", "4",
		"-o", "o.png", "-steps", "4", "-device", "cpu"}
	if !slices.Equal(args, want) {
		t.Errorf("klein9b one garment %q, want %q", args, want)
	}

	// qwen-edit-tryon: one stitched picture at 832x1248 (nearest 2:3),
	// 30 steps at true CFG 2.5, shift 3 without the terminal stretch.
	args, err = tryonLoRAImageArgs(qwen, person, []string{top, bottom}, "o.png", "", "", 1024, 0, 0, dir)
	if err != nil {
		t.Fatal(err)
	}
	pic := filepath.Join(dir, "stitched.png")
	want = []string{"-image", pic, "-width", "832", "-height", "1248", "-true-cfg", "2.5", "-shift", "3", "-no-shift-terminal",
		"-o", "o.png", "-steps", "30"}
	if !slices.Equal(args, want) {
		t.Errorf("qwen args %q, want %q", args, want)
	}
	// The person (200x300) on top, the garments' row (200x100 once
	// scaled) below: 3/4 of the height red, then green | blue.
	im, err := engine.LoadImage(pic)
	if err != nil {
		t.Fatal(err)
	}
	if b := im.Bounds(); b.Dx() != 832 || b.Dy() != 1248 {
		t.Fatalf("stitched %v", b)
	}
	at := func(x, y int) color.RGBA { return color.RGBAModel.Convert(im.At(x, y)).(color.RGBA) }
	near := func(a, b color.RGBA) bool {
		d := func(u, v uint8) int { return max(int(u)-int(v), int(v)-int(u)) }
		return d(a.R, b.R) < 8 && d(a.G, b.G) < 8 && d(a.B, b.B) < 8
	}
	for _, p := range []struct {
		x, y int
		want color.RGBA
	}{{416, 400, red}, {200, 1100, green}, {630, 1100, blue}} {
		if got := at(p.x, p.y); !near(got, p.want) {
			t.Errorf("stitched (%d, %d) = %v, want %v", p.x, p.y, got, p.want)
		}
	}

	for _, c := range []struct{ w, h, W, H int }{{200, 300, 832, 1248}, {1000, 1000, 1024, 1024}, {1600, 900, 1392, 752}, {300, 900, 672, 1568}} {
		if W, H := qwenTryOnSize(c.w, c.h); W != c.W || H != c.H {
			t.Errorf("qwenTryOnSize(%d, %d) = %dx%d, want %dx%d", c.w, c.h, W, H, c.W, c.H)
		}
	}
}
