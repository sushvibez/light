package cli

import (
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/tensor"
)

// light tryon on the tiny SegFormer (models/testdata/segformer-tiny, whose
// random weights call the image's lower part Pants, a clothes class) and the
// tiny FLUX.2 klein pipeline with its LoRA: the clothes are greyed out (and
// widened), the edit starts with [person, garment, garment] and stops at
// the tiny text encoder as the other klein CLI tests do. -mask replaces
// the parser. Also fitSize and dilate.
func TestTryOnTiny(t *testing.T) {
	testfix.Need(t)
	if w, h := fitSize(800, 1200, 1024); w != 688 || h != 1024 {
		t.Errorf("fitSize: %dx%d", w, h)
	}
	m := make([]bool, 25)
	m[12] = true
	n := 0
	for _, v := range dilate(m, 5, 5, 1) {
		if v {
			n++
		}
	}
	if n != 9 {
		t.Errorf("dilate: %d pixels", n)
	}

	tok, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	dir := testtmp.Dir(t)
	dd, md := "../diffusion/testdata/", "../models/testdata/"
	pipe := filepath.Join(dir, "flux2")
	copyTree(t, dd+"flux2-tiny-pipe", pipe)
	b, err := os.ReadFile(tok)
	if err != nil {
		t.Fatal(err)
	}
	os.MkdirAll(filepath.Join(pipe, "tokenizer"), 0o755)
	if err := os.WriteFile(filepath.Join(pipe, "tokenizer", "tokenizer.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	person := md + "segformer-tiny/image.png"
	agn := filepath.Join(dir, "agnostic.png")
	grey := func() float64 {
		img, err := engine.LoadImage(agn)
		if err != nil {
			t.Fatal(err)
		}
		bb := img.Bounds()
		g := 0
		for y := bb.Min.Y; y < bb.Max.Y; y++ {
			for x := bb.Min.X; x < bb.Max.X; x++ {
				if c := color.RGBAModel.Convert(img.At(x, y)).(color.RGBA); c.R == 128 && c.G == 128 && c.B == 128 {
					g++
				}
			}
		}
		return float64(g) / float64(bb.Dx()*bb.Dy())
	}
	run := func(extra ...string) error {
		args := append([]string{"-device", "cpu", "-steps", "1", "-size", "64", "-o", filepath.Join(dir, "out.png"),
			"-repo", pipe, "-lora", dd + "flux2-tiny-lora/bfl.safetensors", "-agnostic", agn}, extra...)
		return cmdTryOn(append(args, person, dd+"flux2-ref.png"))
	}
	err = run("-parser", md+"segformer-tiny")
	if err == nil || strings.Contains(err.Error(), "lora") || strings.Contains(err.Error(), "clothes") {
		t.Errorf("tryon: %v (want only the tiny encoder's error)", err)
	}
	// The parser's Pants are 3105 of 4480 pixels (69%); widened by 2.
	if g := grey(); g < 0.69 || g > 0.9 {
		t.Errorf("greyed %.2f of the person", g)
	}
	// -part: the tiny parser finds only Pants, so a top has nothing to
	// replace and a bottom no top to keep.
	if err := run("-parser", md+"segformer-tiny", "-part", "top"); err == nil || !strings.Contains(err.Error(), "no clothes to replace") {
		t.Errorf("-part top: %v", err)
	}
	if err := run("-parser", md+"segformer-tiny", "-part", "bottom"); err == nil || !strings.Contains(err.Error(), "other clothes were not found") {
		t.Errorf("-part bottom: %v", err)
	}
	if err := run("-part", "shoes"); err == nil || !strings.Contains(err.Error(), "top or bottom") {
		t.Errorf("-part shoes: %v", err)
	}
	if err := run("-part", "top", "-length", "ankle"); err == nil || !strings.Contains(err.Error(), "hip, thigh, knee") {
		t.Errorf("-length ankle: %v", err)
	}
	if err := run("-length", "knee"); err == nil || !strings.Contains(err.Error(), "-part top") {
		t.Errorf("-length without -part top: %v", err)
	}
	// -model catvton: klein's -repo / -lora are refused (run passes both).
	if err := run("-model", "catvton"); err == nil || !strings.Contains(err.Error(), "is for -model klein") {
		t.Errorf("catvton with -repo: %v", err)
	}
	if err := cmdTryOn([]string{"-model", "catvton", person, dd + "flux2-ref.png", dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "one garment") {
		t.Errorf("catvton with two garments: %v", err)
	}
	// -model leffa: one garment; -densepose / -ref-once are Leffa's only.
	if err := cmdTryOn([]string{"-model", "leffa", person, dd + "flux2-ref.png", dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "one garment") {
		t.Errorf("leffa with two garments: %v", err)
	}
	if err := cmdTryOn([]string{"-model", "catvton", "-densepose", person, person, dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "-densepose is for -model leffa") {
		t.Errorf("catvton with -densepose: %v", err)
	}
	if err := cmdTryOn([]string{"-weights", "viton_hd", person, dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "-weights is for") {
		t.Errorf("klein with -weights: %v", err)
	}
	// -model stableviton needs -densepose (shared with leffa: the same map).
	if err := cmdTryOn([]string{"-model", "stableviton", person, dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "-densepose") {
		t.Errorf("stableviton without -densepose: %v", err)
	}
	if err := run("-densepose", person); err == nil || !strings.Contains(err.Error(), "-densepose is for -model leffa, stableviton, idm-vton and catv2ton") {
		t.Errorf("-densepose with klein: %v", err)
	}
	// -model idm-vton needs -densepose too; -desc / -bf16 are its own and
	// FitDiT's -pose (a DWPose skeleton) is not for it.
	if err := cmdTryOn([]string{"-model", "idm-vton", person, dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "needs -densepose") {
		t.Errorf("idm-vton without -densepose: %v", err)
	}
	if err := cmdTryOn([]string{"-model", "idm-vton", "-densepose", person, "-pose", person, person, dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "-pose is for -model fitdit") {
		t.Errorf("idm-vton with -pose: %v", err)
	}
	if err := cmdTryOn([]string{"-model", "idm-vton", "-densepose", person, "-weights", "viton_hd", person, dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "-weights is for") {
		t.Errorf("idm-vton with -weights: %v", err)
	}
	if err := cmdTryOn([]string{"-model", "idm-vton", "-densepose", person, person, dd + "flux2-ref.png", dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "one garment") {
		t.Errorf("idm-vton with two garments: %v", err)
	}
	if err := run("-desc", "a shirt"); err == nil || !strings.Contains(err.Error(), "-desc is for -model idm-vton") {
		t.Errorf("-desc with klein: %v", err)
	}
	if err := cmdTryOn([]string{"-model", "leffa", "-bf16", person, dd + "flux2-ref.png"}); err == nil || !strings.Contains(err.Error(), "-bf16 is for -model idm-vton") {
		t.Errorf("-bf16 with leffa: %v", err)
	}
	// -model catv2ton: a person video and one garment; its video flags are
	// its own, other models' flags are refused (-repaint is shared with
	// stableviton, -densepose and -weights with the image models).
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-model", "catv2ton", person, dd + "flux2-ref.png", dd + "flux2-ref.png"}, "a person video and one garment"},
		{[]string{"-model", "catv2ton", "-ckpt", "x.ckpt", person, dd + "flux2-ref.png"}, "-ckpt is not for -model catv2ton"},
		{[]string{"-model", "catv2ton", "-pose", person, person, dd + "flux2-ref.png"}, "-pose is not for -model catv2ton"},
		{[]string{"-model", "catv2ton", "-desc", "a shirt", person, dd + "flux2-ref.png"}, "-desc is not for -model catv2ton"},
		{[]string{"-model", "catv2ton", "-size", "512", person, dd + "flux2-ref.png"}, "-size is not for -model catv2ton"},
		{[]string{"-model", "catv2ton", "-weights", "viton_hd", person, dd + "flux2-ref.png"}, "512-64K"},
		{[]string{"-frames", "16", person, dd + "flux2-ref.png"}, "are for -model catv2ton"},
		{[]string{"-model", "stableviton", "-densepose", person, "-no-adacn", person, dd + "flux2-ref.png"}, "are for -model catv2ton"},
		{[]string{"-model", "leffa", "-repaint", person, dd + "flux2-ref.png"}, "-repaint is for -model stableviton and catv2ton"},
	} {
		if err := cmdTryOn(c.args); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: %v, want %q", c.args, err, c.want)
		}
	}
	// cropKept: the box around the kept pixels plus a tenth, the rest white.
	src := image.NewRGBA(image.Rect(0, 0, 40, 40))
	kept := make([]bool, 40*40)
	for y := 10; y < 30; y++ {
		for x := 15; x < 25; x++ {
			kept[y*40+x] = true
			src.SetRGBA(x, y, color.RGBA{200, 10, 10, 255})
		}
	}
	src.SetRGBA(14, 9, color.RGBA{0, 0, 255, 255}) // inside the margin, not kept
	c := cropKept(src, kept, 40, 40)
	if cb := c.Bounds(); cb.Dx() != 14 || cb.Dy() != 24 {
		t.Errorf("cropKept: %v", cb)
	}
	if r := color.RGBAModel.Convert(c.At(1, 1)).(color.RGBA); r != (color.RGBA{255, 255, 255, 255}) {
		t.Errorf("cropKept: an unkept pixel is %v, want white", r)
	}
	if r := color.RGBAModel.Convert(c.At(7, 12)).(color.RGBA); r != (color.RGBA{200, 10, 10, 255}) {
		t.Errorf("cropKept centre %v", r)
	}
	// A mask of the top half instead.
	mask := filepath.Join(dir, "mask.png")
	img, err := engine.LoadImage(person)
	if err != nil {
		t.Fatal(err)
	}
	mw, mh := img.Bounds().Dx(), img.Bounds().Dy()
	half := make([]bool, mw*mh)
	for i := range mw * mh / 2 {
		half[i] = true
	}
	if err := writePNG(mask, maskImage(half, mw, mh)); err != nil {
		t.Fatal(err)
	}
	if err := run("-mask", mask, "-grow", "1"); err == nil || strings.Contains(err.Error(), "mask") {
		t.Errorf("tryon -mask: %v", err)
	}
	if g := grey(); g < 0.5 || g > 0.55 {
		t.Errorf("-mask greyed %.2f of the person", g)
	}
}

func maskImage(m []bool, w, h int) *image.Gray {
	g := image.NewGray(image.Rect(0, 0, w, h))
	for i, v := range m {
		if v {
			g.Pix[i] = 255
		}
	}
	return g
}

// light tryon -model omnitry on the tiny Fill pipeline with the tiny
// OmniTry pair (diffusion/testdata, scripts/verify/ref_omnitry.py): the
// picture equals the pipeline's own run on the demo-prepared inputs.
func TestTryOnOmniTryTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	dd := "../diffusion/testdata/"
	pipe := filepath.Join(dir, "fill")
	copyTree(t, dd+"flux-fill-tiny-pipe", pipe)
	for _, c := range []string{"text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2"} {
		copyTree(t, dd+"flux-tiny-pipe/"+c, filepath.Join(pipe, c))
	}
	lora := dd + "omnitry-tiny-lora.safetensors"
	person, garment := dd+"flux2-ref.png", dd+"omnitry-garment.png"
	out := filepath.Join(dir, "out.png")
	base := []string{"-model", "omnitry", "-device", "cpu", "-steps", "2", "-seed", "5", "-o", out, "-repo", pipe, "-lora", lora}
	if err := cmdTryOn(append(append([]string{}, base...), person, garment)); err == nil || !strings.Contains(err.Error(), "-class") {
		t.Errorf("no -class: %v", err)
	}
	if err := cmdTryOn(append(append([]string{}, base...), "-class", "dress", "-mask", person, person, garment)); err == nil {
		t.Error("-mask with omnitry accepted")
	}
	if err := cmdTryOn(append(append([]string{}, base...), "-class", "dress", person, garment)); err != nil {
		t.Fatal(err)
	}
	got, err := engine.LoadImage(out)
	if err != nil {
		t.Fatal(err)
	}
	pi, err := engine.LoadImage(person)
	if err != nil {
		t.Fatal(err)
	}
	gi, err := engine.LoadImage(garment)
	if err != nil {
		t.Fatal(err)
	}
	p, err := diffusion.LoadFluxOpts(pipe, device.CPU(), diffusion.FluxLoadOptions{PairLoRA: lora})
	if err != nil {
		t.Fatal(err)
	}
	pp := diffusion.OmniTryPerson(pi)
	W, H := pp.Bounds().Dx(), pp.Bounds().Dy()
	res, err := p.Generate(diffusion.FluxOptions{Prompt: diffusion.OmniTryPrompts["dress"], Width: W, Height: H, Steps: 2, Guidance: 30, Seed: 5,
		Garment: diffusion.OmniTryCanvas(gi, W, H), Img2Img: diffusion.Img2Img{Image: pp, Strength: 1}})
	if err != nil {
		t.Fatal(err)
	}
	want, err := res.Image.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	px := tensor.MustSlice[float32](want)
	b := got.Bounds()
	if b.Dx() != W || b.Dy() != H {
		t.Fatalf("output %dx%d, want %dx%d", b.Dx(), b.Dy(), W, H)
	}
	md := 0.0
	for y := range H {
		for x := range W {
			c := color.RGBAModel.Convert(got.At(b.Min.X+x, b.Min.Y+y)).(color.RGBA)
			for ch, v := range []uint8{c.R, c.G, c.B} {
				md = math.Max(md, math.Abs(float64(v)/255-float64(px[ch*W*H+y*W+x])))
			}
		}
	}
	if md > 2.0/255 { // 8-bit rounding
		t.Errorf("the command's picture differs from the pipeline's by %.4f", md)
	}
}

func TestTryOnLongTops(t *testing.T) {
	shape := func(gw, gh int) image.Image {
		im := image.NewNRGBA(image.Rect(0, 0, 100, 140))
		for y := range 140 {
			for x := range 100 {
				c := color.NRGBA{250, 250, 250, 255}
				if x >= 50-gw/2 && x < 50+gw/2 && y >= 70-gh/2 && y < 70+gh/2 {
					c = color.NRGBA{150, 20, 40, 255}
				}
				im.Set(x, y, c)
			}
		}
		return im
	}
	for _, c := range []struct {
		w, h int
		want string
	}{{80, 70, "hip"}, {60, 84, "thigh"}, {50, 120, "knee"}} {
		if got := garmentLength(shape(c.w, c.h)); got != c.want {
			t.Errorf("%dx%d garment: %s, want %s", c.w, c.h, got, c.want)
		}
	}
	// Bottoms on rows 10-29 (legs at x 2-3 and 6-7), the top above them.
	w, h := 10, 30
	clothes, kept := make([]bool, w*h), make([]bool, w*h)
	for y := range 10 {
		for x := 2; x < 8; x++ {
			clothes[y*w+x] = true
		}
	}
	for y := 10; y < 30; y++ {
		for _, x := range []int{2, 3, 6, 7} {
			kept[y*w+x] = true
		}
	}
	if n := coverBottoms(clothes, kept, w, h, 0); n != 0 {
		t.Errorf("hip length added %d", n)
	}
	n := coverBottoms(clothes, kept, w, h, 0.5)
	// Rows 10 to 20 (10 + 0.5 x 19, rounded), x 2-7 each: 11 rows x 6.
	if n != 66 || !clothes[20*w+4] || clothes[21*w+2] {
		t.Errorf("knee length: %d added; row 20 gap %v, row 21 %v", n, clothes[20*w+4], clothes[21*w+2])
	}
}
