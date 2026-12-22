package cli

import (
	"bytes"
	"errors"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"image/png"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/tensor"
)

// copyTree copies src into dst (dst's existing files win).
func copyTree(t *testing.T, src, dst string) {
	t.Helper()
	// A fixture may be a link into testdata/full; WalkDir does not follow it.
	if real, err := os.Readlink(src); err == nil {
		src = real
	}
	err := filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(src, p)
		q := filepath.Join(dst, rel)
		if _, err := os.Stat(q); err == nil {
			return nil
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(q), 0o755); err != nil {
			return err
		}
		return os.WriteFile(q, b, 0o644)
	})
	if err != nil {
		t.Fatal(err)
	}
}

// light image end to end on the tiny pipelines (CPU, a few steps): SD 1.5
// inpainting and ControlNet, SDXL text-to-image and image-to-image, FLUX.1
// 16-bit sequential, FLUX.1 Fill, a FLUX.1 ControlNet and SD3.5 (with a
// negative prompt and skip-layer guidance; without T5; image-to-image), SDXL and FLUX.1
// (with true CFG) with an IP-Adapter image prompt. Checks that each
// run writes a PNG of the expected size.
func TestImageCommandTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	md, dd := "../models/testdata/", "../diffusion/testdata/"
	// FLUX.1 Fill / ControlNet pipelines: the tiny parts over tiny-flux-pipe.
	fill := filepath.Join(dir, "fill")
	copyTree(t, dd+"flux-fill-tiny-pipe", fill)
	copyTree(t, dd+"flux-tiny-pipe", fill)
	cn := filepath.Join(dir, "fluxcn")
	copyTree(t, dd+"flux-cn-tiny/transformer", filepath.Join(cn, "transformer"))
	copyTree(t, dd+"flux-tiny-pipe", cn)
	for _, c := range []struct {
		name string
		args []string
		w, h int
	}{
		{"sd-inpaint", []string{"-image", md + "sd-edit-init.png", "-mask", md + "sd-edit-mask.png", md + "sd-tiny-pipe"}, 48, 32},
		{"sd-controlnet", []string{"-width", "48", "-height", "32", "-control", md + "sd-edit-control.png",
			"-controlnet", md + "sd-tiny-pipe/controlnet", "-control-scale", "0.8", md + "sd-tiny-pipe"}, 48, 32},
		{"sdxl-t2i", []string{"-width", "48", "-height", "32", md + "sdxl-tiny-pipe"}, 48, 32},
		{"sdxl-i2i", []string{"-image", md + "sd-edit-init.png", "-strength", "0.5", md + "sdxl-tiny-pipe"}, 48, 32},
		{"flux", []string{"-width", "32", "-height", "32", "-guidance", "3.5", dd + "flux-tiny-pipe"}, 32, 32},
		{"flux-fill", []string{"-image", dd + "flux2-ref.png", "-mask", dd + "flux-fill-mask.png", fill}, 80, 64},
		{"flux-controlnet", []string{"-width", "80", "-height", "64", "-control", dd + "flux-cn-control.png",
			"-controlnet", dd + "flux-cn-tiny/controlnet", cn}, 80, 64},
		{"sdxl-ip-adapter", []string{"-width", "48", "-height", "32", "-ip-image", md + "sd-edit-init.png", "-ip-scale", "0.6",
			"-ip-adapter", md + "ip-adapter-tiny/sdxl.safetensors", md + "sdxl-tiny-pipe"}, 48, 32},
		{"flux-ip-adapter", []string{"-width", "32", "-height", "32", "-ip-image", dd + "flux2-ref.png", "-ip-adapter", dd + "flux-ip-tiny.safetensors",
			"-ip-encoder", md + "ip-adapter-tiny/image_encoder", "-true-cfg", "2", cn}, 32, 32},
		{"sd3.5", []string{"-width", "32", "-height", "24", "-negative", "blurry", "-skip-layers", "1", dd + "sd3-tiny-pipe"}, 32, 24},
		{"sd3-i2i", []string{"-image", dd + "sd3-init.png", "-strength", "0.6", dd + "sd3-tiny-pipe"}, 32, 24},
		{"sd3-no-t5", []string{"-width", "32", "-height", "24", "-no-t5", dd + "sd3-tiny-pipe"}, 32, 24},
	} {
		t.Run(c.name, func(t *testing.T) {
			out := filepath.Join(dir, c.name+".png")
			args := append([]string{"-device", "cpu", "-steps", "2", "-o", out}, c.args...)
			if err := cmdImage(append(args, "a red cube on a blue table")); err != nil {
				t.Fatal(err)
			}
			f, err := os.Open(out)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			img, err := png.Decode(f)
			if err != nil {
				t.Fatal(err)
			}
			if b := img.Bounds(); b.Dx() != c.w || b.Dy() != c.h {
				t.Errorf("%dx%d, want %dx%d", b.Dx(), b.Dy(), c.w, c.h)
			}
		})
	}
}

// light image -transformer <FP8 folder> on the tiny FLUX 3 and Z-Image
// pipelines (their tokenizers copied in from the Hub cache): the FP8
// transformer replaces the repo's and the run writes a PNG of the size asked.
func TestImageCommandTinyFP8Transformer(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	dd := "../diffusion/testdata/"
	f3tok, err := hub.Download("Qwen/Qwen3-VL-4B-Instruct", "main", "tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	zitok, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	put := func(src, dst string) {
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(dst, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	f3, zi := filepath.Join(dir, "flux3"), filepath.Join(dir, "zimage")
	copyTree(t, dd+"flux3-tiny-pipe", f3)
	put(f3tok, filepath.Join(f3, "text_encoder", "tokenizer.json"))
	copyTree(t, dd+"zimage-tiny-pipe", zi)
	put(zitok, filepath.Join(zi, "tokenizer", "tokenizer.json"))
	for _, c := range []struct {
		name string
		args []string
		w, h int
	}{
		{"zimage-fp8", []string{"-width", "64", "-height", "32", "-transformer", dd + "zimage-tiny-pipe-fp8", zi}, 64, 32},
	} {
		t.Run(c.name, func(t *testing.T) {
			out := filepath.Join(dir, c.name+".png")
			args := append([]string{"-device", "cpu", "-steps", "2", "-o", out}, c.args...)
			if err := cmdImage(append(args, "a red cube on a blue table")); err != nil {
				t.Fatal(err)
			}
			f, err := os.Open(out)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			img, err := png.Decode(f)
			if err != nil {
				t.Fatal(err)
			}
			if b := img.Bounds(); b.Dx() != c.w || b.Dy() != c.h {
				t.Errorf("%dx%d, want %dx%d", b.Dx(), b.Dy(), c.w, c.h)
			}
		})
	}
	// FLUX 3: the tiny Qwen3-VL has 4 layers and light image asks for the
	// real model's hidden states 4, 8, …: with -keep-loaded the run loads the FP8
	// transformer and stops at the text encoder (diffusion's
	// TestFlux3PipelineTinyFP8 generates with it).
	err = cmdImage([]string{"-device", "cpu", "-keep-loaded", "-steps", "1", "-width", "48", "-height", "64", "-o", filepath.Join(dir, "f3.png"),
		"-transformer", dd + "flux3-tiny-pipe-fp8", f3, "x"})
	if err == nil || !strings.Contains(err.Error(), "HiddenStates") {
		t.Errorf("flux3 -transformer: %v, want the tiny encoder's HiddenStates range error", err)
	}
	if err := cmdImage([]string{"-device", "cpu", "-transformer", filepath.Join(dir, "missing"), zi, "x"}); err == nil {
		t.Error("a missing -transformer folder was accepted")
	}
}

// light image without a prompt: an interactive session on the tiny FLUX.1
// pipeline driven by a scripted stdin. The pipeline loads once; outputs are
// numbered past an existing file (never overwriting it) or named by /o;
// -seed stays fixed until /seed sets another, and /size and /guidance
// apply to the next images: each image matches the one-shot run with the
// same settings.
func TestImageCommandTinyInteractive(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	pipe := testfix.Path("../diffusion/testdata/flux-tiny-pipe")
	out := filepath.Join(dir, "image.png")
	taken := filepath.Join(dir, "image_001.png")
	if err := os.WriteFile(taken, []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}
	custom := filepath.Join(dir, "custom.png")
	script := strings.Join([]string{
		"a red cube on a blue table",
		"/seed 7",
		"/size 48x32",
		"/steps x", // a usage line, not a quit
		"/guidance 3.5",
		"",
		"a red cube on a blue table",
		"/o " + custom,
		"a red cube on a blue table",
		"/q",
		"never generated",
	}, "\n") + "\n"
	defer func(r io.Reader) { imageStdin = r }(imageStdin)
	imageStdin = strings.NewReader(script)
	loads := imageLoads
	if err := cmdImage([]string{"-device", "cpu", "-steps", "2", "-seed", "0", "-width", "32", "-height", "32", "-guidance", "2", "-o", out, pipe}); err != nil {
		t.Fatal(err)
	}
	if n := imageLoads - loads; n != 1 {
		t.Errorf("the session loaded the pipeline %d times, want 1", n)
	}
	if b, _ := os.ReadFile(taken); string(b) != "keep" {
		t.Error("the session overwrote an existing image_001.png")
	}
	if _, err := os.Stat(filepath.Join(dir, "image_004.png")); err == nil {
		t.Error("an image after /q")
	}
	// Each session image against a one-shot run with its settings.
	for _, c := range []struct {
		path, seed, w, h, guidance string
	}{
		{filepath.Join(dir, "image_002.png"), "0", "32", "32", "2"},
		{filepath.Join(dir, "image_003.png"), "7", "48", "32", "3.5"},
		{custom, "7", "48", "32", "3.5"},
	} {
		ref := filepath.Join(dir, "ref.png")
		if err := cmdImage([]string{"-device", "cpu", "-steps", "2", "-seed", c.seed, "-width", c.w, "-height", c.h,
			"-guidance", c.guidance, "-o", ref, pipe, "a red cube on a blue table"}); err != nil {
			t.Fatal(err)
		}
		got, want := readPNG(t, c.path), readPNG(t, ref)
		if got.Bounds() != want.Bounds() {
			t.Errorf("%s: %v, want %v", c.path, got.Bounds(), want.Bounds())
			continue
		}
		same := true
		for y := got.Bounds().Min.Y; y < got.Bounds().Max.Y && same; y++ {
			for x := got.Bounds().Min.X; x < got.Bounds().Max.X; x++ {
				if got.At(x, y) != want.At(x, y) {
					same = false
					break
				}
			}
		}
		if !same {
			t.Errorf("%s differs from the one-shot image with seed %s", c.path, c.seed)
		}
	}
}

// The session survives a failing image: an out-of-memory error is reported
// with the memory hint, a panic as an error, and the next prompt still runs.
func TestImageSessionErrors(t *testing.T) {
	dir := testtmp.Dir(t)
	calls := 0
	pix, err := tensor.New(make([]float32, 3*16*16), []int{1, 3, 16, 16}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	var msg bytes.Buffer
	s := &imageSession{msg: &msg, usesGuidance: true, base: filepath.Join(dir, "x.png"), req: imageReq{seed: 5}, gen: func(r imageReq, _ stepFunc) (diffusion.Image, error) {
		calls++
		switch calls {
		case 1:
			return diffusion.Image{}, errors.New("cudart: cudaMalloc: out of memory (code 2)")
		case 2:
			panic("boom")
		}
		return diffusion.Image{Pixels: pix}, nil
	}}
	if err := s.run(strings.NewReader("a\nb\n/guidance 2\nc"), false); err != nil {
		t.Fatal(err)
	}
	out := msg.String()
	if n := strings.Count(out, "seed 5\n"); n != 3 {
		t.Errorf("%d images with the fixed seed 5, want 3:\n%s", n, out)
	}
	for _, want := range []string{"error: cudart: cudaMalloc: out of memory", "FP8 -transformer", "error: boom", "x_001.png"} {
		if !strings.Contains(out, want) {
			t.Errorf("session output lacks %q:\n%s", want, out)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "x_001.png")); err != nil {
		t.Error(err)
	}
	if s.req.guidance != 2 {
		t.Errorf("/guidance: %v", s.req.guidance)
	}
}

func readPNG(t *testing.T, path string) image.Image {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return img
}
