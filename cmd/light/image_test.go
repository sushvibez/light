package main

import (
	"image/png"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
)

// copyTree copies src into dst (dst's existing files win).
func copyTree(t *testing.T, src, dst string) {
	t.Helper()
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
// 16-bit sequential, FLUX.1 Fill and a FLUX.1 ControlNet. Checks that each
// run writes a PNG of the expected size.
func TestImageCommandTiny(t *testing.T) {
	dir := t.TempDir()
	md, dd := "../../models/testdata/", "../../diffusion/testdata/"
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
