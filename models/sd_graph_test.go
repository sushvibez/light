package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"image/color"
	"math"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// TestRestyleGraphsCUDA: a session's frames from captured graphs are the
// eager session's, while the picture changes every frame and weights, sizes
// and the decoder change between some.
func TestRestyleGraphsCUDA(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("LIGHT_CUDA_GRAPHS", "1")
	base := restylePNG(t, "sd-edit-init.png")
	depth := restylePNG(t, "sd-restyle-depth.png")
	frame := func(i, w, h int) image.Image {
		b := base.Bounds()
		m := image.NewNRGBA(image.Rect(0, 0, w, h))
		for y := range h {
			for x := range w {
				r, g, bl, _ := base.At(b.Min.X+(x+3*i)%b.Dx(), b.Min.Y+y%b.Dy()).RGBA()
				m.Set(x, y, color.NRGBA{uint8(r >> 8), uint8(g >> 8), uint8(int(bl>>8) / (1 + i%3)), 255})
			}
		}
		return m
	}
	for _, xl := range []bool{false, true} {
		for _, dt := range []dtype.DType{dtype.F32, dtype.F16, dtype.BF16} {
			name, repo, lora := "sd/", testfix.Path("testdata/sd-tiny-pipe"), "sd_a"
			if xl {
				name, repo, lora = "sdxl/", testfix.Path("testdata/sdxl-tiny-pipe"), "sdxl_a"
			}
			t.Run(name+dt.String(), func(t *testing.T) {
				session := func(graphs bool) *Restyler {
					cn, err := loadSDControlNetDir(repo, "controlnet", dt, dev)
					if err != nil {
						t.Fatal(err)
					}
					o := RestyleOptions{Prompt: "a red fox", Negative: "blurry", Steps: 4, Strength: 0.5, Control: cn, ControlScale: 0.8, Seed: 5}
					var rs *Restyler
					if xl {
						sd, err := LoadSDXLFromHF(repo, dt, dev)
						if err != nil {
							t.Fatal(err)
						}
						rs = NewRestylerXL(sd, o, dev)
					} else {
						sd, err := LoadSD15FromHFWithDType(repo, dt, dev)
						if err != nil {
							t.Fatal(err)
						}
						rs = NewRestyler(sd, o, dev)
					}
					if !graphs {
						rs.graphs = nil
					}
					return rs
				}
				a, b := session(true), session(false)
				defer a.Close()
				n, replays := 0, 0
				frames := func(what string, count, w, h int, control bool, weight func(i int) float64) {
					t.Helper()
					t0 := time.Now()
					for i := range count {
						fr := RestyleFrame{Image: frame(n, w, h)}
						n++
						if control {
							fr.Control = depth
						}
						if weight != nil {
							fr.Weights = map[string]float64{lora: weight(i)}
						}
						x, err := a.Frame(fr)
						if err != nil {
							t.Fatal(what, err)
						}
						y, err := b.Frame(fr)
						if err != nil {
							t.Fatal(what, err)
						}
						xs, ys, worst := tensor.MustSlice[float32](x), tensor.MustSlice[float32](y), 0.0
						for k := range xs {
							worst = math.Max(worst, math.Abs(float64(xs[k]-ys[k])))
						}
						if !(worst <= 1e-6) {
							t.Errorf("%s, frame %d: differs from the eager one by %.2g", what, i, worst)
						}
					}
					t.Logf("%s: %d replays in %d frames", what, a.graphs.replays-replays, count)
					t.Logf("  %.1f MB, %.1f s", float64(a.graphs.arena.Bytes())/(1<<20), time.Since(t0).Seconds())
					replays = a.graphs.replays
					for p, g := range a.graphs.passes {
						if g.failed {
							t.Errorf("%s: the %s pass was not captured", what, p)
						}
						if g.exec != 0 {
							t.Logf("  %s: %d nodes", p, g.nodes)
						}
					}
				}
				need := func(what string, least int) {
					t.Helper()
					if replays < least {
						t.Errorf("%s: %d replays, want at least %d", what, replays, least)
					}
				}
				frames("plain", 4, 48, 32, false, nil)
				need("plain", 6)
				frames("another size", 4, 32, 32, false, nil)
				frames("ControlNet", 4, 48, 32, true, nil)
				a.opts.Guidance, b.opts.Guidance = 3, 3
				frames("guidance", 4, 48, 32, false, nil)
				a.opts.Guidance, b.opts.Guidance = 0, 0
				for _, rs := range []*Restyler{a, b} {
					if err := rs.AddLoRA(restyleLoRA(t, lora), 0.5); err != nil {
						t.Fatal(err)
					}
				}
				frames("steady LoRA", 4, 48, 32, false, nil)
				at := replays
				frames("cross-fade", 3, 48, 32, false, func(i int) float64 { return float64(i) / 4 })
				if a.graphs.passes["unet"].exec != 0 || replays-at != 6 {
					t.Errorf("cross-fade: %d replays, want only the VAE's 6", replays-at)
				}
				for _, rs := range []*Restyler{a, b} {
					if err := rs.Freeze(); err != nil {
						t.Fatal(err)
					}
				}
				frames("merged LoRA", 4, 48, 32, false, nil)
				for _, rs := range []*Restyler{a, b} {
					v, err := LoadTinyVAE("testdata/taesd-tiny", dtype.F32, dev)
					if err != nil {
						t.Fatal(err)
					}
					if err := rs.SetTinyVAE(v); err != nil {
						t.Fatal(err)
					}
				}
				frames("tiny VAE", 4, 48, 32, false, nil)
				a.Close()
				frames("after Close", 3, 48, 32, false, nil)
			})
		}
	}
}
