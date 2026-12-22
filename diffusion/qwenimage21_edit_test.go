package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	_ "image/png"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

func qwen21RefImages(t *testing.T) []image.Image {
	t.Helper()
	var out []image.Image
	for _, n := range []string{"ref1.png", "ref2.png"} {
		f, err := os.Open(filepath.Join(qwen21Dir, n))
		if err != nil {
			t.Fatal(err)
		}
		im, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, im)
	}
	return out
}

// Editing against diffusers: the condition images as resized (an RGBA one
// and an opaque one), their latents, the text states with the vision tower's
// features, one image at a given size, and two with guidance at the last
// one's shape.
func TestQwenImage21EditMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	r := loadQwen21Ref(t)
	imgs := qwen21RefImages(t)
	refs, err := newQwen21Refs(imgs, r.Res)
	if err != nil {
		t.Fatal(err)
	}
	for i, it := range refs.items {
		var got []uint8
		for y := 0; y < it.h; y += 8 {
			for x := 0; x < it.w; x += 8 {
				o := (y*it.w + x) * 4
				got = append(got, it.rgba[o:o+4]...)
			}
		}
		if want := tensor.MustSlice[uint8](r.t[fmt.Sprintf("cond%d.rgba", i+1)]); !slices.Equal(got, want) {
			t.Errorf("image %d, %d x %d, differs from Pillow's resize", i+1, it.w, it.h)
		}
	}
	pads := tensor.MustSlice[uint8](r.t["edit2.pads"])
	for _, dev := range fp8PipeDevices() {
		for _, o := range []QwenImage21LoadOptions{{}, {Storage16: true, Mixed16: true, Sequential: true}, {Storage16: true, Mixed16: true, StreamEncoder: true}} {
			t.Run(fmt.Sprintf("%v/bf16=%v,stream=%v", dev, o.Mixed16, o.StreamEncoder), func(t *testing.T) {
				p := r.load(t, dev, o, "")
				for i, it := range refs.items {
					z, err := p.encodeRGBA(it.rgba, it.w, it.h)
					if err != nil {
						t.Fatal(err)
					}
					d := imageMaxDiff(t, z, r.f32(t, fmt.Sprintf("cond%d.z", i+1)))
					t.Logf("latents of image %d: max diff %.3g", i+1, d)
					if d > 2e-5 {
						t.Errorf("latents of image %d differ by %.3g", i+1, d)
					}
				}
				x, res := r.run(t, p, QwenImage21Options{Steps: 4, NoShiftTerminal: true, Images: imgs[:1], OutputResolution: r.Res})
				r.check(t, "edit1", x, res, o.Mixed16)
				var x2 *tensor.Tensor
				for range 2 {
					x2, res = r.run(t, p, QwenImage21Options{Steps: 4, NoShiftTerminal: true, Images: imgs, OutputResolution: r.Res,
						Negative: r.Negative, TrueCFG: r.TrueCFG, Width: -1})
				}
				r.check(t, "edit2", x2, res, o.Mixed16)
				if s := res.Image.Shape().Dims(); s[2] != 256 || s[3] != 256 {
					t.Errorf("image %v, want the last condition image's shape at 256 x 256 pixels", s)
				}
				d := imageMaxDiff(t, res.PromptEmbeds, r.f32(t, "edit2.embeds"))
				tol := 2e-5
				if device.IsCUDA(dev) {
					if tol = 5e-4; o.Storage16 { // the encoder computes at BF16
						tol = r.Drift["edit2.embeds"][0]
					}
				}
				t.Logf("text states: max diff %.3g over %v (allowed %.3g)", d, res.PromptEmbeds.Shape(), tol)
				if d > tol {
					t.Errorf("text states differ by %.3g", d)
				}
				drop := len(res.IDs) - len(pads)
				pad := int64(p.Tok.TokenToID(qwen21ImagePad))
				for i, id := range res.IDs[drop:] {
					if (id == pad) != (pads[i] != 0) {
						t.Fatalf("token %d is %d, an image slot there: %v", i, id, pads[i] != 0)
					}
				}
				if n := p.Encodes(); n != 3 { // edit1's prompt, then edit2's with its negative, once
					t.Errorf("%d text encoder runs, want 3", n)
				}
			})
		}
	}
}

func TestQwenImage21EditErrors(t *testing.T) {
	testfix.Need(t)
	r := loadQwen21Ref(t)
	p := r.load(t, device.CPU(), QwenImage21LoadOptions{Sequential: true}, "")
	imgs := qwen21RefImages(t)
	for want, o := range map[string]QwenImage21Options{
		"want at least 256":      {Images: imgs, OutputResolution: 128},
		"together":               {Images: imgs, Img2Img: Img2Img{Image: imgs[0], Strength: 0.5}},
		"too long":               {Images: []image.Image{image.NewNRGBA(image.Rect(0, 0, 900, 1))}, OutputResolution: 256},
		"larger output":          {Images: []image.Image{image.NewNRGBA(image.Rect(0, 0, 80, 100))}, OutputResolution: 256},
		"2 <|image_pad|> in the": {Images: imgs[:1], Prompt: "a <|image_pad|>", OutputResolution: 256},
	} {
		o.Steps, o.Width, o.Height = 1, 64, 64
		if o.Prompt == "" {
			o.Prompt = "x"
		}
		if _, err := p.Generate(o); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%v, want %q", err, want)
		}
	}
}
