package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

func h3ImageFiles(t *testing.T) []image.Image {
	t.Helper()
	var out []image.Image
	for _, n := range []string{"image1.png", "image2.png"} {
		f, err := os.Open(h3ImageTD + n)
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

// The VAE encoder's moments, whole and in blended tiles.
func TestMiniMaxH3ImageVAEEncode(t *testing.T) {
	testfix.Need(t)
	ref := loadH3ImageRef(t)
	for _, dev := range fp8PipeDevices() {
		v, err := models.LoadMiniMaxH3VAE(h3ImageTD+"pipe/vae_diffusers", dev)
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range []struct {
			name string
			h, w int
		}{{"vae.enc", 48, 32}, {"vae.enctile", 272, 304}} {
			px := make([]float32, 3*c.h*c.w) // the script's pattern
			for i := range px {
				ch, y, x := i/(c.h*c.w), i/c.w%c.h, i%c.w
				px[i] = float32((77*ch+3*y+5*x+(y*x)%11)%256)/127.5 - 1
			}
			in, err := tensor.New(px, []int{1, 3, 1, c.h, c.w}, dev)
			if err != nil {
				t.Fatal(err)
			}
			m, err := v.EncodeMoments(in)
			if err != nil {
				t.Fatal(err)
			}
			C := m.Dim(1) / 2
			for i, part := range []string{".mean", ".logvar"} {
				g, err := m.Narrow(1, i*C, C)
				if err == nil && i == 1 {
					g, err = ops.Clamp(g, -30, 20)
				}
				if err != nil {
					t.Fatal(err)
				}
				if d := minimaxDiff(t, fmt.Sprint(dev, " ", c.name, part), g, ref.m[c.name+part]); d > 1e-4 {
					t.Errorf("%v %s%s differs by %.3g", dev, c.name, part, d)
				}
			}
		}
	}
}

// An edit with two references, one resized and one cropped for the VAE, from
// the reference's draws: the layout, the text states with both vision
// blocks, the references' latents, the result; each model in turn, streamed,
// at BF16 and with an FP8 DiT.
func TestMiniMaxH3ImageEdit(t *testing.T) {
	testfix.Need(t)
	ref := loadH3ImageRef(t)
	imgs := h3ImageFiles(t)
	fp8 := h3ImageFP8(t)
	for _, dev := range fp8PipeDevices() {
		for _, o := range []MiniMaxH3ImageLoadOptions{
			{},
			{Sequential: true, StreamEncoder: true, Stream: true, Resident: 1},
			{Sequential: true, Storage16: true, FitDevice: true},
			{Sequential: true, Storage16: true, KeepFP8: true, Stream: true, Components: map[string]string{"transformer": fp8}},
		} {
			run := "edit"
			if o.KeepFP8 {
				run = "edit.fp8"
			}
			name := fmt.Sprintf("%v stream=%v bf16=%v %s", dev, o.Stream, o.Storage16, run)
			p, err := LoadMiniMaxH3Image(h3ImageTD+"pipe", dev, o)
			if err != nil {
				t.Fatal(err)
			}
			g := MiniMaxH3ImageOptions{Prompt: ref.Edit, Images: imgs, Width: 96, Height: 64, MinArea: 1024, Latents: ref.m["latents"],
				PostNoise: []*tensor.Tensor{ref.m["edit.post0"], ref.m["edit.post1"]}, RefNoise: []*tensor.Tensor{ref.m["edit.noise0"], ref.m["edit.noise1"]}}
			r, err := p.Generate(g)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if !slices.Equal(r.Tags, intsOf(ref.m["edit.tags"])) {
				t.Errorf("%s: text tags %v", name, r.Tags)
			}
			// F32 on the CPU: what the vision tower and the VAE round apart.
			tolE, tolL, tolX, share := h3ImageTol(dev, 2e-5, 1e-3), h3ImageTol(dev, 2e-3, 4e-3), h3ImageTol(dev, 1e-4, 1e-3), h3ImageTol(dev, 0.002, 0.02)
			if device.IsCUDA(dev) && o.Storage16 {
				tolX, share = 2*ref.BF16Drift["edit"][0], 0.25
			}
			if d := minimaxDiff(t, name+" states", r.Embeds, ref.m["edit.embeds"]); d > tolE {
				t.Errorf("%s: states differ by %.3g", name, d)
			}
			for i, z := range r.Refs {
				if d := minimaxDiff(t, fmt.Sprintf("%s reference %d", name, i+1), z, ref.m[fmt.Sprintf("edit.lat%d", i)]); d > tolL {
					t.Errorf("%s: reference %d's latents differ by %.3g", name, i+1, d)
				}
			}
			if d := minimaxDiff(t, name+" latents", r.Latents, ref.m[run+".x"]); d > tolX {
				t.Errorf("%s: latents differ by %.3g", name, d)
			}
			checkH3Image(t, name, r.Image, ref.m[run+".image"], share)
			// The same references and prompt are not encoded again; others are.
			g.Seed++
			if _, err := p.Generate(g); err != nil || p.Encodes() != 1 {
				t.Errorf("%s: %d encodes (%v)", name, p.Encodes(), err)
			}
			g.Images, g.PostNoise, g.RefNoise = imgs[1:], nil, nil
			if _, err := p.Generate(g); err != nil || p.Encodes() != 2 {
				t.Errorf("%s: %d encodes after changing the references (%v)", name, p.Encodes(), err)
			}
		}
	}
}

// Sizes: the positions of the edit layout, the references' copies, the
// default canvas, and a reference that is too small.
func TestMiniMaxH3ImageEditSizes(t *testing.T) {
	testfix.Need(t)
	ref := loadH3ImageRef(t)
	l, nref, _, err := MiniMaxH3PackRef2VA(intsOf(ref.m["edit.tags"]), []h3RefBlock{{Kind: "image", F: 1, H: 4, W: 4}, {Kind: "image", F: 1, H: 2, W: 6}}, 1, 4, 6, 0, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if nref != 7 {
		t.Errorf("%d reference rows", nref)
	}
	for i, w := range tensor.MustSlice[float64](ref.m["edit.pos"]) {
		if g := l.Pos[i/3][i%3]; math.Abs(g-w) > 1e-12 {
			t.Fatalf("position %d, axis %d: %g, want %g", i/3, i%3, g, w)
		}
	}
	for _, c := range [][6]int{{4000, 3000, 1024, 2048, 2720, 2048}, {1500, 1100, 1024, 2048, 1500, 1100}, {640, 480, 1024, 2048, 1376, 1024}, {1500, 1100, 1024, 1024, 1408, 1024}} {
		if w, h := h3BoundShortEdge(c[0], c[1], c[2], c[3]); w != c[4] || h != c[5] {
			t.Errorf("%dx%d within %d..%d: %dx%d, want %dx%d", c[0], c[1], c[2], c[3], w, h, c[4], c[5])
		}
	}
	if w, h := MiniMaxH3ImageEditSize(image.NewGray(image.Rect(0, 0, 3000, 2000))); w != 2496 || h != 1664 {
		t.Errorf("default size for 3000x2000: %dx%d", w, h)
	}
	p, err := LoadMiniMaxH3Image(h3ImageTD+"pipe", device.CPU(), MiniMaxH3ImageLoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if p.bounds != (h3ImageBounds{32, 64, 256, 256}) {
		t.Errorf("bounds %+v", p.bounds)
	}
	if _, err := p.Generate(MiniMaxH3ImageOptions{Prompt: "x", Images: []image.Image{image.NewGray(image.Rect(0, 0, 100, 20))}}); err == nil {
		t.Error("a 100x20 reference was accepted")
	}
}
