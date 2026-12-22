package diffusion

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
)

// LoadStreamDiffusionV2 through EncodePrompt, Start, Push and Flush as
// light restyle drives them (minus ffmpeg), on the tiny Wan2.1 pipeline
// (testdata/wan-tiny-pipe: UMT5, VAE and its DiT as the generator) with a
// small Unigram tokenizer: every chunk in gives 4 frames out, CPU.
func TestStreamDiffusionV2LoadAndStream(t *testing.T) {
	testfix.Need(t)
	var b strings.Builder
	b.WriteString(`{"version":"1.0","model":{"type":"Unigram","unk_id":2,"byte_fallback":false,"vocab":[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["▁",-3.0]`)
	for i, w := range []string{"a", "watercolor", "painting"} {
		fmt.Fprintf(&b, `,["▁%s",%d.0]`, w, -1-i)
	}
	for _, c := range "abcdefghijklmnopqrstuvwxyz" {
		fmt.Fprintf(&b, `,["%c",-9.0]`, c)
	}
	b.WriteString(`]},"added_tokens":[{"id":0,"content":"<pad>","special":true},{"id":1,"content":"</s>","special":true},{"id":2,"content":"<unk>","special":true}],"normalizer":null,`)
	b.WriteString(`"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},`)
	b.WriteString(`"post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],"pair":[],"special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}}}`)
	tok := filepath.Join(testtmp.Dir(t), "tokenizer.json")
	if err := os.WriteFile(tok, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	var pipe = testfix.Path("testdata/wan-tiny-pipe")
	o := StreamDiffusionV2LoadOptions{Generator: pipe + "/transformer/diffusion_pytorch_model.safetensors", WanRepo: pipe}
	o.Wan.TokenizerJSON = tok
	p, err := LoadStreamDiffusionV2(device.CPU(), o)
	if err != nil {
		t.Fatal(err)
	}
	p.Cfg.TextLen = 16
	text, err := p.EncodePrompt("a watercolor painting")
	if err != nil {
		t.Fatal(err)
	}
	const w, h = 32, 32
	frames := make([]image.Image, 17)
	for i := range frames {
		im := image.NewRGBA(image.Rect(0, 0, 40, 36))
		for y := range 36 {
			for x := range 40 {
				im.Set(x, y, color.RGBA{uint8(6*x + 9*i), uint8(7 * y), uint8(3*x + 5*y), 255})
			}
		}
		frames[i] = im
	}
	first, err := StreamDiffusionV2Clip(frames[:5], w, h)
	if err != nil {
		t.Fatal(err)
	}
	s, o0, err := p.Start(text, first)
	if err != nil {
		t.Fatal(err)
	}
	outs := 0
	check := func(name string, imgs []image.Image) {
		for _, im := range imgs {
			if im.Bounds().Dx() != w || im.Bounds().Dy() != h {
				t.Fatalf("%s: frame %v, want %dx%d", name, im.Bounds(), w, h)
			}
		}
		outs += len(imgs)
	}
	imgs, err := WanFrames(o0)
	if err != nil {
		t.Fatal(err)
	}
	check("start", imgs)
	for k := 5; k+4 <= len(frames); k += 4 {
		c, err := StreamDiffusionV2Clip(frames[k:k+4], w, h)
		if err != nil {
			t.Fatal(err)
		}
		o, err := s.Push(c)
		if err != nil {
			t.Fatal(err)
		}
		if o != nil {
			if imgs, err = WanFrames(o); err != nil {
				t.Fatal(err)
			}
			check(fmt.Sprintf("chunk at %d", k), imgs)
		}
	}
	rest, err := s.Flush()
	if err != nil {
		t.Fatal(err)
	}
	for _, o := range rest {
		if imgs, err = WanFrames(o); err != nil {
			t.Fatal(err)
		}
		check("flush", imgs)
	}
	t.Logf("%d frames in, %d out", len(frames), outs)
	if outs != len(frames) {
		t.Fatalf("%d frames out, want %d", outs, len(frames))
	}
}
