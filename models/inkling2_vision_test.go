package models

import (
	"encoding/json"
	"image"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// A tiny Inkling-2 with its vision tower (scripts/verify/ref_inkling2_vision.py:
// transformers' Inkling2LoopForConditionalGeneration in float32; 2 ViT
// layers of 32, patch 4, merge 2, a 3x3 position table) and two random RGB
// images of 13x21 and 8x8 pixels (2x3 and 1x1 tokens of 8 px) in one prompt.
// Checked: the image processor's pixel values, the tower's features, and
// the logits of every position with the features in place of the image
// tokens.
func TestInkling2VisionTinyMatchesReference(t *testing.T) {
	raw, err := os.ReadFile("testdata/inkling2-vl-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Images []struct {
			H, W int
			RGB  []int
		}
		Pixels, Features, Logits []float32
		Grid                     [][2]int
		IDs                      []int64
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dir := "testdata/inkling2-vl-tiny"
	v, err := LoadInkling2Vision(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	var pix []float32
	var grids [][2]int
	for _, im := range ref.Images {
		img := image.NewRGBA(image.Rect(0, 0, im.W, im.H))
		for i := 0; i < im.W*im.H; i++ {
			copy(img.Pix[4*i:], []uint8{uint8(im.RGB[3*i]), uint8(im.RGB[3*i+1]), uint8(im.RGB[3*i+2]), 255})
		}
		p, r, c := Inkling2ImagePixels(img, v.Cfg.Tile())
		pix = append(pix, p...)
		grids = append(grids, [2]int{r, c})
	}
	if len(pix) != len(ref.Pixels) || grids[0] != ref.Grid[0] || grids[1] != ref.Grid[1] {
		t.Fatalf("pixels %d grids %v, want %d %v", len(pix), grids, len(ref.Pixels), ref.Grid)
	}
	md := ink2MaxDiff(pix, ref.Pixels)
	t.Logf("pixel values: max diff %.3g over %d", md, len(pix))
	if !(md <= 1e-6) {
		t.Errorf("pixel values differ by %.3g", md)
	}
	tile := v.Cfg.Tile()
	pt, err := tensor.New(ref.Pixels, []int{len(ref.Pixels) / (tile * tile * 3), tile, tile, 3}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	feats, err := v.Encode(pt, grids)
	if err != nil {
		t.Fatal(err)
	}
	got := tensor.MustSlice[float32](feats)
	if len(got) != len(ref.Features) {
		t.Fatalf("%d feature values, want %d", len(got), len(ref.Features))
	}
	md = ink2MaxDiff(got, ref.Features)
	t.Logf("vision features %v: max diff %.3g", feats.Shape(), md)
	if !(md <= 1e-4) {
		t.Errorf("features differ by %.3g", md)
	}

	m, err := LoadInkling2(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tensor.New(ref.IDs, []int{1, len(ref.IDs)}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.ForwardWithImages(tok, nil, feats, v.Cfg.ImageToken)
	if err != nil {
		t.Fatal(err)
	}
	lg := tensor.MustSlice[float32](out)
	if len(lg) != len(ref.Logits) {
		t.Fatalf("%d logits, want %d", len(lg), len(ref.Logits))
	}
	md = ink2MaxDiff(lg, ref.Logits)
	t.Logf("logits with images: max diff %.3g over %d", md, len(lg))
	if !(md <= 2e-4) {
		t.Errorf("logits differ by %.3g", md)
	}
}
