package diffusion

import (
	"image"
	"image/color"
	"math"

	"github.com/sushvibez/light/models"
)

// OmniTryPrompts are OmniTry's prompts by the class of the object tried on
// (configs/omnitry_v1_unified.yaml).
var OmniTryPrompts = map[string]string{
	"top clothes": "replacing the top cloth", "bottom clothes": "replacing the bottom cloth",
	"dress": "replacing the dress", "shoe": "replacing the shoe",
	"earrings": "trying on earrings", "bracelet": "trying on bracelet", "necklace": "trying on necklace",
	"ring": "trying on ring", "sunglasses": "trying on sunglasses", "glasses": "trying on glasses",
	"belt": "trying on belt", "bag": "trying on bag", "hat": "trying on hat", "tie": "trying on tie",
	"bow tie": "trying on bow tie",
}

// OmniTrySize is the demo's output size for a w x h person: at most
// 1024² pixels (never enlarged), both sides rounded down to 16.
func OmniTrySize(w, h int) (int, int) {
	r := math.Min(1, math.Sqrt(1024*1024/float64(w*h)))
	return int(float64(w)*r) / 16 * 16, int(float64(h)*r) / 16 * 16
}

// OmniTryCanvas is the demo's garment input: the garment scaled to fit W x
// H (Pillow's bilinear, as torchvision's Resize on a picture) and centred
// on white.
func OmniTryCanvas(garment image.Image, W, H int) image.Image {
	rgb, gw, gh := models.ImageRGB(garment)
	r := math.Min(float64(W)/float64(gw), float64(H)/float64(gh))
	nw, nh := int(float64(gw)*r), int(float64(gh)*r)
	if nw != gw || nh != gh {
		rgb = models.ResizeRGBBilinear(rgb, gw, gh, nw, nh)
	}
	out := image.NewRGBA(image.Rect(0, 0, W, H))
	x0, y0 := (W-nw)/2, (H-nh)/2
	for y := range H {
		for x := range W {
			c := color.RGBA{255, 255, 255, 255}
			if xx, yy := x-x0, y-y0; xx >= 0 && xx < nw && yy >= 0 && yy < nh {
				i := (yy*nw + xx) * 3
				c = color.RGBA{rgb[i], rgb[i+1], rgb[i+2], 255}
			}
			out.SetRGBA(x, y, c)
		}
	}
	return out
}

// OmniTryPerson is the demo's person input: resized (Pillow's bilinear) to
// OmniTrySize.
func OmniTryPerson(person image.Image) image.Image {
	rgb, w, h := models.ImageRGB(person)
	W, H := OmniTrySize(w, h)
	if W != w || H != h {
		rgb = models.ResizeRGBBilinear(rgb, w, h, W, H)
	}
	out := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range W * H {
		out.Pix[4*i], out.Pix[4*i+1], out.Pix[4*i+2], out.Pix[4*i+3] = rgb[3*i], rgb[3*i+1], rgb[3*i+2], 255
	}
	return out
}
