package diffusion

import (
	"crypto/sha256"
	"fmt"
	"image"
	"image/color"
	"math"
	"strings"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// qwen21Refs are an edit's condition images, resized as both readers see
// them: the VAE takes all four channels, the text encoder's vision tower a
// copy composited over white.
type qwen21Refs struct {
	key   string // identifies the pixels
	items []qwen21RefImage
}

type qwen21RefImage struct {
	rgba []uint8
	w, h int
}

// qwen21Size is calculate_dimensions: about res x res pixels at the ratio of
// a w x h image, in multiples of 32.
func qwen21Size(res, w, h int) (int, int) {
	ratio := float64(w) / float64(h)
	ow := math.Sqrt(float64(res) * float64(res) * ratio)
	oh := ow / ratio
	round := func(v float64) int { return int(math.RoundToEven(v/32)) * 32 }
	return round(ow), round(oh)
}

// imageRGBA is img as row-major RGBA bytes (alpha not premultiplied).
func imageRGBA(img image.Image) ([]uint8, int, int) {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	out := make([]uint8, w*h*4)
	for y := range h {
		for x := range w {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			copy(out[(y*w+x)*4:], []uint8{c.R, c.G, c.B, c.A})
		}
	}
	return out, w, h
}

// newQwen21Refs resizes the condition images (Pillow's Lanczos) to their own
// shapes at about res x res pixels.
func newQwen21Refs(imgs []image.Image, res int) (*qwen21Refs, error) {
	r := &qwen21Refs{}
	sum := sha256.New()
	for i, img := range imgs {
		px, w, h := imageRGBA(img)
		if w == 0 || h == 0 {
			return nil, fmt.Errorf("qwen-image 2.1: image %d is empty", i+1)
		}
		ow, oh := qwen21Size(res, w, h)
		if ow == 0 || oh == 0 {
			return nil, fmt.Errorf("qwen-image 2.1: image %d is %d x %d: too long and narrow for an output resolution of %d", i+1, w, h, res)
		}
		it := qwen21RefImage{models.ResizeRGBALanczos(px, w, h, ow, oh), ow, oh}
		fmt.Fprintf(sum, "%d %d ", ow, oh)
		sum.Write(it.rgba)
		r.items = append(r.items, it)
	}
	if len(imgs) > 0 {
		r.key = fmt.Sprintf("%x", sum.Sum(nil))
	}
	return r, nil
}

// overWhite is the image composited over white, as Pillow pastes it.
func (r qwen21RefImage) overWhite() image.Image {
	rgb := make([]uint8, r.w*r.h*3)
	for i := range r.w * r.h {
		a := uint32(r.rgba[4*i+3])
		for c := range 3 {
			t := 255*(255-a) + uint32(r.rgba[4*i+c])*a + 128
			rgb[3*i+c] = uint8((t>>8 + t) >> 8)
		}
	}
	return rgbImage(rgb, r.w, r.h)
}

// qwen21Vision is what the vision tower makes of the condition images.
type qwen21Vision struct {
	image *tensor.Tensor   // the merged rows of all images
	deep  []*tensor.Tensor // the deepstack features
	grids [][3]int         // in patches
	merge int
}

// slots is how many placeholder tokens image i takes.
func (v *qwen21Vision) slots(i int) int {
	g := v.grids[i]
	return g[0] * g[1] * g[2] / (v.merge * v.merge)
}

// see runs the vision tower (the text encoder folder's, loaded for this and
// freed) on the condition images.
func (p *QwenImage21) see(refs *qwen21Refs) (*qwen21Vision, error) {
	dir := p.sub("text_encoder")
	if models.IsGGUF(dir) {
		return nil, fmt.Errorf("qwen-image 2.1: condition images need the text encoder's vision tower, which %s does not have", dir)
	}
	tower, err := models.LoadQwen35VisionFromHF(dir, p.encDev)
	if err != nil {
		return nil, fmt.Errorf("qwen-image 2.1 vision tower: %w", err)
	}
	cfg := tower.ImageConfig()
	v := &qwen21Vision{merge: cfg.MergeSize}
	var feats []*tensor.Tensor
	var deeps [][]*tensor.Tensor
	for i, r := range refs.items {
		px, grid, err := models.Qwen35ImagePatches(r.overWhite(), cfg)
		if err != nil {
			return nil, err
		}
		if grid[1]*cfg.PatchSize != r.h || grid[2]*cfg.PatchSize != r.w {
			return nil, fmt.Errorf("qwen-image 2.1: image %d is %d x %d pixels to the VAE and %d x %d to the vision tower: use a larger output resolution",
				i+1, r.w, r.h, grid[2]*cfg.PatchSize, grid[1]*cfg.PatchSize)
		}
		pt, err := tensor.New(px, []int{grid[1] * grid[2], len(px) / (grid[1] * grid[2])}, p.encDev)
		if err != nil {
			return nil, err
		}
		f, d, err := tower.ForwardDeepstack(pt, [][3]int{grid})
		if err != nil {
			return nil, fmt.Errorf("qwen-image 2.1 vision tower: %w", err)
		}
		feats, deeps, v.grids = append(feats, f), append(deeps, d), append(v.grids, grid)
	}
	if v.image, err = ops.Concat(feats, 0); err != nil {
		return nil, err
	}
	for j := range deeps[0] {
		parts := make([]*tensor.Tensor, len(deeps))
		for i := range deeps {
			parts[i] = deeps[i][j]
		}
		d, err := ops.Concat(parts, 0)
		if err != nil {
			return nil, err
		}
		v.deep = append(v.deep, d)
	}
	return v, nil
}

const qwen21ImagePad = "<|image_pad|>"

// qwen21ImagePrompt is what stands in front of the prompt for n condition images.
func qwen21ImagePrompt(n int) string {
	s := make([]string, n)
	for i := range s {
		s[i] = fmt.Sprintf("<image%d><|vision_start|>%s<|vision_end|>", i+1, qwen21ImagePad)
	}
	return strings.Join(s, " ")
}

// expandImagePads repeats each image's placeholder token once per slot.
func (v *qwen21Vision) expandImagePads(ids []int64, pad int64) ([]int64, error) {
	var out []int64
	n := 0
	for _, id := range ids {
		if id != pad {
			out = append(out, id)
			continue
		}
		if n < len(v.grids) {
			for range v.slots(n) {
				out = append(out, id)
			}
		}
		n++
	}
	if n != len(v.grids) {
		return nil, fmt.Errorf("qwen-image 2.1: %d %s in the prompt for %d images", n, qwen21ImagePad, len(v.grids))
	}
	return out, nil
}

// refTokens are the condition images as the transformer takes them: latent
// tokens at the places of their slots in the states of ids[drop:].
func (p *QwenImage21) refTokens(refs *qwen21Refs, ids []int64, drop int) ([]models.QwenImage21Ref, error) {
	if len(refs.items) == 0 {
		return nil, nil
	}
	if !p.VAE.HasEncoder() {
		return nil, fmt.Errorf("qwen-image 2.1: the VAE has no encoder weights; condition images need them")
	}
	pad := int64(p.Tok.TokenToID(qwen21ImagePad))
	var out []models.QwenImage21Ref
	at := drop
	unit := p.VAE.Scale()
	for i, r := range refs.items {
		for at < len(ids) && ids[at] != pad {
			at++
		}
		z, err := p.encodeRGBA(r.rgba, r.w, r.h)
		if err != nil {
			return nil, fmt.Errorf("qwen-image 2.1 vae: image %d: %w", i+1, err)
		}
		h, w := r.h/unit, r.w/unit
		if z, err = z.Reshape(1, z.Dim(1), h*w); err != nil {
			return nil, err
		}
		if z, err = transposeTokens(z); err != nil {
			return nil, err
		}
		out = append(out, models.QwenImage21Ref{At: at - drop, H: h, W: w, Latents: z})
		at += h * w / 4
	}
	return out, nil
}

// encodeRGBA VAE-encodes w x h RGBA bytes to normalised latents
// (z - mean) / std, (1, C, h/s, w/s).
func (p *QwenImage21) encodeRGBA(rgba []uint8, w, h int) (*tensor.Tensor, error) {
	nc := p.VAE.Cfg.InChannels
	if nc != 3 && nc != 4 {
		return nil, fmt.Errorf("qwen-image 2.1: VAE in_channels %d not supported", nc)
	}
	px := make([]float32, nc*h*w)
	for c := range nc {
		for i := range h * w {
			px[c*h*w+i] = float32(rgba[i*4+c])/255*2 - 1
		}
	}
	x, err := tensor.New(px, []int{1, nc, h, w}, p.Dev)
	if err != nil {
		return nil, err
	}
	z, err := p.VAE.EncodeMean(x)
	if err != nil {
		return nil, err
	}
	C := z.Dim(1)
	mean, err := tensor.New(p.VAE.Cfg.LatentsMean, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	std, err := tensor.New(p.VAE.Cfg.LatentsStd, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Sub(z, mean); err != nil {
		return nil, err
	}
	return ops.Div(z, std)
}
