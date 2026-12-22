package diffusion

import (
	"crypto/sha256"
	"fmt"
	"image"
	"math"
	"math/rand/v2"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// h3ImageBounds are the short edges a reference image may have for its two
// readers, the VAE and the conditioner's vision tower (the pipeline's
// modular_model_index.json; these are the release's).
type h3ImageBounds struct {
	RefMin    int `json:"reference_min_short_edge"`
	RefMax    int `json:"reference_max_short_edge"`
	VisionMin int `json:"vision_min_short_edge"`
	VisionMax int `json:"vision_max_short_edge"`
}

var minimaxH3ImageBounds = h3ImageBounds{RefMin: 1024, RefMax: 2048, VisionMin: 1024, VisionMax: 1024}

// h3BoundShortEdge is the size of a w x h reference: its own when the short
// edge is within lo..hi, else scaled to the nearer bound with both sides
// rounded to multiples of 32.
func h3BoundShortEdge(w, h, lo, hi int) (int, int) {
	short := min(w, h)
	if lo <= short && short <= hi {
		return w, h
	}
	s := float64(hi) / float64(short)
	if short < lo {
		s = float64(lo) / float64(short)
	}
	side := func(v int) int { return max(32, int(math.RoundToEven(float64(v)*s/32))*32) }
	return side(w), side(h)
}

// h3ImageRefs are an edit's reference images as the two encoders read them.
type h3ImageRefs struct {
	vae   []image.Image
	items []h3Item // "Picture i: " and the vision copy
	key   string   // tells one set of references from another
}

func (p *MiniMaxH3Image) references(imgs []image.Image) (*h3ImageRefs, error) {
	r := &h3ImageRefs{}
	sum := sha256.New()
	unit := p.vcfg.SpatialRatio() * p.tcfg.PatchSize[2]
	for i, im := range imgs {
		rgb, w, h := models.ImageRGB(im)
		if w < unit || h < unit {
			return nil, fmt.Errorf("minimax-h3-image: reference image %d is %dx%d: at least %d pixels on each side", i+1, w, h, unit)
		}
		resize := func(lo, hi int) ([]uint8, int, int) {
			nw, nh := h3BoundShortEdge(w, h, lo, hi)
			if nw == w && nh == h {
				return rgb, w, h
			}
			return models.ResizeRGBLanczos(rgb, w, h, nw, nh), nw, nh
		}
		// The VAE reads whole latents: cropped at the top left.
		px, vw, vh := resize(p.bounds.RefMin, p.bounds.RefMax)
		ratio := p.vcfg.SpatialRatio()
		cw, ch := vw/ratio*ratio, vh/ratio*ratio
		if cw != vw || ch != vh {
			cut := make([]uint8, 0, 3*cw*ch)
			for y := range ch {
				cut = append(cut, px[3*y*vw:3*(y*vw+cw)]...)
			}
			px = cut
		}
		r.vae = append(r.vae, rgbImage(px, cw, ch))
		seen, sw, sh := resize(p.bounds.VisionMin, p.bounds.VisionMax)
		fmt.Fprintf(sum, "%dx%d ", sw, sh)
		sum.Write(seen)
		r.items = append(r.items, h3Item{fmt.Sprintf("Picture %d: ", i+1), rgbImage(seen, sw, sh)})
	}
	if len(imgs) > 0 {
		r.key = fmt.Sprintf("%x", sum.Sum(nil))
	}
	return r, nil
}

// encodeReferences are the references' normalised latents (1, C, 1, h, w),
// whole patches of them; post holds the posteriors' draws, if given.
func (p *MiniMaxH3Image) encodeReferences(imgs []image.Image, post []*tensor.Tensor, rng *rand.Rand) ([]*tensor.Tensor, error) {
	var out []*tensor.Tensor
	for i, im := range imgs {
		var draw *tensor.Tensor
		if i < len(post) {
			s := post[i].Shape().Dims()
			var err error
			if draw, err = post[i].Reshape(1, s[1], 1, s[2], s[3]); err != nil {
				return nil, err
			}
		}
		z, err := h3ConditionLatent(p.VAE, p.Dev, im, draw, rng)
		if err != nil {
			return nil, err
		}
		for a := 1; a <= 2; a++ {
			if z, err = z.Narrow(2+a, 0, z.Dim(2+a)/p.tcfg.PatchSize[a]*p.tcfg.PatchSize[a]); err != nil {
				return nil, err
			}
		}
		if z, err = z.Contiguous(); err != nil {
			return nil, err
		}
		out = append(out, z)
	}
	return out, nil
}

// referenceRows noises the references' latents to t = 0.999, where they stay
// for every step, and packs them into rows.
func (p *MiniMaxH3Image) referenceRows(lats, noise []*tensor.Tensor, rng *rand.Rand) (*tensor.Tensor, error) {
	var rows []*tensor.Tensor
	for i, z := range lats {
		var n *tensor.Tensor
		var err error
		if i < len(noise) {
			if n, err = noise[i].To(p.Dev); err == nil {
				n, err = n.Reshape(z.Shape().Dims()...)
			}
		} else {
			n, err = randnTensor(rng, z.Shape().Dims(), p.Dev)
		}
		if err != nil {
			return nil, err
		}
		t := float32(minimaxH3NoiseAug)
		a, err := ops.Affine(z, float64(t), 0)
		if err != nil {
			return nil, err
		}
		if n, err = ops.Affine(n, float64(1-t), 0); err != nil {
			return nil, err
		}
		if a, err = ops.Add(a, n); err != nil {
			return nil, err
		}
		if a, err = minimaxPatchify(a); err != nil {
			return nil, err
		}
		rows = append(rows, a)
	}
	return ops.Concat(rows, 0)
}

// MiniMaxH3ImageEditSize is the size an edit is made at when none is asked
// for: the first reference's shape at about 2048 x 2048 pixels.
func MiniMaxH3ImageEditSize(first image.Image) (w, h int) {
	b := first.Bounds()
	s := math.Sqrt(2048 * 2048 / (float64(b.Dx()) * float64(b.Dy())))
	side := func(v int) int { return max(32, int(math.RoundToEven(float64(v)*s/32))*32) }
	return side(b.Dx()), side(b.Dy())
}
