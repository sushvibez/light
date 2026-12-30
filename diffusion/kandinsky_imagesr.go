package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"

	"github.com/sushvibez/light/models"
)

// Kandinsky ImageSR 2.0 (kandinskylab, MIT): one-step, prompt-free image
// super-resolution (x1 enhancement, x2, x4), kandinsky-image-sr's
// KandinskyImageSRPipeline. The image is cut into overlapping tiles of
// tile_size / factor pixels (25% overlap, the image padded by replication
// up to one tile), each tile resized bicubic to tile_size (1024), encoded
// by the FLUX.1 AutoencoderKL (latent mode times scaling_factor, no shift),
// corrected in one flow step x0 = z - t·v at a baked timestep t, decoded,
// and the tiles blended with Hann windows that stay flat at the image's
// borders. "Creativity" 0..8 picks t from a calibrated table per factor.

// KandinskyImageSRCreativity are the release's calibrated timesteps per
// factor for creativity 0..8 (level 4 is the default).
var KandinskyImageSRCreativity = map[int][9]float64{
	1: {0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118},
	2: {0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30},
	4: {0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38},
}

// kandinskyImageSRLegacyX1 is the x1 table of the first bundle (its
// default x1 timestep was 0.025).
var kandinskyImageSRLegacyX1 = [9]float64{0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10}

// KandinskyImageSR is a loaded pipeline.
type KandinskyImageSR struct {
	Dir         string
	Dev         device.Device
	Transformer *models.KandinskyImageSRTransformer
	VAE         *models.FluxVAE
	Factors     []int
	DefaultT    map[int]float64
	TileSize    int
	Overlap     float64
}

// KandinskyImageSRLoadOptions are the load-time settings.
type KandinskyImageSRLoadOptions struct {
	// Storage16 keeps the transformer's large linears in BF16 (the
	// release runs BF16); the tables, modulations and the VAE stay F32.
	Storage16 bool
}

// KandinskyImageSROptions are one image's settings.
type KandinskyImageSROptions struct {
	Factor int // 1, 2 or 4 (default 4)
	// Creativity 0..8 picks the timestep from KandinskyImageSRCreativity;
	// nil uses T, or (T 0) the bundle's default for the factor (level 4).
	Creativity *int
	T          float64
	Overlap    float64 // LQ tile overlap fraction (0: the bundle's, 0.25)
	// Progress, when set, is called after each tile.
	Progress func(done, total int)
}

// IsKandinskyImageSR reports whether dir is a KandinskyImageSRPipeline
// folder.
func IsKandinskyImageSR(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return false
	}
	var idx struct {
		Class string `json:"_class_name"`
	}
	return json.Unmarshal(raw, &idx) == nil && idx.Class == "KandinskyImageSRPipeline"
}

// LoadKandinskyImageSR opens a Kandinsky ImageSR bundle (a folder or a Hub
// repo id).
func LoadKandinskyImageSR(repo string, dev device.Device, o KandinskyImageSRLoadOptions) (*KandinskyImageSR, error) {
	dir, err := snapshotExcept(repo, nil)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class    string             `json:"_class_name"`
		Factors  []int              `json:"upscale_factors"`
		DefaultT map[string]float64 `json:"one_step_t_by_factor"`
		Tile     int                `json:"tile_size"`
		Overlap  *float64           `json:"overlap"`
		Scale    []float64          `json:"scale_factor"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if idx.Class != "KandinskyImageSRPipeline" {
		return nil, fmt.Errorf("kandinsky imagesr: %s is a %s, not a KandinskyImageSRPipeline", repo, idx.Class)
	}
	for _, s := range idx.Scale {
		if s != 1 {
			return nil, fmt.Errorf("kandinsky imagesr: RoPE scale_factor %v (only 1, 1, 1)", idx.Scale)
		}
	}
	p := &KandinskyImageSR{Dir: dir, Dev: dev, Factors: idx.Factors, TileSize: idx.Tile, Overlap: 0.25,
		DefaultT: map[int]float64{1: 0.05, 2: 0.15, 4: 0.244}}
	if len(p.Factors) == 0 {
		p.Factors = []int{1, 2, 4}
	}
	if p.TileSize == 0 {
		p.TileSize = 1024
	}
	if idx.Overlap != nil {
		p.Overlap = *idx.Overlap
	}
	for k, v := range idx.DefaultT {
		var f int
		if _, err := fmt.Sscan(k, &f); err != nil {
			return nil, fmt.Errorf("kandinsky imagesr: one_step_t_by_factor key %q", k)
		}
		p.DefaultT[f] = v
	}
	if err := store16(o.Storage16, true, func() (err error) {
		p.Transformer, err = models.LoadKandinskyImageSRTransformer(filepath.Join(dir, "transformer"), dev)
		return
	}); err != nil {
		return nil, fmt.Errorf("kandinsky imagesr transformer: %w", err)
	}
	if p.TileSize != 8*p.Transformer.Cfg.BakedLatentSize {
		return nil, fmt.Errorf("kandinsky imagesr: tile_size %d, but the transformer is baked for %d-pixel tiles", p.TileSize, 8*p.Transformer.Cfg.BakedLatentSize)
	}
	if p.VAE, err = models.LoadFluxVAE(filepath.Join(dir, "vae"), dev); err != nil {
		return nil, fmt.Errorf("kandinsky imagesr vae: %w", err)
	}
	if p.VAE.Encoder == nil {
		return nil, fmt.Errorf("kandinsky imagesr: the VAE has no encoder weights")
	}
	return p, nil
}

// Timestep resolves o's timestep for its factor, as the release's
// _resolve_timestep.
func (p *KandinskyImageSR) Timestep(o KandinskyImageSROptions) (float64, error) {
	f := o.Factor
	if f == 0 {
		f = 4
	}
	var t float64
	switch {
	case o.T > 0 && o.Creativity != nil:
		return 0, fmt.Errorf("kandinsky imagesr: give a timestep or a creativity level, not both")
	case o.T > 0:
		t = o.T
	case o.Creativity != nil && *o.Creativity >= 0 && *o.Creativity <= 8:
		tab, ok := KandinskyImageSRCreativity[f]
		if !ok {
			return 0, fmt.Errorf("kandinsky imagesr: creativity presets are for x1, x2 and x4")
		}
		if f == 1 && p.DefaultT[1] == kandinskyImageSRLegacyX1[4] {
			tab = kandinskyImageSRLegacyX1
		}
		t = tab[*o.Creativity]
	case o.Creativity != nil:
		return 0, fmt.Errorf("kandinsky imagesr: creativity %d (0 to 8)", *o.Creativity)
	default:
		var ok bool
		if t, ok = p.DefaultT[f]; !ok {
			return 0, fmt.Errorf("kandinsky imagesr: no default timestep for x%d", f)
		}
	}
	if !(t > 0 && t < 1) {
		return 0, fmt.Errorf("kandinsky imagesr: timestep %g outside (0, 1)", t)
	}
	if _, err := p.Transformer.Cfg.TimestepIndex(t); err != nil {
		return 0, err
	}
	return t, nil
}

func (p *KandinskyImageSR) scalar(v float32) (*tensor.Tensor, error) {
	return tensor.New([]float32{v}, []int{1}, p.Dev)
}

// EncodeTile is the release's _encode: pixels (1, 3, T, T) in [0, 1] on
// any device → the scaled latent mode (1, 16, T/8, T/8) on p.Dev.
func (p *KandinskyImageSR) EncodeTile(px *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := px.To(p.Dev)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Affine(x, 2, -1); err != nil {
		return nil, err
	}
	z, err := p.VAE.Encoder.Mode(x)
	if err != nil {
		return nil, err
	}
	return ops.Affine(z, float64(p.VAE.ScalingFactor), 0)
}

// PredictLatents is the release's _predict_latents: z − t·v for the
// scaled latent z (1, C, h, w).
func (p *KandinskyImageSR) PredictLatents(z *tensor.Tensor, t float64) (*tensor.Tensor, error) {
	ti, err := p.Transformer.Cfg.TimestepIndex(t)
	if err != nil {
		return nil, err
	}
	C, h, w := z.Dim(1), z.Dim(2), z.Dim(3)
	x, err := z.Permute(0, 2, 3, 1)
	if err == nil {
		x, err = x.Contiguous()
	}
	if err == nil {
		x, err = x.Reshape(1, 1, h, w, C)
	}
	if err != nil {
		return nil, err
	}
	v, err := p.Transformer.Forward(x, ti)
	if err != nil {
		return nil, err
	}
	if v, err = v.Reshape(1, h, w, C); err != nil {
		return nil, err
	}
	if v, err = v.Permute(0, 3, 1, 2); err == nil {
		v, err = v.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	if v, err = ops.Affine(v, float64(float32(-t)), 0); err != nil {
		return nil, err
	}
	return ops.Add(z, v)
}

// DecodeTile is the release's _decode: the corrected latent → pixels
// (1, 3, T, T) in [0, 1], on the CPU.
func (p *KandinskyImageSR) DecodeTile(z *tensor.Tensor) (*tensor.Tensor, error) {
	sc, err := p.scalar(p.VAE.ScalingFactor)
	if err != nil {
		return nil, err
	}
	u, err := ops.Div(z, sc)
	if err != nil {
		return nil, err
	}
	img, err := p.VAE.Decoder.Decode(u)
	if err != nil {
		return nil, err
	}
	if img, err = img.To(device.CPU()); err != nil {
		return nil, err
	}
	if img, err = ops.Clamp(img, -1, 1); err != nil {
		return nil, err
	}
	return ops.Affine(img, 0.5, 0.5)
}

// ksrTilePositions is the release's tile_positions.
func ksrTilePositions(length, tile, stride int) []int {
	if length <= tile {
		return []int{0}
	}
	var pos []int
	for i := 0; i < length-tile; i += stride {
		pos = append(pos, i)
	}
	if pos[len(pos)-1]+tile < length {
		pos = append(pos, length-tile)
	}
	return pos
}

// ksrWindow is the release's boundary_aware_window: a Hann window per
// axis, flat (1) on the halves that touch the image's borders.
func ksrWindow(n int, lo, hi bool) []float32 {
	w := make([]float32, n)
	for i := range w {
		w[i] = float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(float32(i)/float32(n))))
		if (lo && i < n/2) || (hi && i >= n/2) {
			w[i] = 1
		}
	}
	return w
}

// ImageToKandinskyImageSR converts img to (1, 3, H, W) RGB in [0, 1] on the
// CPU (alpha dropped, as PIL's convert("RGB")).
func ImageToKandinskyImageSR(img image.Image) (*tensor.Tensor, error) {
	b := img.Bounds()
	W, H := b.Dx(), b.Dy()
	v := make([]float32, 3*H*W)
	for y := range H {
		for x := range W {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			i := y*W + x
			v[i], v[H*W+i], v[2*H*W+i] = float32(c.R)/255, float32(c.G)/255, float32(c.B)/255
		}
	}
	return tensor.New(v, []int{1, 3, H, W}, device.CPU())
}

// KandinskyImageSRToImage converts (1, 3, H, W) in [0, 1] to 8-bit RGB as
// the release's tensor_to_pil (x·255 clamped, truncated).
func KandinskyImageSRToImage(t *tensor.Tensor) (*image.NRGBA, error) {
	c, err := t.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	H, W := c.Dim(2), c.Dim(3)
	v := tensor.MustSlice[float32](c)
	img := image.NewNRGBA(image.Rect(0, 0, W, H))
	q := func(f float32) uint8 { return uint8(min(max(f*255, 0), 255)) }
	for y := range H {
		for x := range W {
			i := y*W + x
			img.SetNRGBA(x, y, color.NRGBA{q(v[i]), q(v[H*W+i]), q(v[2*H*W+i]), 255})
		}
	}
	return img, nil
}

// Upscale super-resolves px (1, 3, H, W) in [0, 1] (CPU) to
// (1, 3, f·H, f·W) in [0, 1] on the CPU.
func (p *KandinskyImageSR) Upscale(px *tensor.Tensor, o KandinskyImageSROptions) (*tensor.Tensor, error) {
	f := o.Factor
	if f == 0 {
		f = 4
	}
	ok := false
	for _, g := range p.Factors {
		ok = ok || g == f
	}
	if !ok {
		return nil, fmt.Errorf("kandinsky imagesr: this bundle supports x%v, not x%d", p.Factors, f)
	}
	ts := p.TileSize
	if ts%f != 0 {
		return nil, fmt.Errorf("kandinsky imagesr: tile size %d not divisible by %d", ts, f)
	}
	overlap := p.Overlap
	if o.Overlap > 0 {
		overlap = o.Overlap
	}
	if overlap < 0 || overlap >= 1 {
		return nil, fmt.Errorf("kandinsky imagesr: overlap %g outside [0, 1)", overlap)
	}
	t, err := p.Timestep(o)
	if err != nil {
		return nil, err
	}
	c, err := px.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	H0, W0 := c.Dim(2), c.Dim(3)
	src := tensor.MustSlice[float32](c)
	lq := ts / f
	stride := max(1, int(float64(lq)*(1-overlap)))
	// Pad by replication up to one tile.
	H, W := max(H0, lq), max(W0, lq)
	pad := make([]float32, 3*H*W)
	for ch := range 3 {
		for y := range H {
			for x := range W {
				pad[(ch*H+y)*W+x] = min(max(src[(ch*H0+min(y, H0-1))*W0+min(x, W0-1)], 0), 1)
			}
		}
	}
	tops, lefts := ksrTilePositions(H, lq, stride), ksrTilePositions(W, lq, stride)
	OH, OW := H*f, W*f
	acc := make([]float32, 3*OH*OW)
	wsum := make([]float32, OH*OW)
	tile := make([]float32, 3*lq*lq)
	done, total := 0, len(tops)*len(lefts)
	for r, top := range tops {
		for cI, left := range lefts {
			for ch := range 3 {
				for y := range lq {
					copy(tile[(ch*lq+y)*lq:(ch*lq+y+1)*lq], pad[(ch*H+top+y)*W+left:(ch*H+top+y)*W+left+lq])
				}
			}
			in := tile
			if f != 1 {
				in = models.BicubicResize(tile, 3, lq, lq, ts, ts)
				for i, v := range in {
					in[i] = min(max(v, 0), 1)
				}
			}
			x, err := tensor.New(append([]float32(nil), in...), []int{1, 3, ts, ts}, device.CPU())
			if err != nil {
				return nil, err
			}
			z, err := p.EncodeTile(x)
			if err != nil {
				return nil, err
			}
			if z, err = p.PredictLatents(z, t); err != nil {
				return nil, err
			}
			y, err := p.DecodeTile(z)
			if err != nil {
				return nil, err
			}
			if y, err = y.Contiguous(); err != nil {
				return nil, err
			}
			out := tensor.MustSlice[float32](y)
			wy := ksrWindow(ts, r == 0, r == len(tops)-1)
			wx := ksrWindow(ts, cI == 0, cI == len(lefts)-1)
			th, tl := top*f, left*f
			for yy := range ts {
				for xx := range ts {
					w := wy[yy] * wx[xx]
					oi := (th+yy)*OW + tl + xx
					wsum[oi] += w
					for ch := range 3 {
						acc[ch*OH*OW+oi] += out[(ch*ts+yy)*ts+xx] * w
					}
				}
			}
			done++
			if o.Progress != nil {
				o.Progress(done, total)
			}
			releaseMemory()
		}
	}
	FH, FW := H0*f, W0*f
	res := make([]float32, 3*FH*FW)
	for ch := range 3 {
		for y := range FH {
			for x := range FW {
				i := y*OW + x
				res[(ch*FH+y)*FW+x] = acc[ch*OH*OW+i] / max(wsum[i], 1e-6)
			}
		}
	}
	return tensor.New(res, []int{1, 3, FH, FW}, device.CPU())
}
