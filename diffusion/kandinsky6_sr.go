package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"

	"github.com/sushvibez/light/models"
)

// Kandinsky 6.0 VSR (kandinskylab, MIT): video super-resolution x2, x2.25
// or x4, diffusers' Kandinsky6SRPipeline. The clip is encoded whole by the
// K-VAE; tiles of the latent video (at the trained tile size, 512 x 512 /
// 512 x 768 / 768 x 512 output pixels, the one closest to the clip's aspect,
// overlapping by at least 20%) are upscaled by the latent upscaler, mixed
// with Gaussian noise (variance preserving, 0.7), refined by the SR
// transformer in 2 PiFlow steps (its input: the latent, a zero anchor
// latent and a zero anchor mask), decoded, and blended with Hann windows.
// x2.25 resizes the clip 1.125x bilinear first, then runs x2.

// Kandinsky6SR is a loaded pipeline.
type Kandinsky6SR struct {
	Dir         string
	Dev         device.Device
	Transformer *models.Kandinsky6SRTransformer
	VAE         *models.Kandinsky6SRVAE
	Upscalers   map[int]*models.Kandinsky6SRUpscaler
	Scales      []int
	Sched       *PiFlow
	sc          piflowConfig
}

type piflowConfig struct {
	Shift    float32 `json:"shift"`
	NGrid    int     `json:"n_grid"`
	Eps      float32 `json:"eps"`
	Final    float32 `json:"final_step_size_scale"`
	Substeps int     `json:"num_policy_substeps"`
	NFE      int     `json:"nfe"`
}

// Kandinsky6SRLoadOptions are the load-time settings.
type Kandinsky6SRLoadOptions struct {
	// Storage16 keeps the transformer's large linears in BF16 (as
	// released); the modulations, the VAE and the upscalers stay F32.
	Storage16 bool
	// Scales are the upscalers to load now (nil: on first use).
	Scales []int
}

// Kandinsky6SROptions are one clip's settings.
type Kandinsky6SROptions struct {
	Scale      float64 // 2, 2.25 (default) or 4
	Steps      int     // denoising steps per tile (default 2, as distilled)
	LQNoise    float64 // noise mixed into the low-resolution latents (default 0.7)
	MinOverlap float64 // minimum tile overlap fraction (default 0.2)
	Seed       int64
	// Noise, when set, gives tile i's starting noise (T·h·w·64 values,
	// channel-last) in place of the seeded draws.
	Noise func(tile, n int) ([]float32, error)
	// Progress, when set, is called after each tile.
	Progress func(done, total int)
}

// IsKandinsky6SR reports whether dir is a Kandinsky6SRPipeline folder.
func IsKandinsky6SR(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return false
	}
	var idx struct {
		Class string `json:"_class_name"`
	}
	return json.Unmarshal(raw, &idx) == nil && idx.Class == "Kandinsky6SRPipeline"
}

// LoadKandinsky6SR opens a Kandinsky6SRPipeline folder or Hub repo.
func LoadKandinsky6SR(repo string, dev device.Device, o Kandinsky6SRLoadOptions) (*Kandinsky6SR, error) {
	dir, err := snapshotExcept(repo, nil)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class     string    `json:"_class_name"`
		Scheduler [2]string `json:"scheduler"`
		Upscaler  []string  `json:"latent_upscaler"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if idx.Class != "Kandinsky6SRPipeline" {
		return nil, fmt.Errorf("kandinsky6 sr: %s is a %s, not a Kandinsky6SRPipeline", repo, idx.Class)
	}
	if idx.Scheduler[1] != "PiflowScheduler" {
		return nil, fmt.Errorf("kandinsky6 sr: only the distilled checkpoints (PiflowScheduler) are supported, %s uses %s", repo, idx.Scheduler[1])
	}
	if len(idx.Upscaler) != 2 || idx.Upscaler[1] == "" {
		return nil, fmt.Errorf("kandinsky6 sr: %s has no latent upscaler (the pixel-tile route is not ported)", repo)
	}
	p := &Kandinsky6SR{Dir: dir, Dev: dev, Upscalers: map[int]*models.Kandinsky6SRUpscaler{}}
	p.sc = piflowConfig{Shift: 5, NGrid: 10, Eps: 1e-6, Final: 0.5, Substeps: 128, NFE: 2}
	if raw, err := os.ReadFile(filepath.Join(dir, "scheduler", "scheduler_config.json")); err == nil {
		if err := json.Unmarshal(raw, &p.sc); err != nil {
			return nil, err
		}
	}
	if p.Sched, err = p.schedule(p.sc.NFE); err != nil {
		return nil, err
	}
	if p.Scales, _, err = models.Kandinsky6SRUpscalerScales(filepath.Join(dir, "latent_upscaler")); err != nil {
		return nil, fmt.Errorf("kandinsky6 sr latent_upscaler: %w", err)
	}
	if err := store16(o.Storage16, false, func() (err error) {
		p.Transformer, err = models.LoadKandinsky6SRTransformer(filepath.Join(dir, "transformer"), dev)
		return
	}); err != nil {
		return nil, fmt.Errorf("kandinsky6 sr transformer: %w", err)
	}
	if p.Transformer.Cfg.OutVisualDim != p.sc.NGrid*p.Transformer.Cfg.InVisualDim {
		return nil, fmt.Errorf("kandinsky6 sr: out_visual_dim %d is not n_grid %d x %d", p.Transformer.Cfg.OutVisualDim, p.sc.NGrid, p.Transformer.Cfg.InVisualDim)
	}
	if p.VAE, err = models.LoadKandinsky6SRVAE(filepath.Join(dir, "vae"), dev); err != nil {
		return nil, fmt.Errorf("kandinsky6 sr vae: %w", err)
	}
	for _, s := range o.Scales {
		if _, err := p.upscaler(s); err != nil {
			return nil, err
		}
	}
	return p, nil
}

func (p *Kandinsky6SR) schedule(steps int) (*PiFlow, error) {
	return NewPiFlowWith(steps, p.sc.Shift, p.sc.NGrid, p.sc.Eps, p.sc.Final, p.sc.Substeps)
}

func (p *Kandinsky6SR) upscaler(scale int) (*models.Kandinsky6SRUpscaler, error) {
	if u := p.Upscalers[scale]; u != nil {
		return u, nil
	}
	u, err := models.LoadKandinsky6SRUpscaler(filepath.Join(p.Dir, "latent_upscaler"), scale, p.Dev)
	if err != nil {
		return nil, fmt.Errorf("kandinsky6 sr latent_upscaler: %w", err)
	}
	p.Upscalers[scale] = u
	return u, nil
}

// TilePositions is diffusers' _tile_positions: evenly spread, snap-aligned
// starts covering [0, length − tile] with at least minOverlap of a tile
// shared between neighbours.
func TilePositions(length, tile int, minOverlap float64, snap int) []int {
	if tile >= length {
		return []int{0}
	}
	span := (length - tile) / snap
	stride := max(1, int(math.Floor(float64(tile)*(1-minOverlap)/float64(snap))))
	count := int(math.Ceil(float64(span)/float64(stride))) + 1
	out := make([]int, count)
	for i := range out {
		out[i] = int(math.RoundToEven(float64(i*span)/float64(count-1))) * snap
	}
	return out
}

// hannWindow is _hann_window_2d's 1-D factor: torch.hann_window(n + 2)
// (periodic) without its ends.
func hannWindow(n int) []float32 {
	N := n + 2
	w := make([]float32, n)
	for i := range w {
		w[i] = float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i+1)/float64(N)))
	}
	return w
}

// Kandinsky6SRPlan is a clip's tiling.
type Kandinsky6SRPlan struct {
	TilingScale         int     // 2 or 4
	PreUpscale          float64 // 1.125 for x2.25, else 1
	Height, Width       int     // the clip's size after the pre-upscale
	BaseH, BaseW        int     // output tile size
	TileH, TileW        int     // input tile size
	Tops, Lefts         []int
	OutHeight, OutWidth int
}

// Plan is the pipeline's tiling of an H x W clip for scale.
func (p *Kandinsky6SR) Plan(H, W int, scale, minOverlap float64) (*Kandinsky6SRPlan, error) {
	pl := &Kandinsky6SRPlan{PreUpscale: 1}
	switch scale {
	case 2, 4:
		pl.TilingScale = int(scale)
	case 2.25:
		pl.TilingScale, pl.PreUpscale = 2, 1.125
	default:
		return nil, fmt.Errorf("kandinsky6 sr: scale %g (2, 2.25 or 4)", scale)
	}
	if !(minOverlap >= 0 && minOverlap < 1) {
		return nil, fmt.Errorf("kandinsky6 sr: min overlap %g, want [0, 1)", minOverlap)
	}
	snap := p.VAE.SpatialScale()
	if pl.PreUpscale != 1 {
		H = int(math.RoundToEven(float64(H)*pl.PreUpscale/float64(snap))) * snap
		W = int(math.RoundToEven(float64(W)*pl.PreUpscale/float64(snap))) * snap
	}
	pl.Height, pl.Width = H, W
	best := math.Inf(1)
	for _, ts := range p.Transformer.Cfg.TileSizes {
		if d := math.Abs(float64(ts[1])/float64(ts[0]) - float64(W)/float64(H)); d < best {
			best, pl.BaseH, pl.BaseW = d, ts[0], ts[1]
		}
	}
	ts := pl.TilingScale
	if pl.BaseH%(snap*ts) != 0 || pl.BaseW%(snap*ts) != 0 {
		return nil, fmt.Errorf("kandinsky6 sr: tile %dx%d not divisible by %d", pl.BaseH, pl.BaseW, snap*ts)
	}
	pl.TileH, pl.TileW = pl.BaseH/ts, pl.BaseW/ts
	if H < pl.TileH || W < pl.TileW {
		return nil, fmt.Errorf("kandinsky6 sr: the clip must be at least %dx%d pixels (height x width) for x%g, got %dx%d",
			pl.TileH, pl.TileW, scale, H, W)
	}
	pl.Tops = TilePositions(H, pl.TileH, minOverlap, snap)
	pl.Lefts = TilePositions(W, pl.TileW, minOverlap, snap)
	pl.OutHeight, pl.OutWidth = H*ts, W*ts
	return pl, nil
}

// PreUpscale resizes a clip (1, 3, F, H, W) bilinearly (align_corners
// false) to h x w, as the x2.25 route does.
func PreUpscale(video *tensor.Tensor, h, w int) (*tensor.Tensor, error) {
	F, H, W := video.Dim(2), video.Dim(3), video.Dim(4)
	if H == h && W == w {
		return video, nil
	}
	fr, err := video.Reshape(3, F, H, W)
	if err != nil {
		return nil, err
	}
	if fr, err = permuteContigD(fr, 1, 0, 2, 3); err != nil {
		return nil, err
	}
	if fr, err = ops.UpsampleBilinear2d(fr, h, w, false); err != nil {
		return nil, err
	}
	if fr, err = permuteContigD(fr, 1, 0, 2, 3); err != nil {
		return nil, err
	}
	return fr.Reshape(1, 3, F, h, w)
}

// EncodeVideo is encode_video: a clip (1, 3, F, H, W) in [−1, 1] to K-VAE
// latents times the scaling factor (the K-VAE takes pixels/128 − 1).
func (p *Kandinsky6SR) EncodeVideo(video *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := toF32(video)
	if err != nil {
		return nil, err
	}
	if x, err = x.To(p.Dev); err != nil {
		return nil, err
	}
	if x, err = ops.Affine(x, 127.5/128, 127.5/128-1); err != nil {
		return nil, err
	}
	z, err := p.VAE.Encode(x)
	if err != nil {
		return nil, err
	}
	return ops.Affine(z, p.VAE.Cfg.ScalingFactor, 0)
}

// DecodeLatents is decode_latents: scaled latents (1, 64, T, h, w) to a
// clip (1, 3, F, 16h, 16w) clamped to [−1, 1].
func (p *Kandinsky6SR) DecodeLatents(z *tensor.Tensor) (*tensor.Tensor, error) {
	z, err := toF32(z)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Affine(z, 1/p.VAE.Cfg.ScalingFactor, 0); err != nil {
		return nil, err
	}
	y, err := p.VAE.Decode(z)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Affine(y, 128/127.5, 128/127.5-1); err != nil {
		return nil, err
	}
	return ops.Clamp(y, -1, 1)
}

// UpscaleLatents runs the bank's upscaler for scale on scaled latents.
func (p *Kandinsky6SR) UpscaleLatents(z *tensor.Tensor, scale int) (*tensor.Tensor, error) {
	u, err := p.upscaler(scale)
	if err != nil {
		return nil, err
	}
	return u.Forward(z)
}

// TransformerOutput is one transformer call on a channel-last latent tile
// x (T·h·w·64 values) at step i's timestep of sched; it returns the raw
// output (T·h·w·640).
func (p *Kandinsky6SR) TransformerOutput(x []float32, T, h, w int, t float32) ([]float32, error) {
	C := p.Transformer.Cfg.InVisualDim
	in := make([]float32, T*h*w*(2*C+1))
	for i := range T * h * w {
		copy(in[i*(2*C+1):][:C], x[i*C:][:C])
	}
	xt, err := tensor.New(in, []int{1, T, h, w, 2*C + 1}, device.CPU())
	if err != nil {
		return nil, err
	}
	if xt, err = xt.To(p.Dev); err != nil {
		return nil, err
	}
	o, err := p.Transformer.Forward(xt, t)
	if err != nil {
		return nil, err
	}
	if o, err = o.To(device.CPU()); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	return tensor.ToSlice[float32](o)
}

// toChannelLast turns latents (1, C, T, h, w) into host values in (T, h,
// w, C) order.
func toChannelLast(z *tensor.Tensor) ([]float32, error) {
	C, T, h, w := z.Dim(1), z.Dim(2), z.Dim(3), z.Dim(4)
	y, err := z.Reshape(C, T*h*w)
	if err != nil {
		return nil, err
	}
	if y, err = permuteContigD(y, 1, 0); err != nil {
		return nil, err
	}
	if y, err = y.To(device.CPU()); err != nil {
		return nil, err
	}
	if y, err = y.Contiguous(); err != nil {
		return nil, err
	}
	return tensor.ToSlice[float32](y)
}

// fromChannelLast is toChannelLast's inverse, on dev.
func fromChannelLast(x []float32, C, T, h, w int, dev device.Device) (*tensor.Tensor, error) {
	y, err := tensor.New(x, []int{T * h * w, C}, device.CPU())
	if err != nil {
		return nil, err
	}
	if y, err = y.To(dev); err != nil {
		return nil, err
	}
	if y, err = permuteContigD(y, 1, 0); err != nil {
		return nil, err
	}
	return y.Reshape(1, C, T, h, w)
}

// Denoise refines a low-resolution latent tile lq (1, 64, T, h, w): the
// noise mixed in (lqNoise, variance preserving), then the PiFlow steps.
// onStep, when set, sees each step's input and output latents (channel-
// last). It returns the refined latents (1, 64, T, h, w).
func (p *Kandinsky6SR) Denoise(lq *tensor.Tensor, noise []float32, steps int, lqNoise float64,
	onStep func(i int, in, out []float32)) (*tensor.Tensor, error) {
	C, T, h, w := lq.Dim(1), lq.Dim(2), lq.Dim(3), lq.Dim(4)
	x, err := toChannelLast(lq)
	if err != nil {
		return nil, err
	}
	if len(noise) != len(x) {
		return nil, fmt.Errorf("kandinsky6 sr: %d noise values for a tile of %d", len(noise), len(x))
	}
	a, b := float32(math.Sqrt(1-lqNoise*lqNoise)), float32(lqNoise)
	for i := range x {
		x[i] = a*x[i] + b*noise[i]
	}
	sched := p.Sched
	if steps != len(sched.Raw) {
		if sched, err = p.schedule(steps); err != nil {
			return nil, err
		}
	}
	for i, t := range sched.Timesteps {
		var in []float32
		if onStep != nil {
			in = append([]float32(nil), x...)
		}
		u, err := p.TransformerOutput(x, T, h, w, t)
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 sr step %d: %w", i, err)
		}
		if err := sched.Step(u, x, C, i); err != nil {
			return nil, err
		}
		if onStep != nil {
			onStep(i, in, x)
		}
	}
	return fromChannelLast(x, C, T, h, w, p.Dev)
}

// Upscale super-resolves a clip (1, 3, F, H, W) in [−1, 1] (F = 1 + 4k, H
// and W multiples of 16) and returns (1, 3, F, sH', sW') in [−1, 1].
func (p *Kandinsky6SR) Upscale(video *tensor.Tensor, o Kandinsky6SROptions) (*tensor.Tensor, error) {
	if o.Scale == 0 {
		o.Scale = 2.25
	}
	if o.Steps == 0 {
		o.Steps = 2
	}
	if o.LQNoise == 0 {
		o.LQNoise = 0.7
	}
	if o.MinOverlap == 0 {
		o.MinOverlap = 0.2
	}
	if !(o.LQNoise > 0 && o.LQNoise <= 1) {
		return nil, fmt.Errorf("kandinsky6 sr: lq noise %g, want (0, 1]", o.LQNoise)
	}
	if video.Rank() != 5 || video.Dim(0) != 1 || video.Dim(1) != 3 {
		return nil, fmt.Errorf("kandinsky6 sr: clip %v, want (1, 3, F, H, W)", video.Shape())
	}
	F := video.Dim(2)
	if (F-1)%p.VAE.TemporalScale() != 0 {
		return nil, fmt.Errorf("kandinsky6 sr: the clip must have 1 + 4k frames, has %d", F)
	}
	snap := p.VAE.SpatialScale()
	if video.Dim(3)%snap != 0 || video.Dim(4)%snap != 0 {
		return nil, fmt.Errorf("kandinsky6 sr: frame size %dx%d is not a multiple of %d", video.Dim(4), video.Dim(3), snap)
	}
	pl, err := p.Plan(video.Dim(3), video.Dim(4), o.Scale, o.MinOverlap)
	if err != nil {
		return nil, err
	}
	v, err := toF32(video)
	if err == nil {
		v, err = v.To(p.Dev)
	}
	if err == nil {
		v, err = PreUpscale(v, pl.Height, pl.Width)
	}
	if err != nil {
		return nil, err
	}
	z, err := p.EncodeVideo(v)
	if err != nil {
		return nil, fmt.Errorf("kandinsky6 sr encode: %w", err)
	}
	ts := pl.TilingScale
	OH, OW := pl.OutHeight, pl.OutWidth
	acc := make([]float32, 3*F*OH*OW)
	weight := make([]float32, OH*OW)
	wy, wx := hannWindow(pl.BaseH), hannWindow(pl.BaseW)
	for _, top := range pl.Tops {
		for _, left := range pl.Lefts {
			for y := range pl.BaseH {
				row := weight[(top*ts+y)*OW+left*ts:][:pl.BaseW]
				for x := range row {
					row[x] += wy[y] * wx[x]
				}
			}
		}
	}
	rng := rand.New(rand.NewSource(o.Seed))
	n, total := 0, len(pl.Tops)*len(pl.Lefts)
	for _, top := range pl.Tops {
		for _, left := range pl.Lefts {
			c, err := z.Narrow(3, top/snap, pl.TileH/snap)
			if err == nil {
				c, err = c.Narrow(4, left/snap, pl.TileW/snap)
			}
			if err == nil {
				c, err = c.Contiguous()
			}
			if err != nil {
				return nil, err
			}
			lq, err := p.UpscaleLatents(c, ts)
			if err != nil {
				return nil, fmt.Errorf("kandinsky6 sr tile %d upscaler: %w", n, err)
			}
			cnt := lq.NumElements()
			var noise []float32
			if o.Noise != nil {
				if noise, err = o.Noise(n, cnt); err != nil {
					return nil, err
				}
			} else {
				noise = randnF32(rng, cnt)
			}
			x, err := p.Denoise(lq, noise, o.Steps, o.LQNoise, nil)
			if err != nil {
				return nil, fmt.Errorf("kandinsky6 sr tile %d: %w", n, err)
			}
			d, err := p.DecodeLatents(x)
			if err == nil {
				d, err = d.To(device.CPU())
			}
			if err == nil {
				d, err = d.Contiguous()
			}
			if err != nil {
				return nil, fmt.Errorf("kandinsky6 sr tile %d decode: %w", n, err)
			}
			px, err := tensor.ToSlice[float32](d)
			if err != nil {
				return nil, err
			}
			if d.Dim(2) != F || d.Dim(3) != pl.BaseH || d.Dim(4) != pl.BaseW {
				return nil, fmt.Errorf("kandinsky6 sr: tile decoded to %v", d.Shape())
			}
			for cf := range 3 * F {
				for y := range pl.BaseH {
					src := px[(cf*pl.BaseH+y)*pl.BaseW:][:pl.BaseW]
					dst := acc[(cf*OH+top*ts+y)*OW+left*ts:][:pl.BaseW]
					for x := range dst {
						dst[x] += src[x] * (wy[y] * wx[x])
					}
				}
			}
			n++
			if o.Progress != nil {
				o.Progress(n, total)
			}
			releaseMemory()
		}
	}
	for cf := range 3 * F {
		plane := acc[cf*OH*OW:][:OH*OW]
		for i := range plane {
			plane[i] = min(max(plane[i]/weight[i], -1), 1)
		}
	}
	return tensor.New(acc, []int{1, 3, F, OH, OW}, device.CPU())
}

// Kandinsky6SRFrames turns frames into a clip (1, 3, F, H, W) in [−1, 1]
// (VideoProcessor.preprocess_video on same-size frames: pixels/127.5 − 1).
func Kandinsky6SRFrames(frames []image.Image) (*tensor.Tensor, error) {
	if len(frames) == 0 {
		return nil, fmt.Errorf("kandinsky6 sr: no frames")
	}
	b := frames[0].Bounds()
	W, H, F := b.Dx(), b.Dy(), len(frames)
	px := make([]float32, 3*F*H*W)
	for f, im := range frames {
		if im.Bounds().Dx() != W || im.Bounds().Dy() != H {
			return nil, fmt.Errorf("kandinsky6 sr: frame %d is %v, frame 0 %dx%d", f, im.Bounds().Size(), W, H)
		}
		ib := im.Bounds()
		for y := range H {
			for x := range W {
				r, g, bb, _ := color.NRGBAModel.Convert(im.At(ib.Min.X+x, ib.Min.Y+y)).RGBA()
				for c, v := range [3]uint32{r >> 8, g >> 8, bb >> 8} {
					px[((c*F+f)*H+y)*W+x] = float32(v)/127.5 - 1
				}
			}
		}
	}
	return tensor.New(px, []int{1, 3, F, H, W}, device.CPU())
}

// Kandinsky6SRToFrames turns a clip (1, 3, F, H, W) in [−1, 1] into
// frames (postprocess: (x + 1)/2, rounded to 8 bits).
func Kandinsky6SRToFrames(v *tensor.Tensor) ([]image.Image, error) {
	c, err := v.To(device.CPU())
	if err == nil {
		c, err = c.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	px, err := tensor.ToSlice[float32](c)
	if err != nil {
		return nil, err
	}
	F, H, W := v.Dim(2), v.Dim(3), v.Dim(4)
	out := make([]image.Image, F)
	q := func(x float32) uint8 {
		return uint8(math.RoundToEven(float64(min(max(x/2+0.5, 0), 1)) * 255))
	}
	for f := range F {
		im := image.NewNRGBA(image.Rect(0, 0, W, H))
		for y := range H {
			for x := range W {
				i := im.PixOffset(x, y)
				for ch := range 3 {
					im.Pix[i+ch] = q(px[((ch*F+f)*H+y)*W+x])
				}
				im.Pix[i+3] = 255
			}
		}
		out[f] = im
	}
	return out, nil
}
