package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Helios is diffusers' HeliosPipeline and HeliosPyramidPipeline (Helios-Base,
// -Mid and -Distilled, 14B): Wan2.1's text encoder, DiT and VAE making a long
// video 33 frames at a time, each chunk conditioned on 20 earlier latent
// frames (models.HeliosHistory). Text-to-video, image-to-video and video
// continuation; the length has no fixed limit and memory stays flat.
type Helios struct {
	*Wan
	Sched     *HeliosScheduler
	Pyramid   bool // three stages from a quarter of the size up (Mid, Distilled)
	ZeroStar  bool // CFG-Zero* guidance (Mid)
	Distilled bool // few steps without guidance

	blockL [4][4]float32 // heliosBlockChol of the scheduler's gamma
}

// Helios' windows, in latent frames: a chunk, and the memory before it
// (history_sizes 16, 2 and 1, plus the first frame of the video).
const (
	heliosChunk = 9
	heliosLong  = 16
	heliosMid   = 2
	heliosPast  = heliosLong + heliosMid + 1
)

// HeliosNegative is the negative prompt of the model card.
const HeliosNegative = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

// IsHeliosClass reports whether a model_index.json class is a Helios pipeline.
func IsHeliosClass(class string) bool {
	return class == "HeliosPipeline" || class == "HeliosPyramidPipeline"
}

// LoadHelios loads a Helios pipeline folder or Hub repo, such as
// BestWishYsh/Helios-Base, -Mid or -Distilled.
func LoadHelios(repo string, dev device.Device, o WanLoadOptions) (*Helios, error) {
	w, err := loadWan(repo, dev, o, "HeliosPipeline", "HeliosPyramidPipeline")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(w.dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class     string `json:"_class_name"`
		ZeroStar  bool   `json:"is_cfg_zero_star"`
		Distilled bool   `json:"is_distilled"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	p := &Helios{Wan: w, Pyramid: idx.Class == "HeliosPyramidPipeline", ZeroStar: idx.ZeroStar, Distilled: idx.Distilled}
	if p.Sched, err = LoadHeliosScheduler(filepath.Join(w.dir, "scheduler")); err != nil {
		return nil, err
	}
	if p.Pyramid != (p.Sched.Stages > 1) || p.Distilled != p.Sched.DMD {
		return nil, fmt.Errorf("helios: a %s (distilled: %v) with a %d-stage %s", idx.Class, idx.Distilled, p.Sched.Stages, p.Sched.Class)
	}
	p.blockL = heliosBlockChol(p.Sched.Gamma)
	if w.VAE.Cfg.ZDim != w.inC {
		return nil, fmt.Errorf("helios: transformer in_channels %d, VAE z_dim %d", w.inC, w.VAE.Cfg.ZDim)
	}
	return p, nil
}

// HeliosOptions control one generation.
type HeliosOptions struct {
	Prompt, NegativePrompt string
	PromptIDs, NegativeIDs []int64 // replace the tokenized prompts
	// Image starts the video from a picture; Video continues a clip of at
	// least ChunkFrames frames (the result holds the new frames only). Both
	// are resized to Width x Height.
	Image         image.Image
	Video         []image.Image
	Width, Height int // default 640 x 384; multiples of 16 (64 for Mid and Distilled)
	Frames        int // rounded up to whole chunks of 33 (then 1 + 4k); default 132
	// Steps are the denoising steps per chunk: one number for Base (default
	// 50), one per stage for Mid (20, 20, 20) and Distilled (2, 2, 2). A
	// single number for a staged model counts for each stage.
	Steps    []int
	Guidance float32 // default 5; Distilled runs without
	// PlainFirstChunk keeps a distilled model's first chunk at the normal
	// step count instead of twice that (is_amplify_first_chunk).
	PlainFirstChunk bool
	// SecondChunkFrame takes the first frame of the second chunk as the one
	// the whole video remembers (is_skip_first_chunk), for image and video
	// inputs whose first chunks barely move.
	SecondChunkFrame  bool
	NoiseMin          float64 // noise added to image and video latents, default 0.111 to 0.135
	NoiseMax          float64
	MaxSequenceLength int // default 512
	Seed              uint64
	SeparateCFG       bool // two DiT passes in turn instead of a batch of two
	// Normal and Uniform, when set, replace the random numbers (reference runs).
	Normal, Uniform func(n int) []float32
	// OnStep sees the latents after each step; OnFrames receives the decoded
	// frames (1, 3, f, H, W) in [0, 1] on the CPU as they are made, and the
	// result then holds no video.
	OnStep   func(s HeliosStep, x *tensor.Tensor)
	OnFrames func(frames *tensor.Tensor) error
}

// HeliosStep is a place in a generation, counted from 0; Steps is the number
// of steps of this chunk.
type HeliosStep struct{ Chunk, Chunks, Step, Steps int }

// HeliosResult is the generated clip.
type HeliosResult struct {
	Video   *tensor.Tensor // (1, 3, F, H, W) in [0, 1] on the CPU (nil with OnFrames)
	Latents *tensor.Tensor // (1, C, 9·chunks, h, w), normalised, on the CPU
	IDs     []int64
}

// ChunkFrames is the number of frames made at a time (33).
func (p *Helios) ChunkFrames() int { return (heliosChunk-1)*p.VAE.TemporalScale() + 1 }

// Chunks is how many chunks a video of frames frames takes, and OutFrames
// how many frames come out of them.
func (p *Helios) Chunks(frames int) int {
	n := p.ChunkFrames()
	return max(1, (frames+n-1)/n)
}

// OutFrames is the frame count of a video asked to have frames frames.
func (p *Helios) OutFrames(frames int) int {
	t := p.VAE.TemporalScale()
	return (p.Chunks(frames)*p.ChunkFrames()-1)/t*t + 1
}

// DefaultSteps are the model card's steps for Steps nil.
func (p *Helios) DefaultSteps() []int {
	n := 50
	switch {
	case p.Distilled:
		n = 2
	case p.Pyramid:
		n = 20
	}
	out := make([]int, p.Sched.Stages)
	for i := range out {
		out[i] = n
	}
	return out
}

// DefaultGuidance is the model card's guidance scale.
func (p *Helios) DefaultGuidance() float32 {
	if p.Distilled {
		return 1
	}
	return 5
}

// SizeUnit is what Width and Height must be multiples of.
func (p *Helios) SizeUnit() int { return p.VAE.SpatialScale() * 2 << (p.Sched.Stages - 1) }

// FPS is the frame rate of the model's videos.
func (p *Helios) FPS() float64 { return 24 }

// Generate runs text-to-video, image-to-video or video continuation.
func (p *Helios) Generate(o HeliosOptions) (*HeliosResult, error) {
	if o.Width == 0 {
		o.Width = 640
	}
	if o.Height == 0 {
		o.Height = 384
	}
	if o.Frames == 0 {
		o.Frames = 132
	}
	if o.Guidance == 0 {
		o.Guidance = p.DefaultGuidance()
	}
	if o.MaxSequenceLength == 0 {
		o.MaxSequenceLength = 512
	}
	if o.NoiseMin == 0 && o.NoiseMax == 0 {
		o.NoiseMin, o.NoiseMax = 0.111, 0.135
	}
	steps := o.Steps
	if len(steps) == 0 {
		steps = p.DefaultSteps()
	}
	if len(steps) == 1 {
		for len(steps) < p.Sched.Stages {
			steps = append(steps[:len(steps):len(steps)], steps[0])
		}
	}
	if len(steps) != p.Sched.Stages {
		return nil, fmt.Errorf("helios: %d step counts for %d stages", len(steps), p.Sched.Stages)
	}
	for _, n := range steps {
		if n < 1 {
			return nil, fmt.Errorf("helios: %d steps", n)
		}
	}
	if u := p.SizeUnit(); o.Width < u || o.Height < u || o.Width%u != 0 || o.Height%u != 0 {
		return nil, fmt.Errorf("helios: width and height must be multiples of %d", u)
	}
	cfg := o.Guidance > 1
	if cfg && p.Distilled {
		return nil, fmt.Errorf("helios: the distilled model runs without guidance")
	}
	if o.Image != nil && o.Video != nil {
		return nil, fmt.Errorf("helios: an image or a video, not both")
	}
	if o.Video != nil && len(o.Video) < p.ChunkFrames() {
		return nil, fmt.Errorf("helios: the video to continue has %d frames, needs at least %d", len(o.Video), p.ChunkFrames())
	}
	if o.Normal == nil || o.Uniform == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		fill := func(f func() float32) func(int) []float32 {
			return func(n int) []float32 {
				v := make([]float32, n)
				for i := range v {
					v[i] = f()
				}
				return v
			}
		}
		o.Normal = fill(func() float32 { return float32(rng.NormFloat64()) })
		o.Uniform = fill(rng.Float32)
	}
	pt := newPhaseTimer()
	embeds, neg, ids, err := p.promptStates(o.Prompt, o.NegativePrompt, o.PromptIDs, o.NegativeIDs, o.MaxSequenceLength, cfg, pt)
	if err != nil {
		return nil, err
	}

	// The memory, on the CPU: past is the last latent frames, anchor the
	// first one, which every chunk sees.
	C, h, w := p.inC, o.Height/p.VAE.SpatialScale(), o.Width/p.VAE.SpatialScale()
	cpu := device.CPU()
	past, err := tensor.Zeros(dtype.F32, []int{1, C, heliosPast, h, w}, cpu)
	if err != nil {
		return nil, err
	}
	anchor, start, err := p.startLatents(&o)
	if err != nil {
		return nil, err
	}
	if start != nil {
		if past, err = heliosPush(past, start); err != nil {
			return nil, err
		}
		pt.mark("encode input", nil)
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	g := &heliosGuide{p: p, scale: o.Guidance, cond: embeds, uncond: neg}
	if cfg && !o.SeparateCFG {
		if g.both, err = ops.Concat([]*tensor.Tensor{embeds, neg}, 0); err != nil {
			return nil, err
		}
	}

	chunks, left := p.Chunks(o.Frames), p.OutFrames(o.Frames)
	var latents, clips []*tensor.Tensor
	for k := range chunks {
		first := anchor
		if first == nil {
			if first, err = tensor.Zeros(dtype.F32, []int{1, C, 1, h, w}, cpu); err != nil {
				return nil, err
			}
		}
		if err := g.setHistory(past, first); err != nil {
			return nil, err
		}
		x, err := p.chunk(&o, g, steps, k, chunks, h, w, pt)
		if err != nil {
			return nil, fmt.Errorf("helios chunk %d: %w", k+1, err)
		}
		z, err := p.VAE.DenormalizeLatents(x)
		if err != nil {
			return nil, err
		}
		if x, err = x.To(cpu); err != nil {
			return nil, err
		}
		latents = append(latents, x)
		if (k == 0 && anchor == nil) || (k == 1 && o.SecondChunkFrame) {
			if anchor, err = heliosFrames(x, 0, 1); err != nil {
				return nil, err
			}
		}
		if past, err = heliosPush(past, x); err != nil {
			return nil, err
		}
		err = p.VAE.DecodeStream(z, 1, func(f *tensor.Tensor) error {
			u, err := toUnitRange(f)
			if err != nil || left == 0 {
				return err
			}
			if n := u.Dim(2); n > left { // the frames past 1 + 4k
				if u, err = heliosFrames(u, 0, left); err != nil {
					return err
				}
			}
			left -= u.Dim(2)
			if o.OnFrames != nil {
				return o.OnFrames(u)
			}
			clips = append(clips, u)
			return nil
		})
		if err != nil {
			return nil, err
		}
		pt.mark("decode", nil)
	}
	if p.opts.Sequential {
		p.Transformer = nil
		releaseMemory()
	}
	res := &HeliosResult{IDs: ids}
	if res.Latents, err = ops.Concat(latents, 2); err != nil {
		return nil, err
	}
	if len(clips) > 0 {
		res.Video, err = ops.Concat(clips, 2)
	}
	return res, err
}

// heliosFrames is frames [at, at+n) of a (1, C, F, h, w) tensor.
func heliosFrames(x *tensor.Tensor, at, n int) (*tensor.Tensor, error) {
	v, err := x.Narrow(2, at, n)
	if err != nil {
		return nil, err
	}
	return v.Contiguous()
}

// heliosPush appends frames to the memory and keeps its last heliosPast.
func heliosPush(past, x *tensor.Tensor) (*tensor.Tensor, error) {
	all, err := ops.Concat([]*tensor.Tensor{past, x}, 2)
	if err != nil {
		return nil, err
	}
	return heliosFrames(all, all.Dim(2)-heliosPast, heliosPast)
}

// startLatents encodes the image or video a generation starts from: the
// frame every chunk remembers and the frames before the first chunk, both
// with a little noise added (nil without an input).
func (p *Helios) startLatents(o *HeliosOptions) (anchor, start *tensor.Tensor, err error) {
	n := p.ChunkFrames()
	clip := func(frames []image.Image) (*tensor.Tensor, error) {
		parts := make([]*tensor.Tensor, len(frames))
		for i, f := range frames {
			if i > 0 && f == frames[i-1] {
				parts[i] = parts[i-1]
				continue
			}
			px, err := wanImagePixels(f, o.Width, o.Height, device.CPU())
			if err != nil {
				return nil, err
			}
			if parts[i], err = px.Reshape(1, 3, 1, o.Height, o.Width); err != nil {
				return nil, err
			}
		}
		x, err := ops.Concat(parts, 2)
		if err != nil {
			return nil, err
		}
		return p.sampleLatents(x, o.Normal)
	}
	// noised mixes noise into latent frames, with its own strength for every
	// span of frames.
	noised := func(x *tensor.Tensor, perFrame bool) (*tensor.Tensor, error) {
		C, F, hw := x.Dim(1), x.Dim(2), x.Dim(3)*x.Dim(4)
		m := 1
		if perFrame {
			m = F
		}
		u, v := o.Uniform(m), o.Normal(x.NumElements())
		d := tensor.MustSlice[float32](x)
		out := make([]float32, len(d))
		lo, hi := float32(o.NoiseMin), float32(o.NoiseMax-o.NoiseMin)
		for i := range d {
			s := u[(i/hw%F)%m]*hi + lo
			out[i] = s*v[i] + (1-s)*d[i]
		}
		return tensor.New(out, []int{1, C, F, x.Dim(3), x.Dim(4)}, device.CPU())
	}
	switch {
	case o.Image != nil:
		// The memory also holds the last latent of a still clip of the image.
		if anchor, err = clip([]image.Image{o.Image}); err != nil {
			return nil, nil, err
		}
		still := make([]image.Image, n)
		for i := range still {
			still[i] = o.Image
		}
		if start, err = clip(still); err != nil {
			return nil, nil, err
		}
		if start, err = heliosFrames(start, heliosChunk-1, 1); err != nil {
			return nil, nil, err
		}
		if anchor, err = noised(anchor, false); err != nil {
			return nil, nil, err
		}
		start, err = noised(start, false)
		return anchor, start, err
	case o.Video != nil:
		if anchor, err = clip(o.Video[:1]); err != nil {
			return nil, nil, err
		}
		var parts []*tensor.Tensor
		for at := len(o.Video) % n; at < len(o.Video); at += n {
			x, err := clip(o.Video[at : at+n])
			if err != nil {
				return nil, nil, err
			}
			parts = append(parts, x)
		}
		if anchor, err = noised(anchor, false); err != nil {
			return nil, nil, err
		}
		for i := range parts {
			if parts[i], err = noised(parts[i], true); err != nil {
				return nil, nil, err
			}
		}
		start, err = ops.Concat(parts, 2)
		return anchor, start, err
	}
	return nil, nil, nil
}

// sampleLatents draws the VAE posterior of a clip in [-1, 1] and normalises
// it, on the CPU.
func (p *Helios) sampleLatents(x *tensor.Tensor, normal func(int) []float32) (*tensor.Tensor, error) {
	x, err := x.To(p.Dev)
	if err != nil {
		return nil, err
	}
	m, err := p.VAE.Encode(x)
	if err != nil {
		return nil, err
	}
	if m, err = m.To(device.CPU()); err != nil {
		return nil, err
	}
	if m, err = m.Contiguous(); err != nil {
		return nil, err
	}
	d := tensor.MustSlice[float32](m)
	n := len(d) / 2
	z := normal(n)
	for i := range z {
		lv := min(max(d[n+i], -30), 20)
		z[i] = d[i] + float32(math.Exp(0.5*float64(lv)))*z[i]
	}
	t, err := tensor.New(z, []int{1, m.Dim(1) / 2, m.Dim(2), m.Dim(3), m.Dim(4)}, p.Dev)
	if err != nil {
		return nil, err
	}
	if t, err = p.VAE.NormalizeLatents(t); err != nil {
		return nil, err
	}
	return t.To(device.CPU())
}

// chunk denoises one chunk after g's memory: (1, C, 9, h, w) on the device.
func (p *Helios) chunk(o *HeliosOptions, g *heliosGuide, steps []int, k, chunks, h, w int, pt *phaseTimer) (*tensor.Tensor, error) {
	stages, double := len(steps), p.Distilled && !o.PlainFirstChunk && k == 0
	at := HeliosStep{Chunk: k, Chunks: chunks}
	for _, n := range steps {
		at.Steps += n
	}
	if double {
		at.Steps *= 2
	}
	C := p.inC
	lat := o.Normal(C * heliosChunk * h * w)
	for range stages - 1 { // the first stage's noise: shrunk, keeping its variance
		lat = heliosHalve(lat, h, w)
		h, w = h/2, w/2
	}
	var x *tensor.Tensor
	for stage, n := range steps {
		// The shift follows the size this stage starts from, before upsampling.
		mu := p.Sched.Mu(heliosChunk * h * w / 4)
		if stage > 0 {
			c, err := x.To(device.CPU())
			if err != nil {
				return nil, err
			}
			if c, err = c.Contiguous(); err != nil {
				return nil, err
			}
			lat = heliosDouble(tensor.MustSlice[float32](c), h, w)
			h, w = h*2, w*2
			ori, gamma := 1-p.Sched.OriStart[stage], p.Sched.Gamma
			a := 1 / (math.Sqrt(1+1/gamma)*(1-ori) + ori)
			b := a * (1 - ori) / math.Sqrt(gamma)
			for i, v := range p.blockNoise(o.Normal, len(lat), h, w) {
				lat[i] = float32(a)*lat[i] + float32(b)*v
			}
		}
		var err error
		if x, err = tensor.New(lat, []int{1, C, heliosChunk, h, w}, p.Dev); err != nil {
			return nil, err
		}
		from := x
		if err := p.Sched.SetTimesteps(n, stage, mu, double); err != nil {
			return nil, err
		}
		for i, t := range p.Sched.Timesteps {
			if p.Pyramid {
				t = math.Trunc(t)
			}
			endProfile := stepProfile(at.Step, p.Dev)
			var v *tensor.Tensor
			if p.ZeroStar && g.scale > 1 && stage == 0 && i <= 1 { // CFG-Zero*'s first steps do not move
				v, err = tensor.Zeros(dtype.F32, []int{1, C, heliosChunk, h, w}, p.Dev)
			} else {
				v, err = g.velocity(x, float32(t))
			}
			if err != nil {
				return nil, fmt.Errorf("step %d: %w", at.Step+1, err)
			}
			if x, err = p.Sched.Step(v, x, from); err != nil {
				return nil, err
			}
			endProfile()
			pt.mark(fmt.Sprintf("chunk %d step %d", k, at.Step), x)
			if o.OnStep != nil {
				o.OnStep(at, x)
			}
			at.Step++
		}
	}
	return x, nil
}

// heliosHalve averages 2 x 2 cells of (..., h, w) planes, times 2.
func heliosHalve(x []float32, h, w int) []float32 {
	out := make([]float32, 0, len(x)/4)
	for p := 0; p < len(x); p += h * w {
		for y := 0; y < h; y += 2 {
			for i := 0; i < w; i += 2 {
				a, b := p+y*w+i, p+(y+1)*w+i
				out = append(out, (x[a]+x[a+1]+x[b]+x[b+1])/2)
			}
		}
	}
	return out
}

// heliosDouble repeats every cell of (..., h, w) planes 2 x 2.
func heliosDouble(x []float32, h, w int) []float32 {
	out := make([]float32, 0, len(x)*4)
	for p := 0; p < len(x); p += h * w {
		for y := range h * 2 {
			for i := range w * 2 {
				out = append(out, x[p+y/2*w+i/2])
			}
		}
	}
	return out
}

// blockNoise is noise for n values of (..., h, w) planes whose 2 x 2 blocks
// have variance 1 and covariance -gamma: it hides the blocks an upsampled
// stage starts from.
func (p *Helios) blockNoise(normal func(int) []float32, n, h, w int) []float32 {
	z, out := normal(n), make([]float32, n)
	bw := w / 2
	for b := range n / 4 {
		c, y, x := b/(h/2*bw), b/bw%(h/2), b%bw
		for i := range 4 {
			var v float32
			for j := range i + 1 {
				v += z[4*b+j] * p.blockL[i][j]
			}
			out[c*h*w+(2*y+i/2)*w+2*x+i%2] = v
		}
	}
	return out
}

// heliosBlockChol is the F32 Cholesky factor of that covariance (singular for
// the released gamma 1/3 but for rounding and the 1e-8 the reference adds).
func heliosBlockChol(gamma float64) (L [4][4]float32) {
	g := float32(gamma)
	for j := range 4 {
		for i := j; i < 4; i++ {
			v := -g
			if i == j {
				v = (1 + g) - g + 1e-8
			}
			for k := range j {
				v -= L[i][k] * L[j][k]
			}
			if i == j {
				L[j][j] = float32(math.Sqrt(math.Max(float64(v), 0)))
			} else {
				L[i][j] = v / L[j][j]
			}
		}
	}
	return L
}

// heliosGuide runs the transformer with the memory of one chunk and
// classifier-free guidance.
type heliosGuide struct {
	p                  *Helios
	scale              float32
	cond, uncond, both *tensor.Tensor // text states; both: [cond, uncond]
	hist, hist2        models.HeliosHistory
}

// setHistory splits the memory for the next chunk. The frame positions are
// the same for every chunk: the first frame at 0, then the past, then the
// chunk.
func (g *heliosGuide) setHistory(past, first *tensor.Tensor) error {
	seq := func(at, n int) []int {
		out := make([]int, n)
		for i := range out {
			out[i] = at + i
		}
		return out
	}
	h := models.HeliosHistory{LongIdx: seq(1, heliosLong), MidIdx: seq(1+heliosLong, heliosMid),
		ShortIdx: []int{0, heliosPast}, Idx: seq(1+heliosPast, heliosChunk)}
	var err error
	if h.Long, err = heliosFrames(past, 0, heliosLong); err != nil {
		return err
	}
	if h.Mid, err = heliosFrames(past, heliosLong, heliosMid); err != nil {
		return err
	}
	last, err := heliosFrames(past, heliosPast-1, 1)
	if err != nil {
		return err
	}
	if h.Short, err = ops.Concat([]*tensor.Tensor{first, last}, 2); err != nil {
		return err
	}
	g.hist2 = h
	for _, t := range [][2]**tensor.Tensor{{&h.Long, &g.hist2.Long}, {&h.Mid, &g.hist2.Mid}, {&h.Short, &g.hist2.Short}} {
		if *t[0], err = (*t[0]).To(g.p.Dev); err != nil {
			return err
		}
		if g.both != nil {
			if *t[1], err = ops.Concat([]*tensor.Tensor{*t[0], *t[0]}, 0); err != nil {
				return err
			}
		}
	}
	g.hist = h
	return nil
}

// velocity is the guided prediction for x at timestep t.
func (g *heliosGuide) velocity(x *tensor.Tensor, t float32) (*tensor.Tensor, error) {
	tr, ts := g.p.Transformer, []float32{t}
	if g.scale <= 1 {
		return tr.ForwardHistory(x, ts, g.cond, g.hist)
	}
	var v, u *tensor.Tensor
	var err error
	if g.both != nil {
		x2, err := ops.Concat([]*tensor.Tensor{x, x}, 0)
		if err != nil {
			return nil, err
		}
		vu, err := tr.ForwardHistory(x2, ts, g.both, g.hist2)
		if err != nil {
			return nil, err
		}
		if v, err = vu.Narrow(0, 0, 1); err != nil {
			return nil, err
		}
		if u, err = vu.Narrow(0, 1, 1); err != nil {
			return nil, err
		}
		if v, err = v.Contiguous(); err != nil {
			return nil, err
		}
		if u, err = u.Contiguous(); err != nil {
			return nil, err
		}
	} else {
		if v, err = tr.ForwardHistory(x, ts, g.cond, g.hist); err != nil {
			return nil, err
		}
		if u, err = tr.ForwardHistory(x, ts, g.uncond, g.hist); err != nil {
			return nil, err
		}
	}
	if g.p.ZeroStar { // the negative prediction scaled to fit the positive one
		a, err := v.To(device.CPU())
		if err != nil {
			return nil, err
		}
		b, err := u.To(device.CPU())
		if err != nil {
			return nil, err
		}
		dot, sq := 0.0, 1e-8
		bv := tensor.MustSlice[float32](b)
		for i, e := range tensor.MustSlice[float32](a) {
			dot += float64(e) * float64(bv[i])
			sq += float64(bv[i]) * float64(bv[i])
		}
		if u, err = ops.Affine(u, dot/sq, 0); err != nil {
			return nil, err
		}
	}
	d, err := ops.Sub(v, u)
	if err != nil {
		return nil, err
	}
	return axpy(u, g.scale, d)
}

// HeliosActivationFrames is the frame count whose plain Wan forward holds as
// many tokens as a Helios chunk with its memory (9 latent frames, 2 short
// ones and half a frame each of mid and long history), for WanActivationBytes.
const HeliosActivationFrames = 45

// String names the variant.
func (p *Helios) String() string {
	var s []string
	if p.Distilled {
		s = append(s, "distilled")
	}
	if p.Pyramid {
		s = append(s, fmt.Sprintf("%d stages", p.Sched.Stages))
	}
	if len(s) == 0 {
		return "Helios"
	}
	return "Helios (" + strings.Join(s, ", ") + ")"
}
