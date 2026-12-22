package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// GLMImage is diffusers' GlmImagePipeline (zai-org/GLM-Image): a 9B
// decoder writes the image as codebook tokens, one per 32 x 32 pixels,
// after the prompt and any source images; a 7B transformer denoises the
// latents with those tokens, and the states of a byte-level T5 for the
// texts quoted in the prompt, as conditions; classifier-free guidance
// v = uncond + g·(cond − uncond) drops both. Source images also leave the
// transformer their keys and values.
type GLMImage struct {
	Tok         tokenizer.Tokenizer // the decoder's
	AR          *models.GLMImageAR
	Transformer *models.GLMImageTransformer
	VAE         *models.FluxVAE
	Scheduler   *FlowMatchEuler
	Processor   models.GLMImageProcessor
	Dev         device.Device
	// Notes, when set, receives one-line notices (the image tokens' time).
	Notes func(string)

	encDev device.Device // the decoder's, vision tower's and glyph encoder's
	dir    string
	opts   GLMImageLoadOptions
	teach  *teacherForcing // tests: the glyph states ("states", "neg") and the latents each step starts from
}

// GLMImageClass is the pipeline's _class_name.
const GLMImageClass = "GlmImagePipeline"

// GLMImageLoadOptions adjust LoadGLMImage.
type GLMImageLoadOptions struct {
	// Storage16 keeps the decoder's and the transformer's weights in BF16,
	// as released; on CUDA both then also compute at BF16.
	Storage16     bool
	EncoderDevice device.Device // runs the decoder and the encoders elsewhere (nil: dev)
	// Sequential loads the decoder (20 GB at BF16) and the transformer
	// (14 GB) for their part of each image only.
	Sequential bool
	// KeepFP8 keeps an FP8 transformer (light convert) at 8 bits.
	KeepFP8 bool
	// StreamBlocks uploads the transformer's blocks per step, StreamSlots
	// (default 2) at a time, from the mapped files.
	StreamBlocks bool
	StreamSlots  int
	// Components overrides a component folder by its model_index name; the
	// repo's weights for it are not downloaded.
	Components map[string]string
}

func (p *GLMImage) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// LoadGLMImage loads a GlmImagePipeline folder (or Hub repo) onto dev.
func LoadGLMImage(repo string, dev device.Device, o GLMImageLoadOptions) (*GLMImage, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return nil, err
	}
	p := &GLMImage{Dev: dev, encDev: dev, dir: dir, opts: o}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if p.Tok, err = tokenizer.Load(filepath.Join(p.sub("processor"), "tokenizer.json")); err != nil {
		return nil, fmt.Errorf("glm-image tokenizer: %w", err)
	}
	p.Processor = models.GLMImageProcessor{MinPixels: 512 * 512, MaxPixels: 2048 * 2048, PatchSize: 16}
	raw, err := os.ReadFile(filepath.Join(p.sub("processor"), "preprocessor_config.json"))
	if err == nil {
		err = json.Unmarshal(raw, &p.Processor)
	}
	if err != nil {
		return nil, fmt.Errorf("glm-image processor: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(p.sub("scheduler")); err != nil {
		return nil, err
	}
	if p.VAE, err = models.LoadFluxVAE(p.sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("glm-image vae: %w", err)
	}
	if C := p.VAE.Decoder.ConvIn.Weight.Dim(1); len(p.VAE.LatentsMean) != C || len(p.VAE.LatentsStd) != C {
		return nil, fmt.Errorf("glm-image vae: %d latents_mean / %d latents_std values for %d channels", len(p.VAE.LatentsMean), len(p.VAE.LatentsStd), C)
	}
	if !o.Sequential {
		if err := p.loadAR(); err != nil {
			return nil, err
		}
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	return p, nil
}

func (p *GLMImage) loadAR() error {
	dt := dtype.F32
	load := func() (err error) {
		p.AR, err = models.LoadGLMImageAR(p.sub("vision_language_encoder"), p.encDev, dt)
		return
	}
	var err error
	switch {
	case p.opts.Storage16 && device.IsCUDA(p.encDev):
		dt = dtype.BF16 // as the reference runs it
		err = load()
	case p.opts.Storage16:
		err = nn.WithWeightStorage16(dtype.BF16, load)
	default:
		err = load()
	}
	if err != nil {
		p.AR = nil
		return fmt.Errorf("glm-image vision_language_encoder: %w", err)
	}
	return nil
}

func (p *GLMImage) loadTransformer() error {
	load := func() (err error) {
		p.Transformer, err = models.LoadGLMImageTransformer(p.sub("transformer"), p.Dev, models.GLMImageTransformerLoadOptions{
			KeepFP8: p.opts.KeepFP8, Stream: p.opts.StreamBlocks, Slots: p.opts.StreamSlots})
		return
	}
	var err error
	if p.opts.Storage16 {
		err = nn.WithWeightStorage16Mixed(dtype.BF16, load)
	} else {
		err = load()
	}
	if err != nil {
		p.Transformer = nil
		return fmt.Errorf("glm-image transformer: %w", err)
	}
	return nil
}

// GLMImageOptions control one image.
type GLMImageOptions struct {
	// Prompt describes the image, or the edit; texts to draw go in quotes.
	Prompt string
	// Images are the source images of an edit (any number; each is brought
	// to sides of 512 to 2048, multiples of 32). None: text to image.
	Images []image.Image
	// Width and Height are in pixels, multiples of 32. Default 1024 x 1024,
	// for an edit the first source image's.
	Width, Height int
	Steps         int // default 50
	// Guidance is g in v = uncond + g·(cond − uncond), on above 1. 0 is the
	// default, 1.5; below 0 turns it off.
	Guidance float32
	Seed     uint64 // of the image tokens and of the noise
	// Greedy takes the likeliest image token every time, instead of the
	// release's sampling (temperature 0.9, top-p 0.75).
	Greedy  bool
	Latents *tensor.Tensor // (1, C, H/8, W/8) initial noise, to match a reference run
	// ImageTokens and SourceTokens replace the decoder's tokens of the
	// image, H/32 x W/32, and the source images' codes (reference runs).
	ImageTokens  []int64
	SourceTokens [][]int64
	// OnStep, when set, sees the latents (1, C, H/8, W/8) after each step
	// and the velocity the step used.
	OnStep func(step int, x, v *tensor.Tensor)
}

// GLMImageResult is a generated image and what produced it.
type GLMImageResult struct {
	Image        *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	IDs          []int64        // the decoder's prompt
	ImageTokens  []int64        // of the image, H/32 x W/32
	SourceTokens [][]int64
	Glyphs       *tensor.Tensor // (L, D) glyph encoder states
	NoGlyphs     *tensor.Tensor // of the unconditional pass
	Timesteps    []float32
	Sigmas       []float32
}

// glmImageToken is the side of an image token's square, in pixels.
const glmImageToken = 32

// glmImageSource is a source image at the size it is used.
type glmImageSource struct {
	rgb    []uint8
	w, h   int
	tokens []int64
}

// sources brings the images to a size the model takes.
func (p *GLMImage) sources(imgs []image.Image) ([]*glmImageSource, error) {
	var out []*glmImageSource
	for i, img := range imgs {
		rgb, iw, ih := models.ImageRGB(img)
		w, h, err := p.Processor.SourceSize(iw, ih, glmImageToken)
		if err != nil {
			return nil, fmt.Errorf("image %d: %w", i+1, err)
		}
		if w != iw || h != ih {
			rgb = models.ResizeRGBLanczos(rgb, iw, ih, w, h)
		}
		out = append(out, &glmImageSource{rgb: rgb, w: w, h: h})
	}
	return out, nil
}

// encodeSources fills in the source images' codes.
func (p *GLMImage) encodeSources(srcs []*glmImageSource) error {
	v, err := models.LoadGLMImageVision(p.sub("vision_language_encoder"), p.encDev)
	if err != nil {
		return err
	}
	for i, s := range srcs {
		px, grid, err := p.Processor.Patches(s.rgb, s.w, s.h)
		if err != nil {
			return err
		}
		if s.tokens, err = v.Tokens(px, grid); err != nil {
			return fmt.Errorf("glm-image: image %d: %w", i+1, err)
		}
	}
	return nil
}

// The decoder's special tokens.
const (
	glmImageStart = "<|dit_token_16384|>"
	glmImageEnd   = "<|dit_token_16385|>"
	glmImagePad   = "<|image|>"
)

// glmImagePrompt is the processor's text and the grids it stands for: the
// source images, the prompt, the size in tokens, and without source images
// the size of a preview of the same shape, about 16 x 16, which the decoder
// writes first.
func glmImagePrompt(prompt string, srcs []*glmImageSource, h, w int) (string, [][2]int) {
	var b strings.Builder
	var grids [][2]int
	for _, s := range srcs {
		g := [2]int{s.h / glmImageToken, s.w / glmImageToken}
		grids = append(grids, g)
		b.WriteString(glmImageStart + strings.Repeat(glmImagePad, g[0]*g[1]) + glmImageEnd)
	}
	fmt.Fprintf(&b, "%s<sop>%d %d<eop>", prompt, h, w)
	grids = append(grids, [2]int{h, w})
	if len(srcs) == 0 {
		r := float64(h) / float64(w)
		ph, pw := int(math.Sqrt(r)*16), int(math.Sqrt(1/r)*16)
		fmt.Fprintf(&b, "<sop>%d %d<eop>", ph, pw)
		grids = append(grids, [2]int{ph, pw})
	}
	b.WriteString(glmImageStart)
	return b.String(), grids
}

// arInput is the decoder's prompt, with the source images' codes in their
// place (in) and as the tokenizer gives it (ids), and its grids.
func (p *GLMImage) arInput(prompt string, srcs []*glmImageSource, h, w int) (in []int64, grids [][2]int, ids []int64, err error) {
	text, grids := glmImagePrompt(prompt, srcs, h, w)
	for _, id := range p.Tok.Encode(text) {
		ids = append(ids, int64(id))
	}
	if ids[len(ids)-1] != p.AR.Cfg.ImageStart {
		return nil, nil, nil, fmt.Errorf("glm-image: the tokenizer has no %s", glmImageStart)
	}
	var codes []int64
	for _, s := range srcs {
		codes = append(codes, s.tokens...)
	}
	in = append(in, ids...)
	for i, id := range in {
		if id != p.AR.Cfg.ImageToken {
			continue
		}
		if len(codes) == 0 {
			return nil, nil, nil, fmt.Errorf("glm-image: %s in the prompt", glmImagePad)
		}
		in[i], codes = codes[0], codes[1:]
	}
	return in, grids, ids, nil
}

// imageTokens runs the decoder: its prompt, and the tokens of the image.
func (p *GLMImage) imageTokens(o GLMImageOptions, srcs []*glmImageSource, h, w int, pt *phaseTimer) (ids, tokens []int64, err error) {
	if p.AR == nil {
		if err := p.loadAR(); err != nil {
			return nil, nil, err
		}
		pt.mark("load image-token decoder", nil)
	}
	in, grids, ids, err := p.arInput(o.Prompt, srcs, h, w)
	if err != nil {
		return nil, nil, err
	}
	g := models.GLMImageGenerate{}
	if !o.Greedy {
		g.Sample = models.SampleOpts{Temperature: 0.9, TopP: 0.75, Rng: rand.New(rand.NewPCG(o.Seed, o.Seed^0x676c6d2d696d6167))}
	}
	t0 := time.Now()
	out, err := p.AR.Generate(in, grids, g)
	if err != nil {
		return nil, nil, err
	}
	pt.mark("image tokens", nil)
	if p.Notes != nil {
		p.Notes(fmt.Sprintf("%d image tokens in %.1f s", len(out), time.Since(t0).Seconds()))
	}
	return ids, out[len(out)-h*w:], nil
}

// glmGlyphs are the quotation marks whose texts are drawn, in the order the
// pipeline collects them.
var glmGlyphs = []*regexp.Regexp{regexp.MustCompile(`'([^']*)'`), regexp.MustCompile("\u201c([^\u201c\u201d]*)\u201d"),
	regexp.MustCompile(`"([^"]*)"`), regexp.MustCompile("\u300c([^\u300c\u300d]*)\u300d")}

// glmGlyphIDs are the glyph encoder's inputs for a prompt: the bytes of
// each quoted text (one empty text when there is none) and an end token;
// with an even number of texts the pipeline puts a pad in front of each.
func glmGlyphIDs(prompt string) [][]int64 {
	var texts []string
	for _, re := range glmGlyphs {
		for _, m := range re.FindAllStringSubmatch(prompt, -1) {
			texts = append(texts, m[1])
		}
	}
	if len(texts) == 0 {
		texts = []string{""}
	}
	const maxLen = 2048
	var out [][]int64
	for _, s := range texts {
		var ids []int64
		for _, b := range []byte(s) {
			ids = append(ids, int64(b)+3) // ByT5: 0 pad, 1 end, 2 unknown
		}
		ids = append(ids[:min(len(ids), maxLen-1)], 1)
		if len(texts)%2 == 0 {
			ids = append([]int64{0}, ids...)
		}
		out = append(out, ids)
	}
	return out
}

// glyphs returns the glyph encoder's states of the prompts, (L, D) each.
func (p *GLMImage) glyphs(prompts ...string) ([]*tensor.Tensor, error) {
	enc, err := models.LoadT5EncoderFromHF(p.sub("text_encoder"), p.encDev, dtype.F32)
	if err != nil {
		return nil, fmt.Errorf("glm-image text_encoder: %w", err)
	}
	var out []*tensor.Tensor
	for _, s := range prompts {
		var parts []*tensor.Tensor
		for _, ids := range glmGlyphIDs(s) {
			x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
			if err != nil {
				return nil, err
			}
			h, err := enc.Forward(x)
			if err != nil {
				return nil, fmt.Errorf("glm-image text_encoder: %w", err)
			}
			if h, err = h.Reshape(len(ids), h.Dim(2)); err != nil {
				return nil, err
			}
			parts = append(parts, h)
		}
		h := parts[0]
		if len(parts) > 1 {
			if h, err = ops.Concat(parts, 0); err != nil {
				return nil, err
			}
		}
		if h, err = h.To(p.Dev); err != nil {
			return nil, err
		}
		out = append(out, h)
	}
	return out, nil
}

// glmImageSchedule is the timesteps the transformer is told and the sigmas
// of the steps: whole timesteps from 1000 down, and those over 1000
// shifted for an image of tokens patches.
func glmImageSchedule(s *FlowMatchEuler, steps, tokens int) (ts, sigmas []float32) {
	N := float64(s.NumTrainTimesteps)
	d := (1 - N) / float64(steps)
	mu := math.Sqrt(float64(tokens)/float64(s.BaseImageSeqLen))*s.MaxShift + s.BaseShift
	for i := range steps {
		t := float32(math.Trunc(float64(float64(i)*d) + N))
		ts = append(ts, t)
		sigmas = append(sigmas, s.timeShift(mu, t/float32(N)))
	}
	return ts, append(sigmas, 0)
}

// upsample doubles a token grid in both directions: one per patch.
func glmImageUpsample(tok []int64, h, w int) []int64 {
	out := make([]int64, 4*h*w)
	for i := range out {
		y, x := i/(2*w), i%(2*w)
		out[i] = tok[y/2*w+x/2]
	}
	return out
}

// encodeLatents is a source image through the VAE, normalised.
func (p *GLMImage) encodeLatents(s *glmImageSource, mean, std *tensor.Tensor) (*tensor.Tensor, error) {
	if p.VAE.Encoder == nil {
		return nil, fmt.Errorf("glm-image: the VAE has no encoder weights")
	}
	n := s.w * s.h
	px := make([]float32, 3*n)
	for c := range 3 {
		for j := range n {
			px[c*n+j] = float32(s.rgb[3*j+c])/255*2 - 1
		}
	}
	x, err := tensor.New(px, []int{1, 3, s.h, s.w}, p.Dev)
	if err != nil {
		return nil, err
	}
	z, err := p.VAE.Encoder.Mode(x)
	if err != nil {
		return nil, fmt.Errorf("glm-image vae: %w", err)
	}
	if z, err = ops.Sub(z, mean); err != nil {
		return nil, err
	}
	return ops.Div(z, std)
}

// Generate makes one image.
func (p *GLMImage) Generate(o GLMImageOptions) (*GLMImageResult, error) {
	srcs, err := p.sources(o.Images)
	if err != nil {
		return nil, err
	}
	if o.Steps == 0 {
		o.Steps = 50
	}
	if o.Guidance == 0 {
		o.Guidance = 1.5
	}
	for _, d := range []struct {
		v   *int
		src func(*glmImageSource) int
	}{{&o.Width, func(s *glmImageSource) int { return s.w }}, {&o.Height, func(s *glmImageSource) int { return s.h }}} {
		if *d.v == 0 {
			*d.v = 1024
			if len(srcs) > 0 {
				*d.v = d.src(srcs[0])
			}
		}
	}
	if o.Width < 0 || o.Height < 0 || o.Width%glmImageToken != 0 || o.Height%glmImageToken != 0 {
		return nil, fmt.Errorf("glm-image: width and height must be multiples of %d", glmImageToken)
	}
	if max(o.Width, o.Height) > 16*min(o.Width, o.Height) {
		return nil, fmt.Errorf("glm-image: %d x %d is too long a shape", o.Width, o.Height)
	}
	th, tw := o.Height/glmImageToken, o.Width/glmImageToken
	C := len(p.VAE.LatentsMean)
	x := o.Latents
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, C*o.Height/8*o.Width/8)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		if x, err = tensor.New(noise, []int{1, C, o.Height / 8, o.Width / 8}, p.Dev); err != nil {
			return nil, err
		}
	}
	if x.Rank() != 4 || x.Dim(0) != 1 || x.Dim(1) != C || x.Dim(2) != o.Height/8 || x.Dim(3) != o.Width/8 {
		return nil, fmt.Errorf("glm-image: latents %v, want (1, %d, %d, %d)", x.Shape(), C, o.Height/8, o.Width/8)
	}
	res := &GLMImageResult{ImageTokens: o.ImageTokens}
	pt := newPhaseTimer()

	// The image as tokens.
	switch {
	case len(srcs) == 0:
	case o.SourceTokens != nil:
		if len(o.SourceTokens) != len(srcs) {
			return nil, fmt.Errorf("glm-image: source tokens of %d images, want %d", len(o.SourceTokens), len(srcs))
		}
		for i, s := range srcs {
			s.tokens = o.SourceTokens[i]
		}
	default:
		if err := p.encodeSources(srcs); err != nil {
			return nil, err
		}
		p.free()
		pt.mark("source image tokens", nil)
	}
	for i, s := range srcs {
		if want := s.w / glmImageToken * (s.h / glmImageToken); len(s.tokens) != want {
			return nil, fmt.Errorf("glm-image: %d tokens for source image %d, want %d", len(s.tokens), i+1, want)
		}
		res.SourceTokens = append(res.SourceTokens, s.tokens)
	}
	if res.ImageTokens == nil {
		if res.IDs, res.ImageTokens, err = p.imageTokens(o, srcs, th, tw, pt); err != nil {
			return nil, err
		}
		if p.opts.Sequential {
			p.AR = nil
			p.free()
		}
	}
	if len(res.ImageTokens) != th*tw {
		return nil, fmt.Errorf("glm-image: %d image tokens, want %d", len(res.ImageTokens), th*tw)
	}

	// The conditions.
	cfg := o.Guidance > 1
	states := []*tensor.Tensor{p.teach.given("states"), p.teach.given("neg")}
	if !p.teach.forced() {
		if states, err = p.glyphs(o.Prompt, ""); err != nil {
			return nil, err
		}
	}
	res.Glyphs, res.NoGlyphs = states[0], states[1]
	p.free()
	pt.mark("glyph encoder", states[0])
	mean, err := tensor.New(p.VAE.LatentsMean, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	std, err := tensor.New(p.VAE.LatentsStd, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	var lat []*tensor.Tensor
	for i, s := range srcs {
		z, err := p.encodeLatents(s, mean, std)
		if err != nil {
			return nil, fmt.Errorf("image %d: %w", i+1, err)
		}
		lat = append(lat, z)
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	tr := p.Transformer
	cond, err := tr.Condition(states[0], glmImageUpsample(res.ImageTokens, th, tw), o.Height, o.Width)
	if err != nil {
		return nil, err
	}
	var uncond *models.GLMImageCondition
	if cfg {
		if uncond, err = tr.Condition(states[1], nil, o.Height, o.Width); err != nil {
			return nil, err
		}
	}
	var kv *models.GLMImageKV
	for i, s := range srcs {
		if kv == nil {
			kv = tr.NewKV()
		}
		sc, err := tr.Condition(nil, glmImageUpsample(s.tokens, s.h/glmImageToken, s.w/glmImageToken), s.h, s.w)
		if err != nil {
			return nil, err
		}
		if err := tr.Encode(lat[i], sc, kv); err != nil {
			return nil, fmt.Errorf("image %d: %w", i+1, err)
		}
	}
	if kv != nil {
		pt.mark("source images", nil)
	}

	// Denoising.
	res.Timesteps, res.Sigmas = glmImageSchedule(p.Scheduler, o.Steps, 4*th*tw)
	for i, t := range res.Timesteps {
		if x, err = p.teach.start(i, x); err != nil {
			return nil, err
		}
		endProfile := stepProfile(i, p.Dev)
		v, err := tr.Forward(x, cond, t-1, kv)
		if err != nil {
			return nil, fmt.Errorf("glm-image step %d: %w", i, err)
		}
		if cfg {
			u, err := tr.Forward(x, uncond, t-1, nil) // does not see the source images
			if err != nil {
				return nil, fmt.Errorf("glm-image step %d (unconditional): %w", i, err)
			}
			if v, err = cfgCombine(u, v, o.Guidance); err != nil {
				return nil, err
			}
		}
		dt, err := tensor.New([]float32{res.Sigmas[i+1] - res.Sigmas[i]}, []int{1}, p.Dev)
		if err != nil {
			return nil, err
		}
		s, err := ops.Mul(v, dt)
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, s); err != nil {
			return nil, err
		}
		if o.OnStep != nil {
			o.OnStep(i, x, v)
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), x)
	}
	tr, cond, uncond, kv = nil, nil, nil, nil
	if p.opts.Sequential {
		p.Transformer = nil
		p.free()
	}
	z, err := ops.Mul(x, std)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Add(z, mean); err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decoder.Decode, z, 8, p.offload)
	if err != nil {
		return nil, err
	}
	if res.Image, err = toUnitRange(img); err != nil {
		return nil, err
	}
	pt.mark("vae decode", res.Image)
	return res, nil
}

// free returns the memory of models that are no longer used, when the
// models load in turn.
func (p *GLMImage) free() {
	if p.opts.Sequential {
		releaseMemory()
	}
}

// offload frees resident models for the decode.
func (p *GLMImage) offload() bool {
	if p.AR == nil && p.Transformer == nil {
		return false
	}
	p.AR, p.Transformer = nil, nil
	return true
}
