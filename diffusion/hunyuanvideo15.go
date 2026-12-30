package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// HunyuanVideo 1.5 (Tencent, 8.3B): text- and image-to-video, diffusers'
// HunyuanVideo15Pipeline and HunyuanVideo15ImageToVideoPipeline. The
// weights' licence (Tencent Hunyuan Community) does not cover the EU, the
// UK or South Korea. The prompt goes through Qwen2.5-VL-7B (hidden_states[-3]
// after a fixed system template, the template's first 108 tokens dropped)
// and, for quoted text in the prompt, ByT5; image-to-video adds the first
// frame's SigLIP states and its VAE latent as a condition on latent frame 0.
// Flow-match Euler on linspace(1, 0) sigmas shifted by the scheduler's
// shift; classifier-free guidance as the guider config sets it (the
// distilled checkpoints use none); the step-distilled ones (meanflow) also
// see the next step's timestep. The VAE decodes (and encodes) in 256-pixel
// tiles, as the release's examples enable.

const hv15System = "You are a helpful assistant. Describe the video by detailing the following aspects: " +
	"        1. The main content and theme of the video. " +
	"        2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. " +
	"        3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. " +
	"        4. background environment, light, style and atmosphere. " +
	"        5. camera angles, movements, and transitions used in the video."

const (
	hv15Crop      = 108  // template tokens dropped in front
	hv15MaxLen    = 1000 // prompt tokens kept after the crop
	hv15GlyphLen  = 256  // ByT5 tokens
	hv15ImageSide = 384  // SigLIP input
)

// HunyuanVideo15 is a loaded pipeline (the encoders, transformer and VAE
// are loaded in Generate, one stage at a time).
type HunyuanVideo15 struct {
	dir    string
	Dev    device.Device
	encDev device.Device
	opts   HunyuanVideo15LoadOptions
	Tok    tokenizer.Tokenizer
	Glyph  *ByT5Tokenizer
	Cfg    models.HunyuanVideo15Config
	Sched  *FlowMatchEuler
	// I2V marks an image-to-video pipeline (an image is required).
	I2V bool
	// Guidance is the guider config's scale (1: none).
	Guidance float64
	layer    int // Qwen2.5-VL hidden state taken (layers − 2)
}

// HunyuanVideo15LoadOptions are the load-time settings.
type HunyuanVideo15LoadOptions struct {
	// Storage16 keeps the transformer's and text encoder's large weights in
	// BF16 (BF16 compute on CUDA).
	Storage16 bool
	// EncoderDevice runs the text and image encoders elsewhere (nil: Dev).
	EncoderDevice device.Device
	// Components reads pipeline folders (component name → local folder)
	// from elsewhere; their weights are not downloaded.
	Components map[string]string
	// NoTiling decodes and encodes whole frames (default: 256-pixel tiles).
	NoTiling bool
	// TileSample overrides the tile size in pixels (tests).
	TileSample int
}

// HunyuanVideo15Options are one clip's settings.
type HunyuanVideo15Options struct {
	Prompt, Negative string
	Image            image.Image // first frame (image-to-video pipelines)
	Width, Height    int         // multiples of 16 (default: the pipeline's bucket for 16:9 or the image)
	Frames           int         // 4k+1 (default 121)
	Steps            int         // default 50 (12 for the step-distilled checkpoints)
	Guidance         float64     // default the guider config's
	Seed             int64
	// Noise overrides the initial latents (1, 32, T, h, w) (reference
	// checks).
	Noise []float32
	// OnStep sees each step's latents (1, 32, T, h, w); changes to them are
	// kept (teacher forcing in reference checks).
	OnStep func(i int, latents []float32)
	// Embeds overrides the conditioning (reference checks).
	Embeds *HunyuanVideo15Embeds
	// SR runs a super-resolution stage on the base stage's latents (nil:
	// none), with SROptions (Seed and Image default to the clip's).
	SR        *HunyuanVideo15SR
	SROptions HunyuanVideo15SROptions
	// BaseVideo also decodes the base stage's latents when SR is set.
	BaseVideo bool
}

// HunyuanVideo15Embeds is one prompt's (and image's) conditioning.
type HunyuanVideo15Embeds struct {
	Text, Text2, Image *tensor.Tensor // see models.HunyuanVideo15Inputs
	NegText, NegText2  *tensor.Tensor // with guidance
	IDs                []int32        // the prompt's Qwen token ids, template included
	Glyph              []int64        // the ByT5 ids (nil: no quoted text)
	ImageLatent        []float32      // (1, 32, 1, h, w), scaled (image-to-video)
	ImagePixels        []float32      // SigLIP input (1, 3, 384, 384)
}

// HunyuanVideo15Result is one clip.
type HunyuanVideo15Result struct {
	Video   *tensor.Tensor // (1, 3, F, H, W) in [0, 1], on the CPU
	Latents []float32      // final latents (1, 32, T, h, w)
	Embeds  *HunyuanVideo15Embeds
	Width   int
	Height  int
	// With a super-resolution stage: the base stage's latents, size and
	// (with BaseVideo) frames.
	BaseLatents           []float32
	BaseWidth, BaseHeight int
	BaseVideo             *tensor.Tensor
}

// LoadHunyuanVideo15 opens a HunyuanVideo 1.5 diffusers repo (T2V or I2V,
// any variant).
func LoadHunyuanVideo15(repo string, dev device.Device, o HunyuanVideo15LoadOptions) (*HunyuanVideo15, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	p := &HunyuanVideo15{dir: dir, Dev: dev, encDev: dev, opts: o, Guidance: 1}
	switch idx.Class {
	case "HunyuanVideo15Pipeline":
	case "HunyuanVideo15ImageToVideoPipeline":
		p.I2V = true
	default:
		return nil, fmt.Errorf("hunyuanvideo15: %s is a %s, not a HunyuanVideo 1.5 pipeline", repo, idx.Class)
	}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if p.Cfg, err = models.ReadHunyuanVideo15Config(p.sub("transformer")); err != nil {
		return nil, err
	}
	n, err := models.HFNumLayers(p.sub("text_encoder"))
	if err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 text_encoder: %w", err)
	}
	if p.layer = n - 2; p.layer < 1 {
		return nil, fmt.Errorf("hunyuanvideo15: a text encoder of %d layers", n)
	}
	if p.Tok, err = tokenizer.Load(filepath.Join(p.sub("tokenizer"), "tokenizer.json")); err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 tokenizer: %w", err)
	}
	if p.Glyph, err = LoadByT5Tokenizer(p.sub("tokenizer_2")); err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 tokenizer_2: %w", err)
	}
	if p.Sched, err = LoadFlowMatchEuler(p.sub("scheduler")); err != nil {
		return nil, err
	}
	if p.Sched.UseDynamicShifting {
		return nil, fmt.Errorf("hunyuanvideo15: dynamic shifting is not supported")
	}
	if raw, err := os.ReadFile(filepath.Join(p.sub("guider"), "guider_config.json")); err == nil {
		var g struct {
			Enabled  *bool   `json:"enabled"`
			Scale    float64 `json:"guidance_scale"`
			Rescale  float64 `json:"guidance_rescale"`
			Original bool    `json:"use_original_formulation"`
		}
		if err := json.Unmarshal(raw, &g); err != nil {
			return nil, err
		}
		if g.Rescale != 0 || g.Original {
			return nil, fmt.Errorf("hunyuanvideo15: guidance_rescale / use_original_formulation are not supported")
		}
		if g.Enabled == nil || *g.Enabled {
			p.Guidance = g.Scale
		}
	}
	return p, nil
}

func (p *HunyuanVideo15) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// HunyuanVideo15Buckets is generate_crop_size_list(base, 16): the (first,
// second) sizes in pixels of every bucket of about base² pixels with a
// side ratio up to 4.
func HunyuanVideo15Buckets(base int) [][2]int {
	const ps = 16
	n := int(math.Round(math.Pow(float64(base)/ps, 2)))
	var out [][2]int
	wp, hp := n, 1
	for wp > 0 {
		if float64(max(wp, hp))/float64(min(wp, hp)) <= 4 {
			out = append(out, [2]int{wp * ps, hp * ps})
		}
		if (hp+1)*wp <= n {
			hp++
		} else {
			wp--
		}
	}
	return out
}

// HunyuanVideo15Size is calculate_default_height_width: the bucket of the
// target size closest in aspect to height x width (on the same side of
// square), as (height, width).
func HunyuanVideo15Size(height, width, target int) (int, int) {
	b := HunyuanVideo15Buckets(target)
	ar := float64(height) / float64(width)
	best, bestD := -1, math.Inf(1)
	for i, s := range b {
		r := math.Round(float64(s[0])/float64(s[1])*1e5) / 1e5
		d := r - ar
		if (ar >= 1 && d > 0) || (ar < 1 && d < 0) {
			continue
		}
		if math.Abs(d) < bestD {
			best, bestD = i, math.Abs(d)
		}
	}
	if best < 0 {
		return height, width
	}
	return b[best][0], b[best][1]
}

var hv15Quoted = regexp.MustCompile("\"(.*?)\"|\u201c(.*?)\u201d")

// HunyuanVideo15GlyphText is extract_glyph_texts: the prompt's quoted texts
// (straight or curly quotes, duplicates dropped when there are several) as
// `Text "a". Text "b". `, or "" without any.
func HunyuanVideo15GlyphText(prompt string) string {
	var got []string
	for _, m := range hv15Quoted.FindAllStringSubmatch(prompt, -1) {
		s := m[1]
		if s == "" {
			s = m[2]
		}
		got = append(got, s)
	}
	if len(got) > 1 {
		seen := map[string]bool{}
		var u []string
		for _, s := range got {
			if !seen[s] {
				seen[s] = true
				u = append(u, s)
			}
		}
		got = u
	}
	if len(got) == 0 {
		return ""
	}
	parts := make([]string, len(got))
	for i, s := range got {
		parts[i] = "Text \"" + s + "\""
	}
	return strings.Join(parts, ". ") + ". "
}

// ByT5Tokenizer is transformers' ByT5Tokenizer: UTF-8 bytes offset by 3
// (pad 0, eos 1, unk 2) with added tokens (whole-string matches) and an eos
// at the end.
type ByT5Tokenizer struct {
	added []string // longest first
	ids   map[string]int64
}

// LoadByT5Tokenizer reads a tokenizer folder's added_tokens.json (none: plain
// bytes).
func LoadByT5Tokenizer(dir string) (*ByT5Tokenizer, error) {
	t := &ByT5Tokenizer{ids: map[string]int64{}}
	raw, err := os.ReadFile(filepath.Join(dir, "added_tokens.json"))
	if err != nil {
		if os.IsNotExist(err) {
			return t, nil
		}
		return nil, err
	}
	if err := json.Unmarshal(raw, &t.ids); err != nil {
		return nil, fmt.Errorf("byt5 added_tokens.json: %w", err)
	}
	for s := range t.ids {
		t.added = append(t.added, s)
	}
	sort.Slice(t.added, func(i, j int) bool {
		if len(t.added[i]) != len(t.added[j]) {
			return len(t.added[i]) > len(t.added[j])
		}
		return t.added[i] < t.added[j]
	})
	return t, nil
}

// Encode tokenizes s with the eos, truncated to max tokens.
func (t *ByT5Tokenizer) Encode(s string, maxLen int) []int64 {
	var ids []int64
	for i := 0; i < len(s); {
		matched := false
		for _, a := range t.added {
			if strings.HasPrefix(s[i:], a) {
				ids = append(ids, t.ids[a])
				i += len(a)
				matched = true
				break
			}
		}
		if !matched {
			ids = append(ids, int64(s[i])+3)
			i++
		}
	}
	if len(ids) > maxLen-1 {
		ids = ids[:maxLen-1]
	}
	return append(ids, 1)
}

// encodeText returns a prompt's Qwen2.5-VL states (1, N, 3584) (template
// dropped, real tokens only), its ByT5 states (nil without quoted text) and
// the ids.
func (p *HunyuanVideo15) encodeText(enc *models.Llama, b5 *models.T5Encoder, prompt string) (*tensor.Tensor, *tensor.Tensor, []int32, []int64, error) {
	user := prompt
	if user == "" {
		user = " "
	}
	text := "<|im_start|>system\n" + hv15System + "<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
	raw := p.Tok.Encode(text)
	if len(raw) > hv15MaxLen+hv15Crop {
		raw = raw[:hv15MaxLen+hv15Crop]
	}
	if len(raw) <= hv15Crop {
		return nil, nil, nil, nil, fmt.Errorf("hunyuanvideo15: prompt shorter than the template")
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	hs, err := enc.HiddenStates(x, []int{p.layer}, 0)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	h, err := narrowContigD(hs[0], 1, hv15Crop, len(ids)-hv15Crop)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	if h, err = toF32(h); err != nil {
		return nil, nil, nil, nil, err
	}
	if h, err = h.To(p.Dev); err != nil {
		return nil, nil, nil, nil, err
	}
	g := HunyuanVideo15GlyphText(prompt)
	if g == "" {
		return h, nil, raw, nil, nil
	}
	gids := p.Glyph.Encode(g, hv15GlyphLen)
	gt, err := tensor.New(gids, []int{1, len(gids)}, p.encDev)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	g2, err := b5.Forward(gt)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	if g2, err = toF32(g2); err != nil {
		return nil, nil, nil, nil, err
	}
	if g2, err = g2.To(p.Dev); err != nil {
		return nil, nil, nil, nil, err
	}
	return h, g2, raw, gids, nil
}

// hv15RGB is img as row-major RGB bytes.
func hv15RGB(img image.Image) ([]uint8, int, int) {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	rgb := make([]uint8, 0, 3*w*h)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			rgb = append(rgb, uint8(r>>8), uint8(g>>8), uint8(bl>>8))
		}
	}
	return rgb, w, h
}

// hv15CoverCrop is diffusers' resize_mode "crop": resized (Lanczos) to
// cover W x H, centre-cropped (black outside), as RGB bytes.
func hv15CoverCrop(img image.Image, W, H int) []uint8 {
	rgb, w, h := hv15RGB(img)
	sw, sh := W, H
	if float64(W)/float64(H) > float64(w)/float64(h) {
		sh = h * W / w
	} else {
		sw = w * H / h
	}
	res := models.ResizeRGBLanczos(rgb, w, h, sw, sh)
	x0, y0 := W/2-sw/2, H/2-sh/2
	out := make([]uint8, 3*W*H)
	for y := range H {
		for x := range W {
			sy, sx := y-y0, x-x0
			if sy >= 0 && sy < sh && sx >= 0 && sx < sw {
				copy(out[3*(y*W+x):3*(y*W+x)+3], res[3*(sy*sw+sx):3*(sy*sw+sx)+3])
			}
		}
	}
	return out
}

// planar is RGB bytes as (3, H, W) floats with v/127.5 − 1.
func planar(rgb []uint8, W, H int) []float32 {
	px := make([]float32, 3*H*W)
	for i := range H * W {
		for c := range 3 {
			px[c*H*W+i] = float32(rgb[3*i+c])/127.5 - 1
		}
	}
	return px
}

func (p *HunyuanVideo15) loadVAE() (*models.HunyuanVideo15VAE, error) {
	vae, err := models.LoadHunyuanVideo15VAE(p.sub("vae"), p.Dev)
	if err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 vae: %w", err)
	}
	if p.opts.TileSample > 0 {
		vae.TileSample = p.opts.TileSample
	}
	return vae, nil
}

// encodeImage fills e's image states, pixels and latent for the first frame
// (already resized and cropped to W x H).
func (p *HunyuanVideo15) encodeImage(e *HunyuanVideo15Embeds, rgb []uint8, W, H int) error {
	// SigLIP: bicubic to 384 x 384, [−1, 1].
	sq := models.ResizeRGB(rgb, W, H, hv15ImageSide, hv15ImageSide)
	e.ImagePixels = planar(sq, hv15ImageSide, hv15ImageSide)
	it, err := models.LoadImageText(p.sub("image_encoder"), p.encDev)
	if err != nil {
		return fmt.Errorf("hunyuanvideo15 image_encoder: %w", err)
	}
	if it.Vision == nil {
		return fmt.Errorf("hunyuanvideo15 image_encoder: no vision tower")
	}
	// The patch convolution (stride 14 on 384) reads only the first 27*14
	// rows and columns.
	P := it.Vision.Cfg.PatchSize
	k := hv15ImageSide / P * P
	crop := make([]float32, 0, 3*k*k)
	for c := range 3 {
		for y := range k {
			row := (c*hv15ImageSide + y) * hv15ImageSide
			crop = append(crop, e.ImagePixels[row:row+k]...)
		}
	}
	px, err := tensor.New(crop, []int{1, 3, k, k}, p.encDev)
	if err != nil {
		return err
	}
	vo, err := it.Vision.Forward(px, false)
	if err != nil {
		return err
	}
	if e.Image, err = vo.Last.To(p.Dev); err != nil {
		return err
	}
	it, vo = nil, nil
	releaseMemory()
	// The VAE latent (mode), scaled.
	vae, err := p.loadVAE()
	if err != nil {
		return err
	}
	t, err := tensor.New(planar(rgb, W, H), []int{1, 3, 1, H, W}, p.Dev)
	if err != nil {
		return err
	}
	var z *tensor.Tensor
	if p.opts.NoTiling {
		z, err = vae.EncodeMean(t)
	} else {
		z, err = vae.EncodeMeanTiled(t)
	}
	if err != nil {
		return err
	}
	zs, err := host(z)
	if err != nil {
		return err
	}
	s := float32(vae.Cfg.ScalingFactor)
	for i := range zs {
		zs[i] *= s
	}
	e.ImageLatent = zs
	vae = nil
	releaseMemory()
	return nil
}

// Encode computes o's conditioning (text encoders, and the image's for
// image-to-video) at size W x H.
func (p *HunyuanVideo15) Encode(o HunyuanVideo15Options, W, H int, cfg bool) (*HunyuanVideo15Embeds, error) {
	e := &HunyuanVideo15Embeds{}
	var enc *models.Llama
	if err := store16(p.opts.Storage16, false, func() (err error) {
		enc, err = models.LoadCausalLMFromHFOpts(p.sub("text_encoder"), p.encDev, dtype.F32, models.CausalLMOptions{Layers: p.layer})
		return
	}); err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 text_encoder: %w", err)
	}
	var b5 *models.T5Encoder
	if HunyuanVideo15GlyphText(o.Prompt) != "" || (cfg && HunyuanVideo15GlyphText(o.Negative) != "") {
		var err error
		if b5, err = models.LoadT5EncoderFromHF(p.sub("text_encoder_2"), p.encDev, dtype.F32); err != nil {
			return nil, fmt.Errorf("hunyuanvideo15 text_encoder_2: %w", err)
		}
	}
	var err error
	if e.Text, e.Text2, e.IDs, e.Glyph, err = p.encodeText(enc, b5, o.Prompt); err != nil {
		return nil, err
	}
	if cfg {
		if e.NegText, e.NegText2, _, _, err = p.encodeText(enc, b5, o.Negative); err != nil {
			return nil, err
		}
	}
	enc, b5 = nil, nil
	releaseMemory()
	if o.Image != nil {
		if err := p.encodeImage(e, hv15CoverCrop(o.Image, W, H), W, H); err != nil {
			return nil, err
		}
	}
	return e, nil
}

// Size is the clip's (width, height): o's, else the pipeline's bucket for
// the image (image-to-video) or 16:9.
func (p *HunyuanVideo15) Size(o HunyuanVideo15Options) (int, int) {
	if o.Width > 0 && o.Height > 0 {
		return o.Width, o.Height
	}
	h, w := 9, 16
	if o.Image != nil {
		b := o.Image.Bounds()
		h, w = b.Dy(), b.Dx()
	}
	H, W := HunyuanVideo15Size(h, w, p.Cfg.TargetSize)
	return W, H
}

// Generate makes one clip.
func (p *HunyuanVideo15) Generate(o HunyuanVideo15Options) (*HunyuanVideo15Result, error) {
	if p.I2V != (o.Image != nil || (o.Embeds != nil && o.Embeds.ImageLatent != nil)) {
		if p.I2V {
			return nil, fmt.Errorf("hunyuanvideo15: an image-to-video pipeline needs an image")
		}
		return nil, fmt.Errorf("hunyuanvideo15: a text-to-video pipeline takes no image")
	}
	if o.Frames == 0 {
		o.Frames = 121
	}
	if o.Steps == 0 {
		o.Steps = 50
		if p.Cfg.UseMeanflow {
			o.Steps = 12
		}
	}
	if o.Guidance == 0 {
		o.Guidance = p.Guidance
	}
	W, H := p.Size(o)
	if W%16 != 0 || H%16 != 0 || (o.Frames-1)%4 != 0 {
		return nil, fmt.Errorf("hunyuanvideo15: size %dx%d (multiples of 16) and %d frames (4k+1)", W, H, o.Frames)
	}
	cfg := o.Guidance > 1
	res := &HunyuanVideo15Result{Width: W, Height: H}

	// 1. Conditioning.
	e := o.Embeds
	if e == nil {
		var err error
		if e, err = p.Encode(o, W, H, cfg); err != nil {
			return nil, err
		}
	}
	res.Embeds = e
	if cfg && e.NegText == nil {
		return nil, fmt.Errorf("hunyuanvideo15: guidance without negative prompt states")
	}

	// 2. Noise, condition latents and mask.
	C := p.Cfg.OutChannels
	T, h, w := (o.Frames-1)/4+1, H/16, W/16
	n := C * T * h * w
	x := o.Noise
	if x == nil {
		x = randnF32(rand.New(rand.NewSource(o.Seed)), n)
	} else if len(x) != n {
		return nil, fmt.Errorf("hunyuanvideo15: noise of %d values, want %d", len(x), n)
	}
	x = append([]float32(nil), x...)
	hw := h * w
	cond := make([]float32, (C+1)*T*hw) // condition latents (C, T, h, w) then the mask (T, h, w)
	if e.ImageLatent != nil {
		if len(e.ImageLatent) != C*hw {
			return nil, fmt.Errorf("hunyuanvideo15: image latent of %d values, want %d", len(e.ImageLatent), C*hw)
		}
		for c := range C {
			copy(cond[c*T*hw:c*T*hw+hw], e.ImageLatent[c*hw:(c+1)*hw])
		}
		for i := range hw {
			cond[C*T*hw+i] = 1
		}
	}
	if p.Cfg.InChannels != 2*C+1 {
		return nil, fmt.Errorf("hunyuanvideo15: in_channels %d, want %d", p.Cfg.InChannels, 2*C+1)
	}

	// 3. Sampling.
	lin := make([]float64, o.Steps)
	for i := range lin {
		lin[i] = 1 - float64(i)/float64(o.Steps) // np.linspace(1, 0, steps + 1)[:-1]
	}
	sig := p.Sched.SigmasFrom(lin, 0)
	ts := make([]float32, o.Steps)
	for i := range ts {
		ts[i] = sig[i] * float32(p.Sched.NumTrainTimesteps)
	}
	var tr *models.HunyuanVideo15Transformer
	if err := store16(p.opts.Storage16, true, func() (err error) {
		tr, err = models.LoadHunyuanVideo15Transformer(p.sub("transformer"), p.Dev)
		return
	}); err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 transformer: %w", err)
	}
	in := make([]float32, (2*C+1)*T*hw)
	forward := func(text, text2 *tensor.Tensor, t, r float32) ([]float32, error) {
		xt, err := tensor.New(in, []int{1, 2*C + 1, T, h, w}, p.Dev)
		if err != nil {
			return nil, err
		}
		out, err := tr.Forward(xt, &models.HunyuanVideo15Inputs{Text: text, Text2: text2, Image: e.Image, T: t, R: r})
		if err != nil {
			return nil, err
		}
		return host(out)
	}
	for i, t := range ts {
		copy(in, x)
		copy(in[n:], cond)
		var r float32
		if i+1 < len(ts) {
			r = ts[i+1]
		}
		v, err := forward(e.Text, e.Text2, t, r)
		if err != nil {
			return nil, fmt.Errorf("hunyuanvideo15 step %d: %w", i, err)
		}
		if cfg {
			u, err := forward(e.NegText, e.NegText2, t, r)
			if err != nil {
				return nil, err
			}
			g := float32(o.Guidance)
			for j := range v {
				v[j] = u[j] + g*(v[j]-u[j])
			}
		}
		dt := sig[i+1] - sig[i]
		for j := range x {
			x[j] += dt * v[j]
		}
		if o.OnStep != nil {
			o.OnStep(i, x)
		}
	}
	tr = nil
	releaseMemory()

	// 4. Super-resolution.
	if o.SR != nil {
		res.BaseLatents, res.BaseWidth, res.BaseHeight = x, W, H
		if o.BaseVideo {
			bv, err := p.DecodeLatents(x, T, h, w)
			if err != nil {
				return nil, err
			}
			res.BaseVideo = bv
		}
		so := o.SROptions
		if so.Seed == 0 {
			so.Seed = o.Seed
		}
		if so.Image == nil {
			so.Image = o.Image
		}
		hr, W2, H2, err := p.SuperResolve(o.SR, x, T, h, w, e, so)
		if err != nil {
			return nil, err
		}
		x, h, w, res.Width, res.Height = hr, H2/16, W2/16, W2, H2
	}
	res.Latents = x

	// 5. Decode.
	v, err := p.DecodeLatents(x, T, h, w)
	if err != nil {
		return nil, err
	}
	res.Video = v
	return res, nil
}

// DecodeLatents decodes final latents (1, 32, T, h, w) to frames (1, 3, F,
// H, W) in [0, 1] on the CPU.
func (p *HunyuanVideo15) DecodeLatents(x []float32, T, h, w int) (*tensor.Tensor, error) {
	vae, err := p.loadVAE()
	if err != nil {
		return nil, err
	}
	zl := make([]float32, len(x))
	inv := float32(1 / vae.Cfg.ScalingFactor)
	for i, v := range x {
		zl[i] = v * inv
	}
	z, err := tensor.New(zl, []int{1, vae.Cfg.LatentChannels, T, h, w}, p.Dev)
	if err != nil {
		return nil, err
	}
	var d *tensor.Tensor
	if p.opts.NoTiling {
		d, err = vae.Decode(z)
	} else {
		d, err = vae.DecodeTiled(z)
	}
	if err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 vae decode: %w", err)
	}
	if d, err = d.To(device.CPU()); err != nil {
		return nil, err
	}
	out, err := toUnitRange(d)
	vae, z = nil, nil
	releaseMemory()
	return out, err
}
