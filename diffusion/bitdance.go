package diffusion

import (
	"fmt"
	"image"
	"math"
	"path/filepath"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// BitDance is BitDanceT2IPipeline (shallowdream204/BitDance-14B-64x and
// -16x): text to image by a Qwen3 decoder over binary tokens, ps x ps
// tokens per step, each sampled by the diffusion head, then the binary
// autoencoder's decoder.
type BitDance struct {
	AR   *models.BitDanceAR
	Head *models.BitDanceHead
	AE   *models.BitDanceDecoder
	Tok  tokenizer.Tokenizer
	Dev  device.Device
	P    int // tokens per step (parallel_num)
	PS   int // their patch side, √P
}

// BitDanceSizes are the release's supported (height, width) pairs
// (t2i_pipeline.IMAGE_SIZE_LIST): the 1024 px area, then the 512 px area,
// which only BitDance-14B-16x was trained on.
var BitDanceSizes = [][2]int{
	{2048, 512}, {1920, 512}, {1536, 640}, {1280, 768}, {1152, 896}, {1024, 1024}, {896, 1152}, {768, 1280}, {640, 1536}, {512, 1920}, {512, 2048},
	{1024, 256}, {896, 256}, {640, 384}, {512, 512}, {384, 640}, {256, 896}, {256, 1024},
}

// IsBitDance reports whether repo names a BitDance text-to-image release
// (the original layout, not the diffusers conversions).
func IsBitDance(repo string) bool {
	b := strings.ToLower(filepath.Base(strings.TrimRight(repo, "/\\")))
	return strings.Contains(b, "bitdance") && !strings.Contains(b, "diffusers") && !strings.Contains(b, "tokenizer") && !strings.Contains(b, "imagenet")
}

// LoadBitDance loads a release folder or Hub repo with weights at wdt (BF16
// on GPUs as released; F32 on the CPU).
func LoadBitDance(repo string, dev device.Device, wdt dtype.DType) (*BitDance, error) {
	tj, err := hub.Download(repo, "main", "tokenizer.json")
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(tj)
	if err != nil {
		return nil, err
	}
	p := &BitDance{Tok: tok, Dev: dev}
	if p.Head, err = models.LoadBitDanceHead(repo, dev, wdt); err != nil {
		return nil, err
	}
	p.P = p.Head.Cfg.ParallelNum
	p.PS = int(math.Sqrt(float64(p.P)))
	if p.PS*p.PS != p.P {
		return nil, fmt.Errorf("bitdance: %d parallel tokens are not a square patch", p.P)
	}
	if p.AE, err = models.LoadBitDanceDecoder(repo, dev, wdt); err != nil {
		return nil, err
	}
	if p.AR, err = models.LoadBitDanceAR(repo, dev, wdt); err != nil {
		return nil, err
	}
	return p, nil
}

// BitDanceOptions configures one image.
type BitDanceOptions struct {
	Prompt string
	// Width and Height default to 1024; with the release's 16x
	// downsampling they must be one of BitDanceSizes.
	Width, Height int
	Steps         int     // the head's sampling steps (default 50; 25 is faster at some quality)
	Guidance      float64 // classifier-free guidance (default 7.5; 1 or less turns it off)
	Seed          uint64
	// Noise, when set, replaces the seeded draws (n standard normals per
	// call).
	Noise func(n int) []float32
	// OnStep sees each finished decoding step (i from 1 of n).
	OnStep func(i, n int)
	// OnHead (tests) sees step i's head conditions (G·P·D, the conditional
	// rows first) and its sampled vectors (P·Z) before the sign.
	OnHead func(i int, cond, pred []float32)
	// Bits (tests), when set and returning non-nil, replaces step i's
	// chosen bits (P·Z values of ±1) before they are kept and fed back:
	// teacher forcing from a reference run.
	Bits func(i int) []float32
}

// BitDanceResult is a generated image with its bits.
type BitDanceResult struct {
	Bits   []float32      // (tokens, Z), patch-major as the decoder made them
	Latent *tensor.Tensor // (1, Z, h, w) on the host
	Pixels *tensor.Tensor // the decoder's output (1, 3, H, W), F32 on the host
	Image  image.Image
}

func (p *BitDance) special(s string) (int64, error) {
	id := p.Tok.TokenToID(s)
	if id < 0 {
		return 0, fmt.Errorf("bitdance tokenizer: no %s", s)
	}
	return int64(id), nil
}

// prefix runs ids (the prompt, then <|vision_start|>, the two resolution
// tokens and the query tokens) into a new cache, the last P of them
// together, and returns their final states (P·D, host).
func (p *BitDance) prefix(ids []int64) (*models.KVCache, []float32, error) {
	ar := p.AR
	cache := models.NewKVCache(ar.LM.NumLayers())
	n := len(ids) - p.P
	h, err := ar.Embed(ids[:n])
	if err != nil {
		return nil, nil, err
	}
	if _, err := ar.Run(h, cache, true); err != nil {
		return nil, nil, err
	}
	if h, err = ar.Embed(ids[n:]); err != nil {
		return nil, nil, err
	}
	out, err := p.step(h, cache)
	return cache, out, err
}

// step runs a block of P inputs against cache and returns their states.
func (p *BitDance) step(h *tensor.Tensor, cache *models.KVCache) ([]float32, error) {
	o, err := p.AR.Run(h, cache, false)
	if err != nil {
		return nil, err
	}
	if o, err = o.To(device.CPU()); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](o)...), nil
}

// GenerateBits runs gen_image: the prompt as a chat turn (and, with
// guidance, the bare assistant turn as the unconditional prompt), then one
// step per patch of P tokens, and decodes the bits.
func (p *BitDance) GenerateBits(o BitDanceOptions) (*BitDanceResult, error) {
	if o.Width == 0 {
		o.Width = 1024
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	if o.Steps == 0 {
		o.Steps = models.BitDanceSampleSteps
	}
	if o.Guidance == 0 {
		o.Guidance = 7.5
	}
	patch := p.AE.Cfg.Patch()
	if patch == 16 && !slices.Contains(BitDanceSizes, [2]int{o.Height, o.Width}) {
		return nil, fmt.Errorf("bitdance: %d x %d (width x height) is not a supported size; the release's are (height x width) %v", o.Width, o.Height, BitDanceSizes)
	}
	gh, gw := o.Height/patch, o.Width/patch
	if gh*patch != o.Height || gw*patch != o.Width || gh%p.PS != 0 || gw%p.PS != 0 {
		return nil, fmt.Errorf("bitdance: %d x %d is not a multiple of %d", o.Width, o.Height, patch*p.PS)
	}
	noise := o.Noise
	if noise == nil {
		noise = models.BitDanceNoise(o.Seed)
	}
	// The image header: <|vision_start|><|res_h|><|res_w|><|query_1|>...
	head := make([]int64, 0, 2+p.P)
	for _, s := range []string{"<|vision_start|>", fmt.Sprintf("<|res_%d|>", gh), fmt.Sprintf("<|res_%d|>", gw)} {
		id, err := p.special(s)
		if err != nil {
			return nil, err
		}
		head = append(head, id)
	}
	for i := 1; i < p.P; i++ {
		id, err := p.special(fmt.Sprintf("<|query_%d|>", i))
		if err != nil {
			return nil, err
		}
		head = append(head, id)
	}
	encode := func(s string) []int64 {
		var ids []int64
		for _, id := range p.Tok.Encode(s) {
			ids = append(ids, int64(id))
		}
		return append(ids, head...)
	}
	G := 1
	if o.Guidance > 1 {
		G = 2
	}
	prompts := []string{"<|im_start|>user\n" + o.Prompt + "<|im_end|>\n<|im_start|>assistant\n", "<|im_start|>assistant\n"}[:G]
	caches := make([]*models.KVCache, G)
	states := make([][]float32, G)
	for g, s := range prompts {
		var err error
		if caches[g], states[g], err = p.prefix(encode(s)); err != nil {
			return nil, err
		}
	}
	defer func() {
		for _, c := range caches {
			c.Reset()
		}
	}()
	D := p.AR.LM.Cfg.HiddenSize
	pos, err := p.AR.Pos2D(gh, gw, p.PS)
	if err != nil {
		return nil, err
	}
	P, Z := p.P, p.Head.Cfg.ChTarget
	n := gh * gw / P
	bits := make([]float32, 0, gh*gw*Z)
	for i := range n {
		ps := pos[i*P*D : (i+1)*P*D]
		cond := make([]float32, 0, G*P*D)
		for g := range G {
			for j, v := range states[g] {
				cond = append(cond, v+ps[j])
			}
		}
		c, err := tensor.New(cond, []int{G, P, D}, p.Dev)
		if err != nil {
			return nil, err
		}
		pred, err := p.Head.Sample(c, float32(o.Guidance), o.Steps, noise)
		if err != nil {
			return nil, fmt.Errorf("bitdance step %d: %w", i, err)
		}
		if o.OnHead != nil {
			o.OnHead(i, cond, pred)
		}
		b := make([]float32, len(pred))
		for j, v := range pred {
			switch {
			case v > 0:
				b[j] = 1
			case v < 0:
				b[j] = -1
			}
		}
		if o.Bits != nil {
			if f := o.Bits(i); f != nil {
				if len(f) != len(b) {
					return nil, fmt.Errorf("bitdance step %d: %d forced bits, want %d", i, len(f), len(b))
				}
				b = f
			}
		}
		bits = append(bits, b...)
		if i+1 < n {
			x, err := p.AR.Project(b, P, ps)
			if err != nil {
				return nil, err
			}
			for g := range G {
				if states[g], err = p.step(x, caches[g]); err != nil {
					return nil, fmt.Errorf("bitdance step %d: %w", i, err)
				}
			}
		}
		if o.OnStep != nil {
			o.OnStep(i+1, n)
		}
	}
	// Patch-major tokens to the (1, Z, h, w) latent.
	z := make([]float32, Z*gh*gw)
	k := 0
	for ph := 0; ph < gh/p.PS; ph++ {
		for pw := 0; pw < gw/p.PS; pw++ {
			for a := range p.PS {
				for b := range p.PS {
					r, col := ph*p.PS+a, pw*p.PS+b
					for c := range Z {
						z[(c*gh+r)*gw+col] = bits[k*Z+c]
					}
					k++
				}
			}
		}
	}
	lat, err := tensor.New(z, []int{1, Z, gh, gw}, device.CPU())
	if err != nil {
		return nil, err
	}
	px, err := p.AE.Decode(lat)
	if err != nil {
		return nil, err
	}
	if px.DType() != dtype.F32 {
		if px, err = ops.Cast(px, dtype.F32); err != nil {
			return nil, err
		}
	}
	if px, err = px.To(device.CPU()); err != nil {
		return nil, err
	}
	if px, err = px.Contiguous(); err != nil {
		return nil, err
	}
	return &BitDanceResult{Bits: bits, Latent: lat, Pixels: px, Image: bitdanceImage(px)}, nil
}

// bitdanceImage is clamp(127.5·x + 128, 0, 255) truncated to bytes.
func bitdanceImage(px *tensor.Tensor) image.Image {
	v := tensor.MustSlice[float32](px)
	H, W := px.Dim(2), px.Dim(3)
	rgb := make([]uint8, H*W*3)
	for c := range 3 {
		for i := range H * W {
			f := 127.5*v[c*H*W+i] + 128
			rgb[i*3+c] = uint8(min(max(f, 0), 255))
		}
	}
	return rgbImage(rgb, W, H)
}

// Generate makes one image.
func (p *BitDance) Generate(o BitDanceOptions) (image.Image, error) {
	r, err := p.GenerateBits(o)
	if err != nil {
		return nil, err
	}
	return r.Image, nil
}
