package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// PAN2TransformerClass is the transformer class of IFM/PAN2.
const PAN2TransformerClass = "PAN2Transformer3DModel"

// pan2System is the system message PAN 2's prompts are encoded with.
const pan2System = "You are a helpful assistant. Generate the video with the following instructions."

// PAN2 is IFM/PAN2 (diffusers' PAN2ModularPipeline): text to video, and
// image to video from a first frame. The prompt goes through Qwen3.5-9B's
// chat template; the states of its third-last hidden layer, the template's
// system turn dropped, condition the 29B joint-attention transformer;
// flow-matching Euler with a shifted schedule and classifier-free guidance
// (the given first frame takes the conditional prediction); Wan 2.2's VAE.
// The text encoder is loaded for the prompts and freed before the
// transformer loads; the release's guardrail (a safety checker on the
// prompt and the video) is not ported.
type PAN2 struct {
	Dir         string
	Dev         device.Device
	EncoderDev  device.Device // where the text encoder runs (default Dev)
	Act         dtype.DType   // the text encoder's activations (BF16 as diffusers runs it, or F32)
	Tok         tokenizer.Tokenizer
	Transformer *models.PAN2Transformer // loaded on the first Generate
	VAE         *models.WanVAE
	Shift       float32 // the scheduler's shift (9)
	Storage16   bool    // the transformer's weights in BF16 with BF16 matmuls (default on a GPU), else F32
}

// PAN2Class is the modular pipeline class of IFM/PAN2.
const PAN2Class = "PAN2ModularPipeline"

// LoadPAN2 opens a PAN 2 pipeline (a folder or a Hub id, downloaded on first
// use) on dev: the tokenizer, the scheduler's shift and the VAE now, the text
// encoder and the transformer when Generate needs them.
func LoadPAN2(repo string, dev device.Device) (*PAN2, error) {
	if strings.Contains(strings.ToLower(repo), "fastpan2") {
		return nil, fmt.Errorf("pan2: %s needs its sparse attention (VSA), not ported yet", repo)
	}
	dir, err := snapshotExcept(repo, nil)
	if err != nil {
		return nil, err
	}
	sub := func(s string) string { return filepath.Join(dir, s) }
	p := &PAN2{Dir: dir, Dev: dev, EncoderDev: dev, Act: dtype.BF16, Shift: 9, Storage16: !device.IsCPU(dev)}
	if device.IsCPU(dev) {
		p.Act = dtype.F32
	}
	if p.Tok, err = tokenizer.Load(sub("tokenizer/tokenizer.json")); err != nil {
		return nil, fmt.Errorf("pan2 tokenizer: %w", err)
	}
	if raw, err := os.ReadFile(sub("scheduler/scheduler_config.json")); err == nil {
		var sc struct {
			Shift   float32 `json:"shift"`
			Dynamic bool    `json:"use_dynamic_shifting"`
		}
		if err := json.Unmarshal(raw, &sc); err != nil {
			return nil, fmt.Errorf("pan2 scheduler: %w", err)
		}
		if sc.Dynamic {
			return nil, fmt.Errorf("pan2 scheduler: dynamic shifting not supported")
		}
		if sc.Shift > 0 {
			p.Shift = sc.Shift
		}
	}
	if p.VAE, err = models.LoadWanVAE(sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("pan2 vae: %w", err)
	}
	return p, nil
}

// PAN2Options are one generation's settings; zero values take the
// release's defaults.
type PAN2Options struct {
	Prompt   string
	Negative string      // "": PAN 2's default, its time ranges set to the clip's length
	Image    image.Image // the first frame (image to video); nil: text to video
	Width    int         // 1248
	Height   int         // 704
	Frames   int         // 313, of the form 4n + 1
	FPS      float64     // 24: sets the length in the default negative prompt
	Steps    int         // 50
	Guidance float32     // 2.5; 1 or less: no guidance (no negative pass)
	Seed     uint64
	MaxText  int            // 1536 prompt tokens after the template
	Latents  *tensor.Tensor // (1, 48, 1 + (Frames−1)/4, H/16, W/16) initial noise, to match a reference run
	// PromptStates and NegativeStates (1, L, 4096), when set, replace the
	// text encoder (states from an earlier run or another device).
	PromptStates, NegativeStates *tensor.Tensor
	OnStep                       func(step, total int)
}

// PAN2Result is a generated clip.
type PAN2Result struct {
	Video   *tensor.Tensor // (1, 3, F, H, W) in [0, 1]
	Latents *tensor.Tensor // the denoised latents before de-normalisation
	FPS     float64
}

func (o *PAN2Options) defaults() {
	if o.Width == 0 {
		o.Width = 1248
	}
	if o.Height == 0 {
		o.Height = 704
	}
	if o.Frames == 0 {
		o.Frames = 313
	}
	if o.FPS == 0 {
		o.FPS = 24
	}
	if o.Steps == 0 {
		o.Steps = 50
	}
	if o.Guidance == 0 {
		o.Guidance = 2.5
	}
	if o.MaxText == 0 {
		o.MaxText = 1536
	}
}

// PAN2NegativePrompt is the default negative prompt for a clip of frames at
// fps: every time range "0 to (frames − 1) / fps" (Python's :g format).
func PAN2NegativePrompt(frames int, fps float64) string {
	span := "0 to " + strconv.FormatFloat(float64(frames-1)/fps, 'g', 6, 64)
	return strings.ReplaceAll(pan2DefaultNegative, "@@SPAN@@", span)
}

// PAN2Template is the chat-template text a prompt is encoded from.
func PAN2Template(prompt string) string {
	if prompt == "" {
		prompt = " "
	}
	return "<|im_start|>system\n" + pan2System + "<|im_end|>\n<|im_start|>user\n" + prompt +
		"<|im_end|>\n<|im_start|>assistant\n<think>\n"
}

// PAN2PromptIDs are the template's token ids cropped as diffusers does: from
// the user turn's text, at most max tokens after the user header.
func PAN2PromptIDs(tok tokenizer.Tokenizer, prompt string, max int) ([]int64, int, error) {
	all := tok.Encode(PAN2Template(prompt))
	head := tok.Encode("<|im_start|>user\n")
	crop := -1
	for i := 0; i+len(head) <= len(all) && crop < 0; i++ {
		match := true
		for j, v := range head {
			if all[i+j] != v {
				match = false
				break
			}
		}
		if match {
			crop = i + len(head)
		}
	}
	if crop < 0 {
		return nil, 0, fmt.Errorf("pan2: no user header in the template's tokens")
	}
	if len(all) > crop+max {
		all = all[:crop+max]
	}
	ids := make([]int64, len(all))
	for i, v := range all {
		ids[i] = int64(v)
	}
	return ids, crop, nil
}

// PAN2EncodeIDs runs enc's first NumLayers − 2 layers on ids and returns the
// states after crop, (1, len(ids) − crop, D) in F32 on dev.
func PAN2EncodeIDs(enc *models.Qwen35, ids []int64, crop int, dev device.Device) (*tensor.Tensor, error) {
	x, err := tensor.New(ids, []int{1, len(ids)}, enc.TokenEmb.Weight.Device())
	if err != nil {
		return nil, err
	}
	h, err := enc.HiddenAfter(x, enc.NumLayers()-2)
	if err != nil {
		return nil, err
	}
	if h, err = narrowContigD(h, 1, crop, len(ids)-crop); err != nil {
		return nil, err
	}
	if h, err = toF32(h); err != nil {
		return nil, err
	}
	return h.To(dev)
}

// encode returns the prompt's and (with guidance) the negative prompt's
// states, the text encoder loaded for them and freed after.
func (p *PAN2) encode(o PAN2Options) (pos, neg *tensor.Tensor, err error) {
	enc, err := models.LoadQwen35FromHF(filepath.Join(p.Dir, "text_encoder"), p.EncoderDev, p.Act)
	if err != nil {
		return nil, nil, fmt.Errorf("pan2 text encoder: %w", err)
	}
	defer releaseMemory()
	one := func(s string) (*tensor.Tensor, error) {
		ids, crop, err := PAN2PromptIDs(p.Tok, s, o.MaxText)
		if err != nil {
			return nil, err
		}
		return PAN2EncodeIDs(enc, ids, crop, p.Dev)
	}
	if pos, err = one(o.Prompt); err != nil {
		return nil, nil, err
	}
	if o.Guidance > 1 {
		n := o.Negative
		if n == "" {
			n = PAN2NegativePrompt(o.Frames, o.FPS)
		}
		if neg, err = one(n); err != nil {
			return nil, nil, err
		}
	}
	return pos, neg, nil
}

// PAN2Sigmas are the scheduler's steps + 1 sigmas: linspace(1, 0, steps +
// 1) without the last, shifted s·σ / (1 + (s − 1)·σ) in float32, then 0.
func PAN2Sigmas(steps int, shift float32) []float32 {
	out := make([]float32, steps+1)
	for i := range steps {
		s := float32(1 - float64(i)/float64(steps))
		out[i] = shift * s / (1 + (shift-1)*s)
	}
	return out
}

// PAN2ResizeCrop scales img to cover w x h (Lanczos, sizes rounded half to
// even as Python's round) and centre-crops it: PAN 2's first frame.
func PAN2ResizeCrop(img image.Image, w, h int) ([]uint8, error) {
	rgb, iw, ih := models.ImageRGB(img)
	sc := math.Max(float64(w)/float64(iw), float64(h)/float64(ih))
	nw, nh := int(math.RoundToEven(float64(iw)*sc)), int(math.RoundToEven(float64(ih)*sc))
	if nw < w || nh < h {
		return nil, fmt.Errorf("pan2: image resize to %dx%d does not cover %dx%d", nw, nh, w, h)
	}
	if nw != iw || nh != ih {
		rgb = models.ResizeRGBLanczos(rgb, iw, ih, nw, nh)
	}
	left, top := int(math.RoundToEven(float64(nw-w)/2)), int(math.RoundToEven(float64(nh-h)/2))
	out := make([]uint8, 0, 3*w*h)
	for y := range h {
		row := ((top+y)*nw + left) * 3
		out = append(out, rgb[row:row+3*w]...)
	}
	return out, nil
}

// condition is the (1, z + 1, F, h, w) conditioning: zeros, or the first
// frame's normalised latents in latent frame 0 with the mask channel 1 there.
func (p *PAN2) condition(img image.Image, z, F, h, w, W, H int) (*tensor.Tensor, int, error) {
	data := make([]float32, (z+1)*F*h*w)
	n := 0
	if img != nil {
		rgb, err := PAN2ResizeCrop(img, W, H)
		if err != nil {
			return nil, 0, err
		}
		px := make([]float32, 3*H*W)
		for c := range 3 {
			for i := range H * W {
				px[c*H*W+i] = float32(rgb[i*3+c])/255*2 - 1
			}
		}
		t, err := tensor.New(px, []int{1, 3, 1, H, W}, p.Dev)
		if err != nil {
			return nil, 0, err
		}
		if t, err = p.VAE.EncodeMean(t); err != nil {
			return nil, 0, err
		}
		if t, err = p.VAE.NormalizeLatents(t); err != nil {
			return nil, 0, err
		}
		if t, err = t.To(device.CPU()); err != nil {
			return nil, 0, err
		}
		if t.Dim(2) != 1 || t.Dim(3) != h || t.Dim(4) != w {
			return nil, 0, fmt.Errorf("pan2: image latents %v, want (1, %d, 1, %d, %d)", t.Shape(), z, h, w)
		}
		lat := tensor.MustSlice[float32](t)
		for c := range z {
			copy(data[c*F*h*w:c*F*h*w+h*w], lat[c*h*w:(c+1)*h*w])
		}
		for i := range h * w {
			data[z*F*h*w+i] = 1
		}
		n = 1
	}
	t, err := tensor.New(data, []int{1, z + 1, F, h, w}, p.Dev)
	return t, n, err
}

// Generate makes a clip.
func (p *PAN2) Generate(o PAN2Options) (*PAN2Result, error) {
	o.defaults()
	ts, ss := p.VAE.TemporalScale(), p.VAE.SpatialScale()
	if (o.Frames-1)%ts != 0 {
		return nil, fmt.Errorf("pan2: frames %d is not of the form %dn + 1", o.Frames, ts)
	}
	if o.Width%(2*ss) != 0 || o.Height%(2*ss) != 0 {
		return nil, fmt.Errorf("pan2: %dx%d is not a multiple of %d", o.Width, o.Height, 2*ss)
	}
	z := p.VAE.Cfg.ZDim
	F, h, w := (o.Frames-1)/ts+1, o.Height/ss, o.Width/ss
	pos, neg := o.PromptStates, o.NegativeStates
	var err error
	if pos == nil {
		if pos, neg, err = p.encode(o); err != nil {
			return nil, err
		}
	}
	cond, nCond, err := p.condition(o.Image, z, F, h, w, o.Width, o.Height)
	if err != nil {
		return nil, err
	}
	if p.Transformer == nil {
		load := func() (err error) {
			p.Transformer, err = models.LoadPAN2Transformer(filepath.Join(p.Dir, "transformer"), p.Dev)
			return err
		}
		if p.Storage16 {
			err = nn.WithWeightStorage16Mixed(dtype.BF16, load)
		} else {
			err = load()
		}
		if err != nil {
			return nil, err
		}
	}
	x := o.Latents
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, z*F*h*w)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		if x, err = tensor.New(noise, []int{1, z, F, h, w}, p.Dev); err != nil {
			return nil, err
		}
	} else if x.Rank() != 5 || x.Dim(1) != z || x.Dim(2) != F || x.Dim(3) != h || x.Dim(4) != w {
		return nil, fmt.Errorf("pan2: latents %v, want (1, %d, %d, %d, %d)", x.Shape(), z, F, h, w)
	} else if x, err = toF32Dev(x, p.Dev); err != nil {
		return nil, err
	}
	if x, err = PAN2Denoise(p.Transformer, x, cond, pos, neg, PAN2Sigmas(o.Steps, p.Shift), o.Guidance, nCond, o.OnStep); err != nil {
		return nil, err
	}
	p.Transformer = nil
	releaseMemory()
	res := &PAN2Result{Latents: x, FPS: o.FPS}
	zz, err := p.VAE.DenormalizeLatents(x)
	if err != nil {
		return nil, err
	}
	vid, err := p.VAE.Decode(zz)
	if err != nil {
		return nil, err
	}
	if res.Video, err = toUnitRange(vid); err != nil {
		return nil, err
	}
	return res, nil
}

// PAN2Denoise runs the Euler steps over sig (PAN2Sigmas) from the noise x
// (1, z, F, h, w) with the conditioning cond (1, z + 1, F, h, w) and the
// text states pos and neg (nil, or g <= 1: no guidance).
func PAN2Denoise(tr *models.PAN2Transformer, x, cond, pos, neg *tensor.Tensor, sig []float32, g float32, nCond int, onStep func(step, total int)) (*tensor.Tensor, error) {
	steps := len(sig) - 1
	for i := range steps {
		v, err := pan2Velocity(tr, x, cond, sig[i]*1000, pos, neg, g, nCond)
		if err != nil {
			return nil, fmt.Errorf("pan2 step %d: %w", i, err)
		}
		if v, err = ops.Affine(v, float64(sig[i+1]-sig[i]), 0); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, v); err != nil {
			return nil, err
		}
		if onStep != nil {
			onStep(i+1, steps)
		}
	}
	return x, nil
}

// pan2Velocity is one guided prediction at timestep t: uncond + g·(cond −
// uncond), the first nCond latent frames taking the conditional one.
func pan2Velocity(tr *models.PAN2Transformer, x, cond *tensor.Tensor, t float32, pos, neg *tensor.Tensor, g float32, nCond int) (*tensor.Tensor, error) {
	in, err := ops.Concat([]*tensor.Tensor{x, cond}, 1)
	if err != nil {
		return nil, err
	}
	vc, err := tr.Forward(in, t, pos)
	if err != nil || neg == nil || g <= 1 {
		return vc, err
	}
	vu, err := tr.Forward(in, t, neg)
	if err != nil {
		return nil, err
	}
	d, err := ops.Sub(vc, vu)
	if err != nil {
		return nil, err
	}
	if d, err = ops.Affine(d, float64(g), 0); err != nil {
		return nil, err
	}
	v, err := ops.Add(vu, d)
	if err != nil || nCond == 0 {
		return v, err
	}
	F := v.Dim(2)
	head, err := narrowContigD(vc, 2, 0, nCond)
	if err != nil {
		return nil, err
	}
	rest, err := narrowContigD(v, 2, nCond, F-nCond)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{head, rest}, 2)
}

// toF32Dev returns x in F32 on dev.
func toF32Dev(x *tensor.Tensor, dev device.Device) (*tensor.Tensor, error) {
	var err error
	if !x.Device().SameAs(dev) {
		if x, err = x.To(dev); err != nil {
			return nil, err
		}
	}
	return toF32(x)
}
