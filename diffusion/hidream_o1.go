package diffusion

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// HiDreamO1Pipeline is HiDream-O1-Image's generate_image: text to image,
// or image editing and subject-driven generation from up to a few
// reference images, all in pixel space (no VAE, no separate text encoder).
type HiDreamO1Pipeline struct {
	M   *models.HiDreamO1
	Tok tokenizer.Tokenizer
	Dev device.Device
}

// LoadHiDreamO1 loads HiDream-ai/HiDream-O1-Image or -Dev (a Hub repo or a
// local folder) at weightDT; tokRepo, when set, is where tokenizer.json
// comes from (the tiny test fixture has none).
func LoadHiDreamO1(repo, tokRepo string, dev device.Device, weightDT dtype.DType) (*HiDreamO1Pipeline, error) {
	if tokRepo == "" {
		tokRepo = repo
	}
	tj, err := hub.Download(tokRepo, "main", "tokenizer.json")
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(tj)
	if err != nil {
		return nil, err
	}
	m, err := models.LoadHiDreamO1(repo, dev, weightDT)
	if err != nil {
		return nil, err
	}
	return &HiDreamO1Pipeline{M: m, Tok: tok, Dev: dev}, nil
}

// IsHiDreamO1 reports whether repo looks like a HiDream-O1-Image checkpoint
// (the name; its config is a plain qwen3_vl).
func IsHiDreamO1(repo string) bool {
	return strings.Contains(strings.ToLower(filepath.Base(repo)), "hidream-o1")
}

// HiDreamO1Options configures one image.
type HiDreamO1Options struct {
	Prompt string
	Refs   []image.Image // reference images: one edits it, several compose
	// Width and Height snap to the trained size with the closest aspect
	// ratio unless Exact (or KeepAspect with one reference, which takes the
	// reference's size at about 2048²).
	Width, Height int
	Exact         bool
	KeepAspect    bool
	// Dev selects HiDream-O1-Image-Dev's defaults: 28 steps on the fixed
	// schedule, no CFG, the Flash sampler (flow-match Euler for one
	// reference image). Otherwise the full model's: 50 UniPC steps, shift 3,
	// CFG 5.
	Dev       bool
	Steps     int     // 0: the default
	Guidance  float64 // < 0: the default; <= 1 turns CFG off
	Shift     float64 // 0: the default (UniPC)
	Timesteps []int   // an explicit schedule (with the Flash / Euler samplers)
	Sampler   string  // "unipc", "flash" or "euler" ("": the default)
	// NoiseScale is the starting noise's std (default 8, Dev 7.5); the Flash
	// sampler re-noises with NoiseScale to NoiseScaleEnd, each draw clipped
	// at NoiseClip times its std (Dev 2.5).
	NoiseScale, NoiseScaleEnd, NoiseClip float64
	Seed                                 uint64
	// Noise and Draws replace the random starting noise (1, N, 3072),
	// already scaled, and the Flash sampler's draws (tests).
	Noise  *tensor.Tensor
	Draws  func(step int) (*tensor.Tensor, error)
	OnStep func(step, total int)
	// OnPredict sees each forward's x prediction (1, N, 3072) by step and
	// sample (0 conditional, 1 unconditional).
	OnPredict func(step, sample int, x *tensor.Tensor)
}

// hidreamDevTimesteps is DEFAULT_TIMESTEPS, the Dev model's 28 steps.
var hidreamDevTimesteps = []int{999, 987, 974, 960, 945, 929, 913, 895, 877, 857, 836, 814, 790, 764, 737,
	707, 675, 640, 602, 560, 515, 464, 409, 347, 278, 199, 110, 8}

// hidreamSample is one forward's conditioning: the prompt's cache and the
// generation tokens' positions.
type hidreamSample struct {
	cache *models.KVCache
	pos   [3][]int64
}

// Generate makes one image.
func (p *HiDreamO1Pipeline) Generate(o HiDreamO1Options) (image.Image, error) {
	z, gw, gh, err := p.GeneratePatches(o)
	if err != nil {
		return nil, err
	}
	cpu, err := z.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if cpu.DType() != dtype.F32 {
		if cpu, err = ops.Cast(cpu, dtype.F32); err != nil {
			return nil, err
		}
	}
	return models.HiDreamO1Unpatch(tensor.MustSlice[float32](cpu), gw, gh), nil
}

// GeneratePatches runs the sampler and returns the final pixels as F32
// patches (1, gh·gw, 3072) in [-1, 1] with the patch grid's width and
// height.
func (p *HiDreamO1Pipeline) GeneratePatches(o HiDreamO1Options) (*tensor.Tensor, int, int, error) {
	m := p.M
	P := models.HiDreamO1Patch
	K := len(o.Refs)
	W, H := o.Width, o.Height
	if W <= 0 || H <= 0 {
		W, H = 2048, 2048
	}
	steps, guidance, shift, sampler := 50, 5.0, 3.0, "unipc"
	noiseScale, noiseEnd, clip := 8.0, 8.0, 0.0
	timesteps := o.Timesteps
	if o.Dev {
		steps, guidance, shift = 28, 0, 1
		noiseScale, noiseEnd, clip = 7.5, 7.5, 2.5
		sampler = "flash"
		if K == 1 {
			sampler = "euler"
		}
		if timesteps == nil {
			timesteps = hidreamDevTimesteps
		}
	}
	if o.Steps > 0 {
		steps = o.Steps
	}
	if o.Guidance >= 0 {
		guidance = o.Guidance
	}
	if o.Shift > 0 {
		shift = o.Shift
	}
	if o.Sampler != "" {
		sampler = o.Sampler
	}
	if o.NoiseScale > 0 {
		noiseScale, noiseEnd = o.NoiseScale, o.NoiseScale
	}
	if o.NoiseScaleEnd > 0 {
		noiseEnd = o.NoiseScaleEnd
	}
	if o.NoiseClip > 0 {
		clip = o.NoiseClip
	}
	if sampler != "unipc" && sampler != "flash" && sampler != "euler" {
		return nil, 0, 0, fmt.Errorf("hidream-o1: sampler %q (unipc, flash, euler)", sampler)
	}
	if sampler == "unipc" && o.Timesteps != nil {
		return nil, 0, 0, fmt.Errorf("hidream-o1: an explicit schedule needs the flash or euler sampler")
	}
	if sampler != "unipc" && timesteps == nil {
		return nil, 0, 0, fmt.Errorf("hidream-o1: the %s sampler needs a schedule (Timesteps or Dev)", sampler)
	}

	// Reference images: the generation-side patches at a size that shrinks
	// with their count, the vision tower's copies at about 384².
	var refRGB [][]uint8
	var refW, refH []int
	if o.KeepAspect && K == 1 {
		rgb, w, h, err := models.HiDreamO1Resize(o.Refs[0], 2048)
		if err != nil {
			return nil, 0, 0, err
		}
		refRGB, refW, refH = [][]uint8{rgb}, []int{w}, []int{h}
		W, H = w, h
	} else {
		if !o.Exact {
			W, H = models.HiDreamO1Snap(W, H)
		}
		ms := max(W, H)
		switch {
		case K == 1:
		case K == 2:
			ms = ms * 48 / 64
		case K <= 4:
			ms /= 2
		case K <= 8:
			ms = ms * 24 / 64
		default:
			ms /= 4
		}
		for _, r := range o.Refs {
			rgb, w, h, err := models.HiDreamO1Resize(r, ms)
			if err != nil {
				return nil, 0, 0, err
			}
			refRGB, refW, refH = append(refRGB, rgb), append(refW, w), append(refH, h)
		}
	}
	if W%P != 0 || H%P != 0 {
		return nil, 0, 0, fmt.Errorf("hidream-o1: %dx%d is not a multiple of %d", W, H, P)
	}
	gw, gh := W/P, H/P
	nTgt := gw * gh

	var refPatches []float32
	var grids [][3]int
	var img *tensor.Tensor
	var deep []*tensor.Tensor
	var condTokens []int
	if K > 0 {
		v, err := m.VisionTower()
		if err != nil {
			return nil, 0, 0, err
		}
		cfg := v.ImageConfig()
		cfg.TorchResize = true // Qwen2VLImageProcessorFast
		cs := 384
		if K > 8 {
			cs /= 2
		} else if K > 4 {
			cs = cs * 48 / 64
		}
		var feats []*tensor.Tensor
		var deeps [][]*tensor.Tensor
		for i := range K {
			refPatches = append(refPatches, models.HiDreamO1Patches(refRGB[i], refW[i], refH[i])...)
			cw, ch := models.HiDreamO1CondSize(cs, float64(refW[i])/float64(refH[i]))
			small := models.ResizeRGBLanczos(refRGB[i], refW[i], refH[i], cw, ch)
			px, grid, err := models.Qwen35ImagePatches(rgbImage(small, cw, ch), cfg)
			if err != nil {
				return nil, 0, 0, err
			}
			pt, err := tensor.New(px, []int{grid[0] * grid[1] * grid[2], len(px) / (grid[0] * grid[1] * grid[2])}, p.Dev)
			if err != nil {
				return nil, 0, 0, err
			}
			f, d, err := v.ForwardDeepstack(pt, [][3]int{grid})
			if err != nil {
				return nil, 0, 0, fmt.Errorf("hidream-o1 vision tower: %w", err)
			}
			feats, deeps = append(feats, f), append(deeps, d)
			mg := cfg.MergeSize
			grids = append(grids, [3]int{grid[0], grid[1] / mg, grid[2] / mg})
			condTokens = append(condTokens, grid[0]*grid[1]*grid[2]/(mg*mg))
		}
		if img, err = ops.Concat(feats, 0); err != nil {
			return nil, 0, 0, err
		}
		for j := range deeps[0] {
			parts := make([]*tensor.Tensor, K)
			for i := range K {
				parts[i] = deeps[i][j]
			}
			d, err := ops.Concat(parts, 0)
			if err != nil {
				return nil, 0, 0, err
			}
			deep = append(deep, d)
		}
	}
	grids = append(grids, [3]int{1, gh, gw})
	for i := range K {
		grids = append(grids, [3]int{1, refH[i] / P, refW[i] / P})
	}
	skip := make([]int, len(grids))
	for i := K; i < len(skip); i++ {
		skip[i] = 1
	}

	prompts := []string{o.Prompt}
	if guidance > 1 {
		prompts = append(prompts, " ")
	}
	var samples []hidreamSample
	for _, text := range prompts {
		ids, err := p.hidreamIDs(text, condTokens)
		if err != nil {
			return nil, 0, 0, err
		}
		pos, err := models.HiDreamO1Positions(ids, m.LM.Cfg.ImageTokenID, p.special("<|vision_start|>"), grids, skip)
		if err != nil {
			return nil, 0, 0, err
		}
		pre := len(ids) - 1 // the timestep token and after are generation tokens
		var prePos, genPos [3][]int64
		for a := range 3 {
			prePos[a], genPos[a] = pos[a][:pre], pos[a][pre:]
		}
		cache, err := m.HiDreamPrefix(ids[:pre], img, deep, prePos)
		if err != nil {
			return nil, 0, 0, err
		}
		samples = append(samples, hidreamSample{cache: cache, pos: genPos})
	}

	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	z := o.Noise
	if z == nil {
		n, err := randnTensor(rng, []int{1, 3, H, W}, device.CPU())
		if err != nil {
			return nil, 0, 0, err
		}
		if z, err = hidreamPatchify(n, noiseScale, gw, gh); err != nil {
			return nil, 0, 0, err
		}
	}
	var err error
	if z, err = z.To(p.Dev); err != nil {
		return nil, 0, 0, err
	}
	if z.DType() != dtype.F32 {
		if z, err = ops.Cast(z, dtype.F32); err != nil {
			return nil, 0, 0, err
		}
	}
	var refT *tensor.Tensor
	if K > 0 {
		if refT, err = tensor.New(refPatches, []int{1, len(refPatches) / (3 * P * P), 3 * P * P}, p.Dev); err != nil {
			return nil, 0, 0, err
		}
	}

	// The schedule: integer timesteps (the model sees 1 − t/1000) and the
	// sampler's sigmas.
	var ts []int
	var uni *FlowUniPC
	var sig []float32
	if sampler == "unipc" {
		uni = NewFlowUniPC(shift)
		uni.WanSpacing = true // the repo's FlowUniPCMultistepScheduler, built with the shift
		uni.InitShift = shift
		uni.SetTimesteps(steps)
		for _, t := range uni.Timesteps {
			ts = append(ts, int(t))
		}
	} else {
		ts = timesteps
		for _, t := range ts {
			sig = append(sig, float32(t)/1000)
		}
		sig = append(sig, 0)
	}
	for i, t := range ts {
		tf := float32(t)
		tPix := 1 - tf/1000
		sigma := max(tf/1000, 0.001)
		var vs []*tensor.Tensor
		for si, s := range samples {
			in := z
			if refT != nil {
				if in, err = ops.Concat([]*tensor.Tensor{z, refT}, 1); err != nil {
					return nil, 0, 0, err
				}
			}
			x, err := m.HiDreamPredict(s.cache, tPix, in, nTgt, s.pos)
			if err != nil {
				return nil, 0, 0, err
			}
			if x.DType() != dtype.F32 {
				if x, err = ops.Cast(x, dtype.F32); err != nil {
					return nil, 0, 0, err
				}
			}
			if o.OnPredict != nil {
				o.OnPredict(i, si, x)
			}
			d, err := ops.Sub(x, z)
			if err != nil {
				return nil, 0, 0, err
			}
			v, err := ops.Affine(d, float64(1/sigma), 0)
			if err != nil {
				return nil, 0, 0, err
			}
			vs = append(vs, v)
		}
		v := vs[0]
		if len(vs) > 1 { // v_u + g·(v_c − v_u)
			d, err := ops.Sub(vs[0], vs[1])
			if err != nil {
				return nil, 0, 0, err
			}
			if v, err = axpy(vs[1], float32(guidance), d); err != nil {
				return nil, 0, 0, err
			}
		}
		mo, err := ops.Affine(v, -1, 0) // the scheduler's model_output
		if err != nil {
			return nil, 0, 0, err
		}
		switch sampler {
		case "unipc":
			z, err = uni.Step(mo, z)
		case "euler":
			z, err = axpy(z, sig[i+1]-sig[i], mo)
		case "flash":
			den, e := axpy(z, -sig[i], mo) // the x0 prediction
			if e != nil {
				return nil, 0, 0, e
			}
			sn := noiseScale
			if len(ts) > 1 {
				sn = noiseScale + (noiseEnd-noiseScale)*float64(i)/float64(len(ts)-1)
			}
			var nz *tensor.Tensor
			if o.Draws != nil {
				nz, e = o.Draws(i)
			} else {
				nz, e = randnTensor(rng, []int{1, mo.Dim(1), mo.Dim(2)}, device.CPU())
			}
			if e != nil {
				return nil, 0, 0, e
			}
			if nz, e = hidreamClip(nz, clip); e != nil {
				return nil, 0, 0, e
			}
			if nz, e = nz.To(p.Dev); e != nil {
				return nil, 0, 0, e
			}
			sn1 := sig[i+1]
			if den, e = ops.Affine(den, float64(1-sn1), 0); e != nil {
				return nil, 0, 0, e
			}
			z, err = axpy(den, float32(float64(sn1)*sn), nz)
		}
		if err != nil {
			return nil, 0, 0, err
		}
		if o.OnStep != nil {
			o.OnStep(i+1, len(ts))
		}
	}
	return z, gw, gh, nil
}

func (p *HiDreamO1Pipeline) special(s string) int64 { return int64(p.Tok.TokenToID(s)) }

// hidreamIDs is the chat template with one image per condition image
// (each expanded to its merged token count) and the generation prefix
// <|boi_token|><|tms_token|>.
func (p *HiDreamO1Pipeline) hidreamIDs(prompt string, condTokens []int) ([]int64, error) {
	var b strings.Builder
	b.WriteString("<|im_start|>user\n")
	for range condTokens {
		b.WriteString("<|vision_start|><|image_pad|><|vision_end|>")
	}
	b.WriteString(prompt)
	b.WriteString("<|im_end|>\n<|im_start|>assistant\n<|boi_token|><|tms_token|>")
	for _, s := range []string{"<|image_pad|>", "<|boi_token|>", "<|tms_token|>", "<|vision_start|>"} {
		if p.Tok.TokenToID(s) < 0 {
			return nil, fmt.Errorf("hidream-o1 tokenizer: no %s", s)
		}
	}
	pad := p.special("<|image_pad|>")
	var ids []int64
	k := 0
	for _, id := range p.Tok.Encode(b.String()) {
		if int64(id) == pad {
			if k >= len(condTokens) {
				return nil, fmt.Errorf("hidream-o1: the prompt contains <|image_pad|>")
			}
			for range condTokens[k] {
				ids = append(ids, p.M.LM.Cfg.ImageTokenID)
			}
			k++
			continue
		}
		ids = append(ids, int64(id))
	}
	if ids[len(ids)-1] != p.M.TmsToken {
		return nil, fmt.Errorf("hidream-o1: the prompt does not end in <|tms_token|>")
	}
	return ids, nil
}

// hidreamPatchify scales noise (1, 3, H, W) and lays it out as (1, gh·gw,
// 3·32·32) patches, channel-major inside each patch.
func hidreamPatchify(n *tensor.Tensor, scale float64, gw, gh int) (*tensor.Tensor, error) {
	const P = models.HiDreamO1Patch
	src := tensor.MustSlice[float32](n)
	W := gw * P
	H := gh * P
	out := make([]float32, len(src))
	i := 0
	for py := range gh {
		for px := range gw {
			for c := range 3 {
				for y := range P {
					for x := range P {
						out[i] = float32(scale) * src[(c*H+py*P+y)*W+px*P+x]
						i++
					}
				}
			}
		}
	}
	return tensor.New(out, []int{1, gh * gw, 3 * P * P}, device.CPU())
}

// hidreamClip clamps a draw at ±clip·std (unbiased) when clip > 0.
func hidreamClip(nz *tensor.Tensor, clip float64) (*tensor.Tensor, error) {
	if clip <= 0 {
		return nz, nil
	}
	cpu, err := nz.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if cpu.DType() != dtype.F32 {
		if cpu, err = ops.Cast(cpu, dtype.F32); err != nil {
			return nil, err
		}
	}
	v := tensor.MustSlice[float32](cpu)
	var s, ss float64
	for _, x := range v {
		s += float64(x)
	}
	mean := s / float64(len(v))
	for _, x := range v {
		ss += (float64(x) - mean) * (float64(x) - mean)
	}
	lim := clip * math.Sqrt(ss/float64(len(v)-1))
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(math.Max(-lim, math.Min(lim, float64(x))))
	}
	return tensor.New(out, []int{1, cpu.Dim(1), cpu.Dim(2)}, device.CPU())
}
