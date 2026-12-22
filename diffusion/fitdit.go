package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// FitDiT is FitDiT's StableDiffusion3TryOnPipeline (BoyuanJiang/FitDiT,
// CC BY-NC-SA 4.0: non-commercial use only). The garment's CLIP ViT-L and
// ViT-bigG image embeddings are the pooled conditioning; the garment DiT
// (transformer_garm) runs once at timestep 0 on the garment's latents and
// its per-block keys and values join the try-on DiT's (transformer_vton)
// self-attention; the try-on DiT denoises [latents; masked-person latents;
// mask] with the PoseGuider's tokens added, stepped by flow-matching Euler
// with classifier-free guidance whose unconditional half has zero garment
// latents and zero image embeddings. There is no text prompt.
//
// The mask and the pose image are inputs: FitDiT makes them with its own
// human parser and DWPose keypoints (get_mask_location's dilated, relaxed
// garment area; DWPose's rendered skeleton), which Light does not run.
type FitDiT struct {
	Garm, Vton   *models.FitDiTTransformer
	Pose         *models.PoseGuider
	CLIPL, CLIPG *models.ImageText // nil between images unless KeepEncoders
	Proc         models.ImageProcessorConfig
	VAE          *models.FluxVAE
	Scheduler    *FlowMatchEuler
	Dev          device.Device
	opts         FitDiTLoadOptions
	vaeScale     int
}

// FitDiT's image encoders (the pipeline loads them from these repos).
const (
	FitDiTCLIPLarge = "openai/clip-vit-large-patch14"
	FitDiTCLIPBigG  = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"
)

// FitDiTLoadOptions adjust LoadFitDiT.
type FitDiTLoadOptions struct {
	// CLIPLarge and CLIPBigG are CLIPVisionModelWithProjection (or
	// CLIPModel) folders; the pipeline folder's image_encoder_large /
	// image_encoder_bigG when empty.
	CLIPLarge, CLIPBigG string
	// KeepEncoders keeps the CLIP encoders loaded between images; by
	// default each image loads them, embeds the garment and frees them
	// before the transformers run (bigG's vision tower alone is 7 GB at
	// F32).
	KeepEncoders bool
	// Storage16 keeps the transformers' matmul weights in BF16 (F32
	// compute): FitDiT's two 2B DiTs then take 8 GB instead of 16.
	Storage16 bool
}

// LoadFitDiT loads a FitDiT folder or Hub repo (BoyuanJiang/FitDiT, gated:
// accept its terms first; transformer_garm, transformer_vton, pose_guider,
// vae, scheduler) onto dev. Without image_encoder_large / image_encoder_bigG
// folders (or the options) the encoders come from FitDiTCLIPLarge and
// FitDiTCLIPBigG, as FitDiT's demo loads them.
func LoadFitDiT(repo string, dev device.Device, o FitDiTLoadOptions) (*FitDiT, error) {
	dir, err := snapshotExcept(repo, nil)
	if err != nil {
		return nil, err
	}
	for _, c := range []struct {
		opt       *string
		sub, repo string
	}{{&o.CLIPLarge, "image_encoder_large", FitDiTCLIPLarge}, {&o.CLIPBigG, "image_encoder_bigG", FitDiTCLIPBigG}} {
		if *c.opt == "" {
			*c.opt = filepath.Join(dir, c.sub)
			if _, err := os.Stat(filepath.Join(*c.opt, "config.json")); err != nil {
				*c.opt = c.repo
			}
		}
		if *c.opt, err = clipVisionSnapshot(*c.opt); err != nil {
			return nil, fmt.Errorf("fitdit %s: %w", c.sub, err)
		}
	}
	p := &FitDiT{Dev: dev, opts: o, Proc: models.DefaultImageProcessor("clip")}
	load := func(f func() error) error {
		if o.Storage16 {
			return nn.WithWeightStorage16(dtype.BF16, f)
		}
		return f()
	}
	err = load(func() (err error) {
		if p.Garm, err = models.LoadFitDiTTransformer(filepath.Join(dir, "transformer_garm"), dev); err != nil {
			return fmt.Errorf("fitdit transformer_garm: %w", err)
		}
		if p.Vton, err = models.LoadFitDiTTransformer(filepath.Join(dir, "transformer_vton"), dev); err != nil {
			return fmt.Errorf("fitdit transformer_vton: %w", err)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(p.Garm.Blocks) != len(p.Vton.Blocks) || p.Garm.Cfg.NumHeads*p.Garm.Cfg.HeadDim != p.Vton.Cfg.NumHeads*p.Vton.Cfg.HeadDim {
		return nil, fmt.Errorf("fitdit: the garment and try-on transformers differ in depth or width")
	}
	if p.Pose, err = models.LoadPoseGuider(filepath.Join(dir, "pose_guider"), dev); err != nil {
		return nil, err
	}
	if p.VAE, err = models.LoadFluxVAE(filepath.Join(dir, "vae"), dev); err != nil {
		return nil, fmt.Errorf("fitdit vae: %w", err)
	}
	if p.VAE.Encoder == nil {
		return nil, fmt.Errorf("fitdit: the VAE has no encoder weights")
	}
	if p.Scheduler, err = LoadFlowMatchEuler(filepath.Join(dir, "scheduler")); err != nil {
		return nil, err
	}
	if p.Scheduler.UseDynamicShifting {
		return nil, fmt.Errorf("fitdit: a dynamically shifted scheduler is not supported")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "vae", "config.json"))
	if err != nil {
		return nil, err
	}
	var vc struct {
		BlockOut []int `json:"block_out_channels"`
	}
	if err := json.Unmarshal(raw, &vc); err != nil {
		return nil, err
	}
	p.vaeScale = 1 << (len(vc.BlockOut) - 1)
	if want := p.vaeScale * p.Vton.Cfg.PatchSize; p.Pose.Scale() != want {
		return nil, fmt.Errorf("fitdit: the pose guider makes a token per %d pixels, the transformer per %d", p.Pose.Scale(), want)
	}
	if in := p.Vton.Cfg.InChannels; in != 2*p.Garm.Cfg.InChannels+1 {
		return nil, fmt.Errorf("fitdit: transformer_vton takes %d channels, want 2 x %d + 1", in, p.Garm.Cfg.InChannels)
	}
	if o.KeepEncoders {
		if err := p.loadEncoders(); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// clipVisionSnapshot is a CLIP folder, or a Hub repo's config.json,
// preprocessor_config.json and transformers safetensors (model.safetensors
// or its shards; not the open_clip copies laion's repos also hold).
func clipVisionSnapshot(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	cfg, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return "", err
	}
	n := 0
	for _, f := range files {
		name := f.Name
		if name == "preprocessor_config.json" || name == "model.safetensors.index.json" ||
			(strings.HasPrefix(name, "model") && strings.HasSuffix(name, ".safetensors") && !strings.Contains(name, "/")) {
			if _, err := hub.Download(repo, "main", name); err != nil {
				return "", fmt.Errorf("%s/%s: %w", repo, name, err)
			}
			if strings.HasSuffix(name, ".safetensors") {
				n++
			}
		}
	}
	if n == 0 {
		return "", fmt.Errorf("%s has no transformers safetensors (model.safetensors)", repo)
	}
	return filepath.Dir(cfg), nil
}

func (p *FitDiT) loadEncoders() (err error) {
	if p.CLIPL, err = models.LoadImageText(p.opts.CLIPLarge, p.Dev); err != nil {
		return fmt.Errorf("fitdit image_encoder_large: %w", err)
	}
	if p.CLIPG, err = models.LoadImageText(p.opts.CLIPBigG, p.Dev); err != nil {
		return fmt.Errorf("fitdit image_encoder_bigG: %w", err)
	}
	return nil
}

// SizeUnit is what the image sides must be multiples of (VAE scale x patch).
func (p *FitDiT) SizeUnit() int { return p.vaeScale * p.Vton.Cfg.PatchSize }

// FitDiTOptions control one try-on.
type FitDiTOptions struct {
	// Person, Garment and Pose are Width x Height pictures (resized
	// bicubically when not); FitDiT's demo pads each to 3:4 first.
	Person, Garment, Pose image.Image
	// Mask (Width x Height, row-major, in [0, 1]) is the area to repaint:
	// pixels at 0.5 or more are blanked from the person, and the latent
	// mask channel takes the nearest pixel's value.
	Mask          []float32
	Width, Height int     // default 768 x 1024 (FitDiT's smallest resolution)
	Steps         int     // default 20 (the demo's)
	Guidance      float32 // default 2 (the demo's); 1 or less: none
	Seed          uint64
	Latents       *tensor.Tensor // (1, 16, h, w) initial noise instead of Seed's
	// OnEps receives the first step's guided velocity; OnStep each step.
	OnEps  func(*tensor.Tensor)
	OnStep func(i, n int)
}

// FitDiTResult is the try-on and what produced it.
type FitDiTResult struct {
	Image        *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	Latents      *tensor.Tensor // the final latents (1, 16, h, w)
	Pooled       *tensor.Tensor // (1, P): [CLIP-L; bigG] image embeddings of the garment
	MaskedLatent *tensor.Tensor // (1, 16, h, w)
	MaskLatent   *tensor.Tensor // (1, 1, h, w)
	PoseTokens   *tensor.Tensor // (1, N, D)
	GarmentKV    []models.FitDiTKV
	Sigmas       []float32
}

// Generate dresses the person in the garment.
func (p *FitDiT) Generate(o FitDiTOptions) (*FitDiTResult, error) {
	if o.Width == 0 {
		o.Width = 768
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	if o.Steps == 0 {
		o.Steps = 20
	}
	if o.Guidance == 0 {
		o.Guidance = 2
	}
	W, H := o.Width, o.Height
	if u := p.SizeUnit(); W%u != 0 || H%u != 0 {
		return nil, fmt.Errorf("fitdit: width and height must be multiples of %d (got %d x %d)", u, W, H)
	}
	if o.Person == nil || o.Garment == nil || o.Pose == nil {
		return nil, fmt.Errorf("fitdit: a person, a garment and a pose image are needed")
	}
	if len(o.Mask) != W*H {
		return nil, fmt.Errorf("fitdit: mask of %d values, want %d x %d", len(o.Mask), W, H)
	}
	dev := p.Dev
	cfgOn := o.Guidance > 1
	r := &FitDiTResult{}
	scalar := func(v float32) (*tensor.Tensor, error) { return tensor.New([]float32{v}, []int{1}, dev) }
	// 1. The garment's image embeddings (vit_processing: CLIPImageProcessor()).
	if p.CLIPL == nil || p.CLIPG == nil {
		if err := p.loadEncoders(); err != nil {
			return nil, err
		}
	}
	px, err := models.PreprocessImage(o.Garment, p.Proc)
	if err != nil {
		return nil, err
	}
	pt, err := tensor.New(px.Pixels, []int{1, 3, px.H, px.W}, dev)
	if err != nil {
		return nil, err
	}
	el, err := p.CLIPL.ImageEmbeds(pt)
	if err != nil {
		return nil, fmt.Errorf("fitdit image_encoder_large: %w", err)
	}
	eg, err := p.CLIPG.ImageEmbeds(pt)
	if err != nil {
		return nil, fmt.Errorf("fitdit image_encoder_bigG: %w", err)
	}
	if r.Pooled, err = ops.Concat([]*tensor.Tensor{el, eg}, 1); err != nil {
		return nil, err
	}
	if !p.opts.KeepEncoders {
		p.CLIPL, p.CLIPG = nil, nil
		releaseMemory()
	}
	if r.Pooled.Dim(1) != p.Vton.Cfg.PooledDim || r.Pooled.Dim(1) != p.Garm.Cfg.PooledDim {
		return nil, fmt.Errorf("fitdit: image embeddings %d wide, the transformers take %d", r.Pooled.Dim(1), p.Vton.Cfg.PooledDim)
	}
	// 2. The masked person and the garment through the VAE (posterior
	// means; FitDiT samples), the mask at latent size (nearest).
	s := p.vaeScale
	h, w := H/s, W/s
	person := pixelsAt(o.Person, W, H)
	for c := range 3 {
		for i, m := range o.Mask {
			if !(m < 0.5) {
				person[c*W*H+i] = 0
			}
		}
	}
	enc := func(px []float32) (*tensor.Tensor, error) {
		x, err := tensor.New(px, []int{1, 3, H, W}, dev)
		if err != nil {
			return nil, err
		}
		z, err := p.VAE.Encoder.Mode(x)
		if err != nil {
			return nil, err
		}
		sh, err := scalar(p.VAE.ShiftFactor)
		if err != nil {
			return nil, err
		}
		if z, err = ops.Sub(z, sh); err != nil {
			return nil, err
		}
		sc, err := scalar(p.VAE.ScalingFactor)
		if err != nil {
			return nil, err
		}
		return ops.Mul(z, sc)
	}
	if r.MaskedLatent, err = enc(person); err != nil {
		return nil, fmt.Errorf("fitdit: person latents: %w", err)
	}
	garm, err := enc(pixelsAt(o.Garment, W, H))
	if err != nil {
		return nil, fmt.Errorf("fitdit: garment latents: %w", err)
	}
	ml := make([]float32, h*w)
	for y := range h {
		for x := range w {
			ml[y*w+x] = o.Mask[y*s*W+x*s]
		}
	}
	if r.MaskLatent, err = tensor.New(ml, []int{1, 1, h, w}, dev); err != nil {
		return nil, err
	}
	// 3. The pose tokens.
	pp, err := tensor.New(pixelsAt(o.Pose, W, H), []int{1, 3, H, W}, dev)
	if err != nil {
		return nil, err
	}
	if r.PoseTokens, err = p.Pose.Forward(pp); err != nil {
		return nil, err
	}
	// 4. The guided batch: [unconditional; conditional].
	C := p.Garm.Cfg.InChannels
	pool, cond, pose, garmIn := r.Pooled, r.MaskedLatent, r.PoseTokens, garm
	cat := func(a, b *tensor.Tensor) (*tensor.Tensor, error) { return ops.Concat([]*tensor.Tensor{a, b}, 0) }
	if cond, err = ops.Concat([]*tensor.Tensor{r.MaskedLatent, r.MaskLatent}, 1); err != nil {
		return nil, err
	}
	B := 1
	if cfgOn {
		B = 2
		zp, err := tensor.Zeros(dtype.F32, pool.Shape().Dims(), dev)
		if err != nil {
			return nil, err
		}
		if pool, err = cat(zp, pool); err != nil {
			return nil, err
		}
		zg, err := tensor.Zeros(dtype.F32, garm.Shape().Dims(), dev)
		if err != nil {
			return nil, err
		}
		if garmIn, err = cat(zg, garm); err != nil {
			return nil, err
		}
		if cond, err = cat(cond, cond); err != nil {
			return nil, err
		}
		if pose, err = cat(pose, pose); err != nil {
			return nil, err
		}
	}
	ts := make([]float32, B)
	if r.GarmentKV, err = p.Garm.GarmentKV(garmIn, pool, ts); err != nil {
		return nil, err
	}
	// 5. Noise, then flow-matching Euler.
	x := o.Latents
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, C*h*w)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		if x, err = tensor.New(noise, []int{1, C, h, w}, dev); err != nil {
			return nil, err
		}
	} else if x.Rank() != 4 || x.Dim(1) != C || x.Dim(2) != h || x.Dim(3) != w {
		return nil, fmt.Errorf("fitdit: latents %v, want (1, %d, %d, %d)", x.Shape(), C, h, w)
	} else if x, err = x.To(dev); err != nil {
		return nil, err
	}
	sigmas := p.Scheduler.SigmasDefault(o.Steps)
	r.Sigmas = sigmas
	gs, err := scalar(o.Guidance)
	if err != nil {
		return nil, err
	}
	for i := range o.Steps {
		t := sigmas[i] * float32(p.Scheduler.NumTrainTimesteps)
		in := x
		if cfgOn {
			if in, err = cat(x, x); err != nil {
				return nil, err
			}
		}
		if in, err = ops.Concat([]*tensor.Tensor{in, cond}, 1); err != nil {
			return nil, err
		}
		tsi := make([]float32, B)
		for b := range tsi {
			tsi[b] = t
		}
		v, err := p.Vton.Forward(in, pool, tsi, pose, r.GarmentKV)
		if err != nil {
			return nil, fmt.Errorf("fitdit step %d: %w", i, err)
		}
		if cfgOn {
			un, err := v.Narrow(0, 0, 1)
			if err != nil {
				return nil, err
			}
			tx, err := v.Narrow(0, 1, 1)
			if err != nil {
				return nil, err
			}
			d, err := ops.Sub(tx, un)
			if err != nil {
				return nil, err
			}
			if d, err = ops.Mul(d, gs); err != nil {
				return nil, err
			}
			if v, err = ops.Add(un, d); err != nil {
				return nil, err
			}
		}
		if i == 0 && o.OnEps != nil {
			o.OnEps(v)
		}
		dt, err := scalar(sigmas[i+1] - sigmas[i])
		if err != nil {
			return nil, err
		}
		if v, err = ops.Mul(v, dt); err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, v); err != nil {
			return nil, err
		}
		if o.OnStep != nil {
			o.OnStep(i, o.Steps)
		}
	}
	r.Latents = x
	// 6. Decode.
	sc, err := scalar(p.VAE.ScalingFactor)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Div(x, sc); err != nil {
		return nil, err
	}
	sh, err := scalar(p.VAE.ShiftFactor)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, sh); err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decoder.Decode, x, p.vaeScale, nil)
	if err != nil {
		return nil, err
	}
	if img, err = img.To(device.CPU()); err != nil {
		return nil, err
	}
	if img, err = ops.Affine(img, 0.5, 0.5); err != nil {
		return nil, err
	}
	if r.Image, err = ops.Clamp(img, 0, 1); err != nil {
		return nil, err
	}
	return r, nil
}
