package diffusion

import (
	"fmt"
	"image"
	"math"
	"path/filepath"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
)

// TripoSplat's files in VAST-AI/TripoSplat (the ckpts/ folder of its README).
const (
	TripoSplatFlowFile     = "diffusion_models/triposplat_fp16.safetensors"
	TripoSplatDecoderFile  = "vae/triposplat_vae_decoder_fp16.safetensors"
	TripoSplatDINOv3File   = "clip_vision/dino_v3_vit_h.safetensors"
	TripoSplatVAEFile      = "vae/flux2-vae.safetensors"
	TripoSplatBiRefNetFile = "background_removal/birefnet.safetensors"
)

// TripoSplatPipeline is VAST-AI/TripoSplat (TripoSplatPipeline in upstream's
// triposplat.py): the image (cut out by BiRefNet unless it has alpha,
// cropped to its object with a 1.2 margin, composited on black at 1024²)
// is encoded by DINOv3 ViT-H+ and the FLUX.2 VAE, the flow model samples
// the object latent (20 Euler steps, guidance 3, shift 3), the octree
// decoder places one anchor per 32 Gaussians and the Gaussian decoder
// emits them. Its networks and stages are Idol's (IdolPipeline), so it
// wraps one.
type TripoSplatPipeline struct {
	*IdolPipeline
}

// TripoSplatLoadOptions adjust LoadTripoSplatPipeline.
type TripoSplatLoadOptions struct {
	Storage16 bool // 16-bit weights: FP16 flow model / decoders / BiRefNet, BF16 DINOv3 (as released)
	// BiRefNet loads background removal (downloading it if needed); without
	// it only images with a transparent background are accepted.
	BiRefNet bool
}

// LoadTripoSplatPipeline loads TripoSplat from a Hub repo (VAST-AI/TripoSplat)
// or a folder with its layout onto dev.
func LoadTripoSplatPipeline(repo string, dev device.Device, o TripoSplatLoadOptions) (*TripoSplatPipeline, error) {
	dir, err := fetchFiles(repo, TripoSplatFlowFile, TripoSplatDecoderFile, TripoSplatDINOv3File, TripoSplatVAEFile)
	if err != nil {
		return nil, err
	}
	in := func(f string) string { return filepath.Join(dir, filepath.FromSlash(f)) }
	// The flow model and decoders ship in FP16 and run in FP16 upstream:
	// their 16-bit weights compute at 16 bits where that is faster (CUDA
	// tensor cores), as Idol's.
	mixed := func(f func() error) error {
		if o.Storage16 {
			return nn.WithWeightStorage16Mixed(dtype.F16, f)
		}
		return f()
	}
	p := &IdolPipeline{Dev: dev}
	cfg := models.TripoSplatConfig()
	if err := mixed(func() (err error) {
		p.Model, err = models.LoadTripoSplat(in(TripoSplatFlowFile), in(TripoSplatDecoderFile), cfg, dev)
		return
	}); err != nil {
		return nil, err
	}
	// DINOv3 ships in BF16: kept exactly as BF16 storage with F32 compute
	// (its attention on FP16 tensor cores on CUDA, as Idol's).
	exact := func(f func() error) error {
		if o.Storage16 {
			return nn.WithWeightStorage16(dtype.BF16, f)
		}
		return f()
	}
	if err := exact(func() (err error) {
		p.DINO, err = models.LoadDINOv3Files([]string{in(TripoSplatDINOv3File)}, models.TripoSplatDINOv3, dev)
		return
	}); err != nil {
		return nil, fmt.Errorf("triposplat: DINOv3: %w", err)
	}
	p.DINO.Attn16 = o.Storage16
	if p.VAE, err = models.LoadFluxVAEEncoderFile(in(TripoSplatVAEFile), models.Flux2VAEConfig, models.TripoSplatVAEBNEps, dev); err != nil {
		return nil, fmt.Errorf("triposplat: FLUX.2 VAE: %w", err)
	}
	if p.VAE.BNMean == nil {
		return nil, fmt.Errorf("triposplat: %s has no latent batch-norm statistics", TripoSplatVAEFile)
	}
	if o.BiRefNet {
		bdir, err := fetchFiles(repo, TripoSplatBiRefNetFile)
		if err != nil {
			return nil, err
		}
		bpath := filepath.Join(bdir, filepath.FromSlash(TripoSplatBiRefNetFile))
		if err := mixed(func() (err error) { p.BiRefNet, err = models.LoadBiRefNet(bpath, dev); return }); err != nil {
			return nil, err
		}
	}
	return &TripoSplatPipeline{p}, nil
}

// TripoSplatOptions control one generation (TripoSplatPipeline.run).
type TripoSplatOptions struct {
	Image image.Image // an object with its background removed (alpha), or any photo (BiRefNet cuts it out)
	Seed  uint64      // Light's own generator: not upstream's torch streams
	Steps int         // default 20
	// Guidance is the classifier-free guidance scale in diffusers' sense
	// (v = s·cond − (s − 1)·uncond): default 3; 0 < s ≤ 1 disables it.
	Guidance     float64
	Shift        float64 // time shift, default 3
	NumGaussians int     // 32768 .. 262144, default 262144, rounded to the nearest multiple of 32
	Step         func(i, n int)
}

// Generate runs TripoSplat on one image. The Gaussians are in the z-up
// object frame; write them with splat.WriteTripoSplatPLY (or
// splat.WriteSplat) as upstream's save_ply / save_splat.
func (p *TripoSplatPipeline) Generate(o TripoSplatOptions) (*IdolResult, error) {
	n, err := TripoSplatGaussianCount(o.NumGaussians)
	if err != nil {
		return nil, err
	}
	if o.Steps == 0 {
		o.Steps = 20
	}
	if o.Shift == 0 {
		o.Shift = 3
	}
	cfg := 2.0 // guidance 3
	switch {
	case o.Guidance > 1:
		cfg = o.Guidance - 1
	case o.Guidance != 0:
		cfg = -1 // IdolOptions: negative disables
	}
	return p.IdolPipeline.Generate(IdolOptions{Image: o.Image, Mode: "synthetic", Seed: o.Seed, Steps: o.Steps,
		CFG: cfg, Shift: o.Shift, NumGaussians: n, Step: o.Step})
}

// TripoSplatGaussianCount is upstream's _validate_num_gaussians: 0 means
// 262144; counts outside [32768, 262144] are refused, others rounded to the
// nearest multiple of 32 (half to even, as Python's round).
func TripoSplatGaussianCount(n int) (int, error) {
	if n == 0 {
		return 262144, nil
	}
	if n < 32768 || n > 262144 {
		return 0, fmt.Errorf("triposplat: num_gaussians must be in [32768, 262144], got %d", n)
	}
	return int(math.RoundToEven(float64(n)/32)) * 32, nil
}
