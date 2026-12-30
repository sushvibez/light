package diffusion

import (
	"fmt"
	"image"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"time"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// HunyuanVideo 1.5's super-resolution stage (the release's
// HunyuanVideo_1_5_SR_Pipeline; diffusers has none): the base stage's
// latents are resized (bilinear) to the next resolution's bucket, refined by
// a latent upsampler (upsampler/<version>, F32), noised at strength 0.7 and
// given, with a mask of ones, as a second condition to a step-distilled
// (meanflow) transformer (transformer/<version>: 3C+2 input channels) that
// denoises fresh noise at the high resolution in 6 (720p) or 8 (1080p)
// steps on shift-2 sigmas without guidance; below t = 700 the
// low-resolution condition is dropped (zeroed with its mask). Image to
// video keeps the first frame's latent and SigLIP states, taken again at
// the high resolution. The weights come only in the release's layout
// (tencent/HunyuanVideo-1.5).

// HunyuanVideo15SRRepo is the Hub repo of the super-resolution weights.
const HunyuanVideo15SRRepo = "tencent/HunyuanVideo-1.5"

// hv15SRConfigs is the release's SR_PIPELINE_CONFIGS (guidance 1).
var hv15SRConfigs = map[string]struct {
	base, res string
	steps     int
	shift     float64
}{
	"720p_sr_distilled":  {"480p", "720p", 6, 2},
	"1080p_sr_distilled": {"720p", "1080p", 8, 2},
}

// hv15SRStrength is the noise strength of the low-resolution condition.
const hv15SRStrength = 0.7

// HunyuanVideo15SRVersion is the super-resolution stage the release pairs
// with a base stage of a bucket size (640, the 480p models:
// 720p_sr_distilled; 960, the 720p ones: 1080p_sr_distilled), "" for
// others.
func HunyuanVideo15SRVersion(targetSize int) string {
	for v, c := range hv15SRConfigs {
		if models.HunyuanVideo15TargetSize(c.base) == targetSize {
			return v
		}
	}
	return ""
}

// HunyuanVideo15SR is a super-resolution stage's weights (loaded in
// SuperResolve).
type HunyuanVideo15SR struct {
	Version                      string // 720p_sr_distilled or 1080p_sr_distilled
	TransformerDir, UpsamplerDir string
	Cfg                          models.HunyuanVideo15Config
	BaseSize, Size               int // the low and high resolutions' bucket sizes
	Steps                        int
	Shift                        float64
	// Keep holds the loaded transformer and upsampler between runs
	// (default: loaded for each run and freed after it).
	Keep bool
	tr   *models.HunyuanVideo15Transformer
	up   *models.HunyuanVideo15Upsampler
}

// LoadHunyuanVideo15SR finds a super-resolution stage in src: a folder in
// the release's layout (transformer/<version>, upsampler/<version>) or a
// Hub repo of it (HunyuanVideo15SRRepo), whose four files of the version
// are downloaded (progress may be nil).
func LoadHunyuanVideo15SR(src, version string, progress DownloadProgress) (*HunyuanVideo15SR, error) {
	c, ok := hv15SRConfigs[version]
	if !ok {
		return nil, fmt.Errorf("hunyuanvideo15: super-resolution version %q (720p_sr_distilled, 1080p_sr_distilled)", version)
	}
	sr := &HunyuanVideo15SR{Version: version, Steps: c.steps, Shift: c.shift,
		BaseSize: models.HunyuanVideo15TargetSize(c.base), Size: models.HunyuanVideo15TargetSize(c.res)}
	if st, err := os.Stat(src); err == nil && st.IsDir() {
		sr.TransformerDir, sr.UpsamplerDir = filepath.Join(src, "transformer", version), filepath.Join(src, "upsampler", version)
	} else {
		dirs := map[string]string{}
		for _, comp := range []string{"transformer", "upsampler"} {
			for _, f := range []string{"config.json", "diffusion_pytorch_model.safetensors"} {
				name := comp + "/" + version + "/" + f
				var path string
				var derr error
				for attempt := range 4 {
					if attempt > 0 {
						time.Sleep(time.Duration(attempt) * 2 * time.Second)
					}
					var p hub.Progress
					if progress != nil {
						p = func(done, total int64) { progress(name, done, total) }
					}
					if path, derr = hub.DownloadWithProgress(src, "main", name, p); derr == nil {
						break
					}
				}
				if derr != nil {
					return nil, fmt.Errorf("hunyuanvideo15: %s/%s: %w", src, name, derr)
				}
				dirs[comp] = filepath.Dir(path)
			}
		}
		sr.TransformerDir, sr.UpsamplerDir = dirs["transformer"], dirs["upsampler"]
	}
	var err error
	if sr.Cfg, err = models.ReadHunyuanVideo15Config(sr.TransformerDir); err != nil {
		return nil, fmt.Errorf("hunyuanvideo15 %s transformer: %w", version, err)
	}
	if C := sr.Cfg.OutChannels; sr.Cfg.InChannels != 3*C+2 || !sr.Cfg.UseMeanflow {
		return nil, fmt.Errorf("hunyuanvideo15 %s: a transformer of %d input channels (meanflow %v), want %d with meanflow",
			version, sr.Cfg.InChannels, sr.Cfg.UseMeanflow, 3*C+2)
	}
	return sr, nil
}

// HunyuanVideo15SRSize is the release's BucketMap: the bucket of size
// whose width / height ratio is closest to W x H's (the first of equals),
// as (width, height).
func HunyuanVideo15SRSize(W, H, size int) (int, int) {
	r := float64(W) / float64(H)
	best, bestD := [2]int{W, H}, math.Inf(1)
	for _, b := range HunyuanVideo15Buckets(size) {
		if d := math.Abs(float64(b[0])/float64(b[1]) - r); d < bestD {
			best, bestD = b, d
		}
	}
	return best[0], best[1]
}

// hv15Bilinear resizes planes of h x w to H x W as torch's bilinear
// interpolate with align_corners=False (F32).
func hv15Bilinear(src []float32, planes, h, w, H, W int) []float32 {
	type tap struct {
		i0, i1 int
		l0, l1 float32
	}
	taps := func(in, out int) []tap {
		s := float32(in) / float32(out)
		t := make([]tap, out)
		for d := range out {
			x := s*(float32(d)+0.5) - 0.5
			if x < 0 {
				x = 0
			}
			i0 := int(x)
			i1 := i0
			if i0 < in-1 {
				i1++
			}
			l1 := x - float32(i0)
			t[d] = tap{i0, i1, 1 - l1, l1}
		}
		return t
	}
	ty, tx := taps(h, H), taps(w, W)
	out := make([]float32, planes*H*W)
	for p := range planes {
		s, o := src[p*h*w:(p+1)*h*w], out[p*H*W:(p+1)*H*W]
		for y, a := range ty {
			r0, r1 := s[a.i0*w:(a.i0+1)*w], s[a.i1*w:(a.i1+1)*w]
			for x, b := range tx {
				o[y*W+x] = a.l0*(b.l0*r0[b.i0]+b.l1*r0[b.i1]) + a.l1*(b.l0*r1[b.i0]+b.l1*r1[b.i1])
			}
		}
	}
	return out
}

// HunyuanVideo15SROptions are a super-resolution run's settings.
type HunyuanVideo15SROptions struct {
	Steps int   // default the version's (6 or 8)
	Seed  int64 // the noise, then the condition's noise
	// Width and Height override the high-resolution size (pixels).
	Width, Height int
	// Image is the first frame (image to video), encoded again at the high
	// resolution; ImageLatent (1, C, 1, H/16, W/16, scaled) and ImageStates
	// (SigLIP) give that conditioning directly.
	Image       image.Image
	ImageLatent []float32
	ImageStates *tensor.Tensor
	// Noise and LQNoise override the initial latents and the condition's
	// noise (1, C, T, H/16, W/16) (reference checks).
	Noise, LQNoise []float32
	// OnUpsampled sees the upsampler's output; OnStep each step's latents
	// (changes to them are kept: teacher forcing).
	OnUpsampled func(lq []float32)
	OnStep      func(i int, latents []float32)
}

// SuperResolve runs super-resolution stage sr on base latents lq (1, C, T,
// h, w) with the prompt states of e (e.Text, e.Text2): the high-resolution
// latents (1, C, T, H/16, W/16) and the size W x H.
func (p *HunyuanVideo15) SuperResolve(sr *HunyuanVideo15SR, lq []float32, T, h, w int, e *HunyuanVideo15Embeds, o HunyuanVideo15SROptions) ([]float32, int, int, error) {
	C := sr.Cfg.OutChannels
	if len(lq) != C*T*h*w {
		return nil, 0, 0, fmt.Errorf("hunyuanvideo15 SR: base latents of %d values, want %d", len(lq), C*T*h*w)
	}
	if o.Steps == 0 {
		o.Steps = sr.Steps
	}
	W, H := o.Width, o.Height
	if W == 0 || H == 0 {
		W, H = HunyuanVideo15SRSize(16*w, 16*h, sr.Size)
	}
	if W%16 != 0 || H%16 != 0 {
		return nil, 0, 0, fmt.Errorf("hunyuanvideo15 SR: size %dx%d (multiples of 16)", W, H)
	}
	hh, ww := H/16, W/16
	hw := hh * ww
	n := C * T * hw
	rng := rand.New(rand.NewSource(o.Seed))
	noise, lqNoise := o.Noise, o.LQNoise
	if noise == nil {
		noise = randnF32(rng, n)
	}
	if lqNoise == nil {
		lqNoise = randnF32(rng, n)
	}
	if len(noise) != n || len(lqNoise) != n {
		return nil, 0, 0, fmt.Errorf("hunyuanvideo15 SR: noise of %d / %d values, want %d", len(noise), len(lqNoise), n)
	}

	// The first frame's conditioning at the high resolution.
	imgLatent, imgStates := o.ImageLatent, o.ImageStates
	if o.Image != nil && imgLatent == nil {
		ie := &HunyuanVideo15Embeds{}
		if err := p.encodeImage(ie, hv15CoverCrop(o.Image, W, H), W, H); err != nil {
			return nil, 0, 0, err
		}
		imgLatent, imgStates = ie.ImageLatent, ie.Image
	}
	if imgLatent != nil && len(imgLatent) != C*hw {
		return nil, 0, 0, fmt.Errorf("hunyuanvideo15 SR: image latent of %d values, want %d", len(imgLatent), C*hw)
	}

	// The low-resolution condition: resized, upsampled, noised.
	up := hv15Bilinear(lq, C*T, h, w, hh, ww)
	ups := sr.up
	if ups == nil {
		var err error
		if ups, err = models.LoadHunyuanVideo15Upsampler(sr.UpsamplerDir, p.Dev); err != nil {
			return nil, 0, 0, fmt.Errorf("hunyuanvideo15 %s upsampler: %w", sr.Version, err)
		}
		if sr.Keep {
			sr.up = ups
		}
	}
	ut, err := tensor.New(up, []int{1, C, T, hh, ww}, p.Dev)
	if err != nil {
		return nil, 0, 0, err
	}
	if ut, err = ups.Forward(ut); err != nil {
		return nil, 0, 0, fmt.Errorf("hunyuanvideo15 %s upsampler: %w", sr.Version, err)
	}
	if up, err = host(ut); err != nil {
		return nil, 0, 0, err
	}
	ups, ut = nil, nil
	releaseMemory()
	if o.OnUpsampled != nil {
		o.OnUpsampled(up)
	}
	s := float32(hv15SRStrength)
	cond := make([]float32, (2*C+2)*T*hw) // image latent (C), mask, noised condition (C), ones
	if imgLatent != nil {
		for c := range C {
			copy(cond[c*T*hw:c*T*hw+hw], imgLatent[c*hw:(c+1)*hw])
		}
		for i := range hw {
			cond[C*T*hw+i] = 1
		}
	}
	lqc := cond[(C+1)*T*hw:]
	for i := range n {
		lqc[i] = (1-s)*up[i] + s*lqNoise[i]
	}
	for i := range T * hw {
		lqc[n+i] = 1
	}
	zero := append([]float32(nil), cond...)
	clear(zero[(C+1)*T*hw:])

	// Sampling: linspace(1, 0) shifted, meanflow Euler.
	sig := make([]float32, o.Steps+1)
	sh := float32(sr.Shift)
	for i := range o.Steps {
		v := float32(1 - float64(i)/float64(o.Steps))
		sig[i] = sh * v / (1 + (sh-1)*v)
	}
	tr := sr.tr
	if tr == nil {
		if err := store16(p.opts.Storage16, true, func() (err error) {
			tr, err = models.LoadHunyuanVideo15Transformer(sr.TransformerDir, p.Dev)
			return
		}); err != nil {
			return nil, 0, 0, fmt.Errorf("hunyuanvideo15 %s transformer: %w", sr.Version, err)
		}
		if sr.Keep {
			sr.tr = tr
		}
	}
	x := append([]float32(nil), noise...)
	in := make([]float32, (3*C+2)*T*hw)
	for i := range o.Steps {
		t := sig[i] * 1000
		var r float32
		if i+1 < o.Steps {
			r = sig[i+1] * 1000
		}
		copy(in, x)
		if float64(t) < 1000*hv15SRStrength {
			copy(in[n:], zero)
		} else {
			copy(in[n:], cond)
		}
		xt, err := tensor.New(in, []int{1, 3*C + 2, T, hh, ww}, p.Dev)
		if err != nil {
			return nil, 0, 0, err
		}
		out, err := tr.Forward(xt, &models.HunyuanVideo15Inputs{Text: e.Text, Text2: e.Text2, Image: imgStates, T: t, R: r})
		if err != nil {
			return nil, 0, 0, fmt.Errorf("hunyuanvideo15 %s step %d: %w", sr.Version, i, err)
		}
		v, err := host(out)
		if err != nil {
			return nil, 0, 0, err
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
	return x, W, H, nil
}
