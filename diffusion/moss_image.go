package diffusion

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// MOSSImageClass is the model_index.json class of MOSS-Image.
const MOSSImageClass = "MOSSImagePipeline"

// MOSSImage is the MOSS-Image pipeline (OpenMOSS-Team/MOSS-Image-SFT and
// -Base, Apache 2.0; the release's pipeline_moss_image.py): the prompt in
// Qwen3.5-9B's chat template (thinking on, no system turn), its last hidden
// states (after the final norm) conditioning a 5B flow-matching DiT over
// one sequence of image then text tokens; Euler steps on a shifted schedule
// snapped to the training grid; classifier-free guidance against the empty
// prompt run with block 22 skipped; the FLUX.2 VAE (its small decoder) with
// its batch-norm statistics. The noise is torch's CPU randn for the seed,
// so a seed gives the release's image.
type MOSSImage struct {
	TextEncoder *models.Qwen35
	Tok         tokenizer.Tokenizer
	Transformer *models.MOSSImageTransformer
	VAE         *models.FluxVAE
	Dev         device.Device
	// Notes, when set, gets "reusing prompt embeddings".
	Notes io.Writer

	encDev        device.Device
	dir           string
	opts          MOSSImageLoadOptions
	shift         float64 // scheduler shift (5)
	trainingShift float64 // the training grid's shift (1)
	trainSteps    int     // num_train_timesteps (1000)
	memo          map[string]mossMemo
	teach         *teacherForcing // tests: cond["pos"], cond["neg"] (the text encoder's states)
}

type mossMemo struct {
	states *tensor.Tensor
	ids    []int64
}

// MOSSImageLoadOptions adjust LoadMOSSImage.
type MOSSImageLoadOptions struct {
	TokenizerJSON string // overrides <repo>/tokenizer/tokenizer.json
	// Storage16 keeps the text encoder's and transformer's weights in BF16;
	// the transformer's matmuls then run at BF16 on CUDA, as the release
	// runs it.
	Storage16     bool
	EncoderDevice device.Device // runs the text encoder elsewhere (nil: dev)
	// Sequential loads the text encoder, then the transformer, for each
	// image and frees each after use (peak memory: the larger, 17 GB at
	// BF16, not both).
	Sequential bool
	// Components overrides a component folder by its model_index name.
	Components map[string]string
}

func (p *MOSSImage) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// IsMOSSImage reports whether repo names a MOSS-Image release.
func IsMOSSImage(repo string) bool {
	return strings.Contains(strings.ToLower(repo), "moss-image")
}

// LoadMOSSImage loads a MOSSImagePipeline folder (or Hub repo) onto dev at
// F32 (Storage16: BF16 weights).
func LoadMOSSImage(repo string, dev device.Device, o MOSSImageLoadOptions) (*MOSSImage, error) {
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
	if idx.Class != MOSSImageClass {
		return nil, fmt.Errorf("moss-image: %s is a %s, not a %s", repo, idx.Class, MOSSImageClass)
	}
	p := &MOSSImage{Dev: dev, encDev: dev, dir: dir, opts: o, shift: 5, trainingShift: 1, trainSteps: 1000, memo: map[string]mossMemo{}}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = filepath.Join(p.sub("tokenizer"), "tokenizer.json")
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("moss-image tokenizer: %w", err)
	}
	if raw, err = os.ReadFile(filepath.Join(p.sub("scheduler"), "scheduler_config.json")); err != nil {
		return nil, err
	}
	var sc struct {
		Class         string   `json:"_class_name"`
		Shift         *float64 `json:"shift"`
		TrainingShift *float64 `json:"training_shift"`
		Train         int      `json:"num_train_timesteps"`
	}
	if err := json.Unmarshal(raw, &sc); err != nil {
		return nil, fmt.Errorf("moss-image scheduler: %w", err)
	}
	if sc.Class != "" && sc.Class != "MOSSImageScheduler" {
		return nil, fmt.Errorf("moss-image: scheduler %s, want MOSSImageScheduler", sc.Class)
	}
	if sc.Shift != nil {
		p.shift = *sc.Shift
	}
	if sc.TrainingShift != nil {
		p.trainingShift = *sc.TrainingShift
	}
	if sc.Train > 0 {
		p.trainSteps = sc.Train
	}
	if p.shift <= 0 || p.trainingShift <= 0 || p.trainSteps < 2 {
		return nil, fmt.Errorf("moss-image scheduler: shift %g, training shift %g, %d training steps", p.shift, p.trainingShift, p.trainSteps)
	}
	if p.VAE, err = models.LoadFluxVAE(p.sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("moss-image vae: %w", err)
	}
	if p.VAE.BNMean == nil {
		return nil, fmt.Errorf("moss-image vae: no batch-norm statistics (not an AutoencoderKLFlux2)")
	}
	if !o.Sequential {
		if err := p.loadEncoder(); err != nil {
			return nil, err
		}
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
	}
	return p, nil
}

func (p *MOSSImage) load16(f func() error) error {
	if p.opts.Storage16 {
		return nn.WithWeightStorage16(dtype.BF16, f)
	}
	return f()
}

func (p *MOSSImage) loadEncoder() error {
	err := p.load16(func() (err error) {
		p.TextEncoder, err = models.LoadQwen35FromHF(p.sub("text_encoder"), p.encDev, dtype.F32)
		return
	})
	if err != nil {
		return fmt.Errorf("moss-image text_encoder: %w", err)
	}
	return nil
}

// loadTransformer loads the transformer; with Storage16 its matmuls run at
// BF16 on CUDA (F32 accumulation, F32 elsewhere), as the release runs it.
func (p *MOSSImage) loadTransformer() error {
	load := func() (err error) {
		p.Transformer, err = models.LoadMOSSImageTransformer(p.sub("transformer"), p.Dev)
		return
	}
	var err error
	if p.opts.Storage16 {
		err = nn.WithWeightStorage16Mixed(dtype.BF16, load)
	} else {
		err = load()
	}
	if err != nil {
		return fmt.Errorf("moss-image transformer: %w", err)
	}
	return nil
}

// MOSSImageTemplate is the chat-template text a prompt is encoded from:
// Qwen3.5's template with one user turn (its content stripped), the
// generation prompt and thinking on.
func MOSSImageTemplate(prompt string) string {
	return "<|im_start|>user\n" + strings.TrimSpace(prompt) + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
}

// mossMaxTokens is the pipeline's max_sequence_length: the template's
// tokens are cut there.
const mossMaxTokens = 4096

// MOSSImageIDs are the template's token ids, at most mossMaxTokens.
func MOSSImageIDs(tok tokenizer.Tokenizer, prompt string) []int64 {
	raw := tok.Encode(MOSSImageTemplate(prompt))
	if len(raw) > mossMaxTokens {
		raw = raw[:mossMaxTokens]
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	return ids
}

// encode returns the prompt's text-encoder states (1, L, 4096) in F32 on
// the pipeline's device, every template token kept.
func (p *MOSSImage) encode(prompt string) (*tensor.Tensor, []int64, error) {
	ids := MOSSImageIDs(p.Tok, prompt)
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	h, err := p.TextEncoder.HiddenFinal(x)
	if err != nil {
		return nil, nil, err
	}
	if h, err = toF32(h); err != nil {
		return nil, nil, err
	}
	if h, err = h.To(p.Dev); err != nil {
		return nil, nil, err
	}
	return h, ids, nil
}

// conditioning returns the states of the prompts (the negative one only
// with guidance): remembered from the last image, else encoded (loading
// and, in turn, freeing the text encoder).
func (p *MOSSImage) conditioning(prompts []string, pt *phaseTimer) ([]mossMemo, error) {
	out := make([]mossMemo, len(prompts))
	if p.teach.forced() {
		for i, name := range []string{"pos", "neg"}[:len(prompts)] {
			s, err := p.teach.need(name)
			if err != nil {
				return nil, err
			}
			out[i] = mossMemo{states: s}
		}
		return out, nil
	}
	todo := false
	for i, s := range prompts {
		m, ok := p.memo[s]
		out[i] = m
		todo = todo || !ok
	}
	if !todo {
		if p.Notes != nil {
			fmt.Fprintln(p.Notes, "reusing prompt embeddings")
		}
		return out, nil
	}
	if p.TextEncoder == nil {
		if err := p.loadEncoder(); err != nil {
			return nil, err
		}
		pt.mark("load encoder", nil)
	}
	fresh := map[string]mossMemo{}
	for i, s := range prompts {
		if m, ok := fresh[s]; ok {
			out[i] = m
			continue
		}
		h, ids, err := p.encode(s)
		if err != nil {
			return nil, err
		}
		out[i] = mossMemo{states: h, ids: ids}
		fresh[s] = out[i]
		pt.mark("encode", h)
	}
	p.memo = fresh // only the last image's prompts stay
	if p.opts.Sequential {
		p.TextEncoder = nil
		releaseMemory()
		pt.mark("free encoder", nil)
	}
	return out, nil
}

// mossLinspace is torch.linspace(start, end, n) in float32: the first half
// from start, the rest back from end. The float32() around products here
// and in mossGrid stop arm64 fusing them into FMAs (torch rounds each op).
func mossLinspace(start, end float32, n int) []float32 {
	out := make([]float32, n)
	if n == 1 {
		out[0] = start
		return out
	}
	step := (end - start) / float32(n-1)
	for i := range n {
		if i < n/2 {
			out[i] = start + float32(step*float32(i))
		} else {
			out[i] = end - float32(step*float32(n-i-1))
		}
	}
	return out
}

// mossGrid is the release's grid(count, shift): count shifted sigmas from 1
// down to the shifted 1 / total, in float32.
func mossGrid(count int, shift float64, total int) []float32 {
	lower := float32(shift / (float64(total) + shift - 1))
	v := mossLinspace(1, lower, count)
	s := float32(shift)
	for i, x := range v {
		v[i] = s * x / (1 + float32((s-1)*x))
	}
	return v
}

// MOSSImageSigmas is MOSSImageScheduler's schedule for steps steps: the
// shifted grid snapped to the nearest sigma of the training grid (ties to
// the lower), repeats dropped, then 0 (len ≤ steps + 1).
func MOSSImageSigmas(steps int, shift, trainingShift float64, total int) []float32 {
	sig := mossGrid(steps, shift, total)
	train := mossGrid(total, trainingShift, total)
	slices.Reverse(train) // ascending
	out := make([]float32, 0, len(sig)+1)
	for _, s := range sig {
		up, _ := slices.BinarySearch(train, s) // searchsorted, left
		up = min(up, total-1)
		lo := max(up-1, 0)
		pick := up
		if abs32(s-train[lo]) <= abs32(train[up]-s) {
			pick = lo
		}
		if v := train[pick]; len(out) == 0 || out[len(out)-1] != v {
			out = append(out, v)
		}
	}
	return append(out, 0)
}

// MOSSImageOptions are one generation's settings; zero values take the
// release's defaults.
type MOSSImageOptions struct {
	Prompt   string
	Negative string // the negative prompt ("": the release's empty one)
	Width    int    // pixels, default 1024; multiples of 16
	Height   int
	Steps    int     // default 50
	Guidance float32 // default 3; 1 or less: no guidance (one forward a step)
	// SkipLayers are the blocks the negative branch skips (nil: the
	// release's 22); NoSkip turns that off.
	SkipLayers []int
	NoSkip     bool
	Seed       uint64
	Latents    *tensor.Tensor // (1, 128, H/16, W/16) initial noise (nil: torch's CPU randn for Seed)
	// OnStep, when set, sees the latents after each step and the guided
	// velocity the step used.
	OnStep func(step int, x, v *tensor.Tensor)
}

// MOSSImageResult is a generated image and what produced it.
type MOSSImageResult struct {
	Image    *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	Latents  *tensor.Tensor // (1, 128, H/16, W/16) after the last step
	States   *tensor.Tensor // the prompt's text-encoder states (1, L, 4096)
	Negative *tensor.Tensor // the negative prompt's, nil without guidance
	IDs      []int64
	Sigmas   []float32
}

// Generate runs text-to-image.
func (p *MOSSImage) Generate(o MOSSImageOptions) (*MOSSImageResult, error) {
	if o.Steps == 0 {
		o.Steps = 50
	}
	if o.Guidance == 0 {
		o.Guidance = 3
	}
	if o.Width == 0 {
		o.Width = 1024
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	if o.Width%16 != 0 || o.Height%16 != 0 || o.Width <= 0 || o.Height <= 0 {
		return nil, fmt.Errorf("moss-image: width and height must be positive multiples of 16")
	}
	if o.Steps < 1 {
		return nil, fmt.Errorf("moss-image: %d steps", o.Steps)
	}
	skip := map[int]bool{}
	if !o.NoSkip {
		layers := o.SkipLayers
		if layers == nil {
			layers = []int{22}
		}
		for _, l := range layers {
			skip[l] = true
		}
	}
	cfg := o.Guidance > 1
	C := len(p.VAE.BNMean) // the transformer's latent channels (4 x the VAE's)
	h, w := o.Height/16, o.Width/16
	x := o.Latents
	var err error
	if x == nil {
		if x, err = tensor.New(models.TorchRandn(o.Seed, C*h*w), []int{1, C, h, w}, p.Dev); err != nil {
			return nil, err
		}
	}
	if x.Rank() != 4 || x.Dim(0) != 1 || x.Dim(1) != C || x.Dim(2) != h || x.Dim(3) != w {
		return nil, fmt.Errorf("moss-image: latents %v, want (1, %d, %d, %d)", x.Shape(), C, h, w)
	}
	if x, err = x.To(p.Dev); err != nil {
		return nil, err
	}
	if x, err = toF32(x); err != nil {
		return nil, err
	}
	pt := newPhaseTimer()
	prompts := []string{o.Prompt}
	if cfg {
		prompts = append(prompts, o.Negative)
	}
	conds, err := p.conditioning(prompts, pt)
	if err != nil {
		return nil, err
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	for l := range skip {
		if l < 0 || l >= len(p.Transformer.Blocks) {
			return nil, fmt.Errorf("moss-image: skip layer %d of %d blocks", l, len(p.Transformer.Blocks))
		}
	}
	res := &MOSSImageResult{States: conds[0].states, IDs: conds[0].ids}
	pos, err := p.Transformer.TextTokens(conds[0].states, h, w)
	if err != nil {
		return nil, err
	}
	var neg *tensor.Tensor
	if cfg {
		res.Negative = conds[1].states
		if neg, err = p.Transformer.TextTokens(conds[1].states, h, w); err != nil {
			return nil, err
		}
	}
	sigmas := MOSSImageSigmas(o.Steps, p.shift, p.trainingShift, p.trainSteps)
	res.Sigmas = sigmas
	scalar := func(v float32) (*tensor.Tensor, error) { return tensor.New([]float32{v}, []int{1}, p.Dev) }
	g, err := scalar(o.Guidance)
	if err != nil {
		return nil, err
	}
	for i := range len(sigmas) - 1 {
		if x, err = p.teach.start(i, x); err != nil {
			return nil, err
		}
		t := float32(sigmas[i] * float32(p.trainSteps))
		endProfile := stepProfile(i, p.Dev)
		v, err := p.Transformer.Forward(x, pos, t, nil)
		if err != nil {
			return nil, fmt.Errorf("moss-image step %d: %w", i, err)
		}
		if cfg {
			u, err := p.Transformer.Forward(x, neg, t, skip)
			if err != nil {
				return nil, fmt.Errorf("moss-image step %d (negative): %w", i, err)
			}
			// uncond + g · (cond − uncond)
			if v, err = ops.Sub(v, u); err != nil {
				return nil, err
			}
			if v, err = ops.Mul(v, g); err != nil {
				return nil, err
			}
			if v, err = ops.Add(v, u); err != nil {
				return nil, err
			}
		}
		dt, err := scalar(sigmas[i+1] - sigmas[i])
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
	res.Latents = x
	if p.opts.Sequential {
		p.Transformer = nil
		releaseMemory()
		pt.mark("free transformer", nil)
	}
	z, err := p.unpack(x)
	if err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decoder.Decode, z, 8, p.offload)
	if err != nil {
		return nil, err
	}
	if img, err = toUnitRange(img); err != nil {
		return nil, err
	}
	pt.mark("vae decode", img)
	res.Image = img
	return res, nil
}

// unpack undoes the batch norm on latents (1, 4·C, h, w), whose channel
// 4c + 2i + j is row i, column j of channel c's 2 x 2 patch, and
// unpatchifies them to (1, C, 2h, 2w).
func (p *MOSSImage) unpack(x *tensor.Tensor) (*tensor.Tensor, error) {
	C4, h, w := x.Dim(1), x.Dim(2), x.Dim(3)
	std, err := tensor.New(p.VAE.BNStd, []int{1, C4, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	mean, err := tensor.New(p.VAE.BNMean, []int{1, C4, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Mul(x, std); err != nil {
		return nil, err
	}
	if x, err = ops.Add(x, mean); err != nil {
		return nil, err
	}
	C := C4 / 4
	if x, err = x.Reshape(C, 2, 2, h, w); err != nil {
		return nil, err
	}
	if x, err = x.Permute(0, 3, 1, 4, 2); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	return x.Reshape(1, C, 2*h, 2*w)
}

// offload frees resident models for the decode.
func (p *MOSSImage) offload() bool {
	if p.TextEncoder == nil && p.Transformer == nil {
		return false
	}
	p.TextEncoder, p.Transformer = nil, nil
	return true
}
