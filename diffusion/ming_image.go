package diffusion

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// MingImageClass names the Ming-Image pipeline. The checkpoints have no
// model_index.json; this is Light's name for them.
const MingImageClass = "MingImagePipeline"

// MingImage is inclusionAI's Ming-Image-0.2-Design, text to image: a 256-expert
// language model reads the prompt followed by 256 learnable tokens; three of
// its hidden states of the prompt are projected to the transformer's width,
// the last one of the learnable tokens goes through a small bidirectional
// connector; Z-Image's transformer denoises with both as its caption, over a
// fixed time shift; the first Qwen-Image VAE, here with four channels, decodes
// to RGBA.
//
// Each model is loaded when it runs; with Sequential it is freed after.
type MingImage struct {
	Dev         device.Device
	Tok         tokenizer.Tokenizer
	Encoder     *models.MingEncoder
	Connector   *models.Llama
	Projector   *models.MingProjector
	Transformer *models.ZImageTransformer
	VAE         *models.QwenImageVAE
	Scheduler   *FlowMatchEuler

	dir       string
	encDev    device.Device
	opts      MingImageLoadOptions
	proj      models.MingProjectorConfig
	enc       models.MingEncoderConfig
	vaeScale  float64
	vaeShift  float64
	exactSize bool // tests: no size buckets, so that a tiny model runs at a tiny size
	streamed  bool
	promptMemo
	direct     *tensor.Tensor   // the remembered prompt's second condition
	teach      *teacherForcing  // tests: cond["cond"] and cond["direct"]
	states     []*tensor.Tensor // tests: the prompt's selected hidden states, kept when keepStates
	keepStates bool
	encoderF32 bool // tests: the language model at F32 whatever Storage16 says
}

// MingImageLoadOptions adjust LoadMingImage.
type MingImageLoadOptions struct {
	// Storage16 keeps the linears at BF16 (BF16 compute on CUDA, as the
	// release runs).
	Storage16 bool
	// EncoderDevice runs the language model and the connector elsewhere
	// (nil: dev).
	EncoderDevice device.Device
	// ResidentEncoder keeps the language model's layers and experts on its
	// device once read. Otherwise each comes from the mapped checkpoint as it
	// runs. FitDevice, on CUDA, sets it when they fit.
	ResidentEncoder, FitDevice bool
	Sequential                 bool // free each model after its phase
	KeepFP8                    bool // FP8 weights (light convert) stay at 8 bits
	// Components replaces the "transformer" and "text_encoder" (mllm)
	// folders; the repo's weights for them are not downloaded.
	Components map[string]string
	// Notes, when set, hears how the encoder was placed.
	Notes func(string)
}

// MingImageOptions control one image.
type MingImageOptions struct {
	Prompt string // plain text or a JSON layout, which the model reads as text
	// Width, Height default to 2048 x 2048. The image is generated at the
	// nearest of the model's own sizes (MingImageSize) and resized.
	Width, Height int
	Steps         int // default 12
	// Guidance above 1 adds a pass on zeroed conditions per step: v = cond +
	// g·(cond - uncond). The default is off, as the model is distilled.
	Guidance float32
	Seed     uint64
	Latents  *tensor.Tensor // (1, C, H/8, W/8) of the generated size, to match a reference run
	// OnStep, when set, sees the latents after each step.
	OnStep func(step int, x, v *tensor.Tensor)
}

// MingImageResult is a generated image and what produced it.
type MingImageResult struct {
	Image   *tensor.Tensor // (1, 4, H, W) in [0, 1], RGBA, on the CPU
	Decoded *tensor.Tensor // the VAE's output in [0, 1] before rounding and the resize
	Latents *tensor.Tensor // (1, C, h, w)
	Cond    *tensor.Tensor // (learnable tokens, cap_feat_dim)
	Direct  *tensor.Tensor // (prompt tokens, dim)
	IDs     []int64
	Sigmas  []float32
}

// mingFolders are the component folders read of a checkpoint.
var mingFolders = []string{"mllm", "connector", "mlp", "transformer", "vae", "scheduler"}

// IsMingImage reports whether repo, a folder or Hub repo without a
// model_index.json, is a Ming-Image checkpoint. It reads (fetches) two
// config files.
func IsMingImage(repo string) bool {
	read := func(rel string, v any) bool {
		p, err := repoFile(repo, rel)
		if err != nil {
			return false
		}
		b, err := os.ReadFile(p)
		return err == nil && json.Unmarshal(b, v) == nil
	}
	var t struct {
		Class   string `json:"_class_name"`
		Padding string `json:"alignment_padding_mode"`
	}
	var l struct {
		ModelType string `json:"model_type"`
	}
	return read("transformer/config.json", &t) && t.Class == "DiffusionTransformer" && t.Padding != "" &&
		read("mllm/config.json", &l) && l.ModelType == models.MingEncoderModelType
}

func (p *MingImage) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, convert.ComponentFolder(p.dir, s))
}

// mingImageFiles returns the checkpoint's folder, fetching the component
// folders without the weights of those in comp.
func mingImageFiles(repo string, progress DownloadProgress, comp map[string]string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	dir := ""
	for _, f := range files {
		folder, name, sub := strings.Cut(f.Name, "/")
		if !sub || !slices.Contains(mingFolders, folder) {
			continue
		}
		c := folder
		if folder == "mllm" {
			c = convert.TextEncoder
		}
		if comp[c] != "" && strings.HasSuffix(name, ".safetensors") {
			continue
		}
		var pr hub.Progress
		if progress != nil {
			pr = func(done, total int64) { progress(f.Name, done, total) }
		}
		var path string
		for attempt := range 4 { // large files over flaky connections: resume
			if attempt > 0 {
				time.Sleep(time.Duration(attempt) * 2 * time.Second)
			}
			if path, err = hub.DownloadWithProgress(repo, "main", f.Name, pr); err == nil {
				break
			}
		}
		if err != nil {
			return "", fmt.Errorf("ming-image: %s/%s: %w", repo, f.Name, err)
		}
		dir = filepath.Dir(filepath.Dir(path))
	}
	if dir == "" {
		return "", fmt.Errorf("ming-image: %s has no component folders", repo)
	}
	return dir, nil
}

// LoadMingImage opens a Ming-Image repo or folder. The weights load in
// Generate.
func LoadMingImage(repo string, dev device.Device, o MingImageLoadOptions) (*MingImage, error) {
	for c := range o.Components {
		if c != convert.Transformer && c != convert.TextEncoder {
			return nil, fmt.Errorf("ming-image: no separate %s", c)
		}
	}
	p := &MingImage{Dev: dev, encDev: dev, opts: o}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	// A wrong replacement or an unsupported checkpoint shows before its
	// weights are fetched.
	check := func(dir string) error {
		c, err := models.ReadZImageConfig(dir)
		if err == nil && c.Padding != "zero_masked" {
			err = fmt.Errorf("alignment padding %q is another model's (Z-Image, layer decomposition)", c.Padding)
		}
		if err != nil {
			return fmt.Errorf("ming-image transformer: %w", err)
		}
		return nil
	}
	if d := o.Components[convert.TextEncoder]; d != "" {
		if _, err := models.ReadMingEncoderConfig(d); err != nil {
			return nil, fmt.Errorf("ming-image text encoder: %w", err)
		}
	}
	if d := o.Components[convert.Transformer]; d != "" {
		if err := check(d); err != nil {
			return nil, err
		}
	}
	if f, err := repoFile(repo, "transformer/config.json"); err != nil {
		return nil, err
	} else if err := check(filepath.Dir(f)); err != nil {
		return nil, err
	}
	var err error
	if p.dir, err = mingImageFiles(repo, nil, o.Components); err != nil {
		return nil, err
	}
	if p.enc, err = models.ReadMingEncoderConfig(p.sub(convert.TextEncoder)); err != nil {
		return nil, fmt.Errorf("ming-image text encoder: %w", err)
	}
	if p.proj, err = models.ReadMingProjectorConfig(p.sub("mlp")); err != nil {
		return nil, fmt.Errorf("ming-image: %w", err)
	}
	if p.Scheduler, err = LoadFlowMatchEuler(p.sub("scheduler")); err != nil {
		return nil, err
	}
	// The reference sets use_dynamic_shifting where the scheduler does not
	// look: the fixed shift applies.
	p.Scheduler.UseDynamicShifting = false
	var v struct {
		Scale float64 `json:"scaling_factor"`
		Shift float64 `json:"shift_factor"`
	}
	raw, err := os.ReadFile(filepath.Join(p.sub("vae"), "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(raw, &v); err != nil || v.Scale == 0 {
		return nil, fmt.Errorf("ming-image vae: no scaling_factor in its config.json (%v)", err)
	}
	p.vaeScale, p.vaeShift = v.Scale, v.Shift
	if p.Tok, err = tokenizer.Load(filepath.Join(p.dir, "mllm", "tokenizer.json")); err != nil {
		return nil, fmt.Errorf("ming-image tokenizer: %w", err)
	}
	return p, nil
}

func (p *MingImage) note(format string, args ...any) {
	if p.opts.Notes != nil {
		p.opts.Notes(fmt.Sprintf(format, args...))
	}
}

// DefaultSteps is the step count Generate uses for Steps 0.
func (p *MingImage) DefaultSteps() int { return mingSteps }

const mingSteps = 12

// EncoderStreamed reports whether the last language model loaded was read
// from its files as it ran.
func (p *MingImage) EncoderStreamed() bool { return p.streamed }

// mingEncoderWork is the room left beside a resident language model for
// activations.
const mingEncoderWork = 2 << 30

func (p *MingImage) loadEncoder() error {
	dir := p.sub(convert.TextEncoder)
	resident := p.opts.ResidentEncoder
	if p.opts.FitDevice && !resident && device.IsCUDA(p.encDev) {
		var n int64
		if err := eachTensor(dir, func(name, dt string, elems int64, rank int) {
			if strings.HasPrefix(name, "model.model.layers.") {
				n += deviceBytes(dt, elems, rank, p.opts.Storage16, p.opts.KeepFP8)
			}
		}); err != nil {
			return err
		}
		if resident = n+mingEncoderWork <= deviceFree(); !resident {
			p.note("text encoder: %.1f GB, read from disk as it runs", float64(n)/1e9)
		}
	}
	p.streamed = !resident
	if err := store16(p.opts.Storage16 && !p.encoderF32, true, func() (err error) {
		p.Encoder, err = models.LoadMingEncoder(dir, p.encDev, models.MingEncoderOptions{KeepFP8: p.opts.KeepFP8, Resident: resident})
		return err
	}); err != nil {
		return fmt.Errorf("ming-image text encoder: %w", err)
	}
	return nil
}

func (p *MingImage) loadConnector() error {
	if err := store16(p.opts.Storage16, true, func() (err error) {
		p.Connector, err = models.LoadCausalLMFromHFOpts(p.sub("connector"), p.encDev, dtype.F32, models.CausalLMOptions{Layers: 1 << 20})
		return err
	}); err != nil {
		p.Connector = nil
		return fmt.Errorf("ming-image connector: %w", err)
	}
	return nil
}

// loadProjector reads the learnable tokens and the projections.
func (p *MingImage) loadProjector() error {
	var c struct {
		Hidden int `json:"hidden_size"`
	}
	raw, err := os.ReadFile(filepath.Join(p.sub("connector"), "config.json"))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return fmt.Errorf("ming-image connector: %w", err)
	}
	if err := store16(p.opts.Storage16, true, func() (err error) {
		p.Projector, err = models.LoadMingProjector(p.sub("mlp"), p.enc.HiddenSize, c.Hidden, p.encDev)
		return err
	}); err != nil {
		p.Projector = nil
		return fmt.Errorf("ming-image: %w", err)
	}
	return nil
}

func (p *MingImage) loadTransformer() error {
	if err := store16(p.opts.Storage16, true, func() (err error) {
		p.Transformer, err = models.LoadZImageTransformerOpts(p.sub(convert.Transformer), p.Dev, models.ZImageTransformerLoadOptions{KeepFP8: p.opts.KeepFP8})
		return err
	}); err != nil {
		p.Transformer = nil
		return fmt.Errorf("ming-image transformer: %w", err)
	}
	if c := p.Transformer.Cfg; c.CapFeatDim != p.proj.CondDim || c.Dim != p.proj.InnerDim {
		return fmt.Errorf("ming-image: the transformer takes conditions of width %d and %d, the projections give %d and %d", c.CapFeatDim, c.Dim, p.proj.CondDim, p.proj.InnerDim)
	}
	return nil
}

// mingPrompt is the chat template around a prompt.
func mingPrompt(s string) string {
	return "<role>SYSTEM</role>\u4f60\u662f\u4e00\u4e2a\u53cb\u597d\u7684AI\u52a9\u624b\u3002\n\ndetailed thinking off<|role_end|>" +
		"<role>HUMAN</role>" + s + "<|role_end|><role>ASSISTANT</role>"
}

// conditioning returns the prompt's two conditions: the last image's when
// the prompt is the same, else encoded, loading and freeing the models in
// turn.
func (p *MingImage) conditioning(prompt string, pt *phaseTimer) (cond, direct *tensor.Tensor, ids []int64, err error) {
	if p.teach.forced() {
		if cond, err = p.teach.need("cond"); err == nil {
			direct, err = p.teach.need("direct")
		}
		return cond, direct, nil, err
	}
	if c, ok := p.reuse(prompt, false); ok {
		return c.embeds, p.direct, c.ids, nil
	}
	p.direct = nil
	for _, t := range p.Tok.Encode(mingPrompt(prompt)) {
		ids = append(ids, int64(t))
	}
	// The learnable tokens are in the projections' file.
	if p.Projector == nil {
		if err := p.loadProjector(); err != nil {
			return nil, nil, nil, err
		}
	}
	if p.Encoder == nil {
		if err := p.loadEncoder(); err != nil {
			return nil, nil, nil, err
		}
	}
	pt.mark("load encoder", nil)
	p.encodes++
	states, query, err := p.Encoder.HiddenStates(ids, p.Projector.Query, p.proj.Layers)
	if err != nil {
		return nil, nil, nil, err
	}
	if p.keepStates {
		p.states = make([]*tensor.Tensor, len(states))
		for i, s := range states {
			if p.states[i], err = s.To(device.CPU()); err != nil {
				return nil, nil, nil, err
			}
		}
	}
	if p.opts.Sequential {
		p.Encoder = nil
		releaseMemory()
	}
	pt.mark("encode", query)
	if p.Connector == nil {
		if err := p.loadConnector(); err != nil {
			return nil, nil, nil, err
		}
	}
	if cond, direct, err = p.Projector.Conditions(p.Connector, states, query); err != nil {
		return nil, nil, nil, err
	}
	if cond, err = cond.To(p.Dev); err != nil {
		return nil, nil, nil, err
	}
	if direct, err = direct.To(p.Dev); err != nil {
		return nil, nil, nil, err
	}
	p.prompt, p.direct = promptCache{key: prompt, embeds: cond, ids: ids}, direct
	if p.opts.Sequential {
		states, query = nil, nil
		p.Connector, p.Projector = nil, nil
		releaseMemory()
	}
	pt.mark("connector", cond)
	return cond, direct, ids, nil
}

// Generate makes one image.
func (p *MingImage) Generate(o MingImageOptions) (*MingImageResult, error) {
	if o.Prompt == "" {
		return nil, errors.New("ming-image: empty prompt")
	}
	if o.Steps == 0 {
		o.Steps = mingSteps
	}
	if o.Steps < 1 || o.Steps > 1000 {
		return nil, fmt.Errorf("ming-image: %d steps", o.Steps)
	}
	if (o.Width == 0) != (o.Height == 0) {
		return nil, errors.New("ming-image: give both a width and a height, or neither")
	}
	if o.Width == 0 {
		o.Width, o.Height = 2048, 2048
	}
	W, H := o.Width, o.Height
	if !p.exactSize {
		var err error
		if W, H, err = MingImageSize(o.Width, o.Height); err != nil {
			return nil, err
		}
	}
	pt := newPhaseTimer()
	cond, direct, ids, err := p.conditioning(o.Prompt, pt)
	if err != nil {
		return nil, err
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	const r = 8 // the VAE's
	C, h, w := p.Transformer.Cfg.InChannels, H/r, W/r
	x := o.Latents
	if x == nil {
		if x, err = randnTensor(rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15)), []int{1, C, h, w}, p.Dev); err != nil {
			return nil, err
		}
	} else if x.NumElements() != C*h*w {
		return nil, fmt.Errorf("ming-image: latents %v, want (1, %d, %d, %d)", x.Shape(), C, h, w)
	} else if x, err = x.To(p.Dev); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(C, h, w); err != nil {
		return nil, err
	}
	var zero, zeroDirect *tensor.Tensor
	cfg := o.Guidance > 1
	if cfg {
		if zero, err = tensor.Zeros(dtype.F32, cond.Shape().Dims(), p.Dev); err != nil {
			return nil, err
		}
		if zeroDirect, err = tensor.Zeros(dtype.F32, direct.Shape().Dims(), p.Dev); err != nil {
			return nil, err
		}
	}
	// linspace(1, 0, steps): the last sigma is the terminal 0 already.
	lin := make([]float64, o.Steps)
	for i := range lin {
		lin[i] = 1
		if o.Steps > 1 {
			lin[i] = 1 - float64(i)/float64(o.Steps-1)
		}
	}
	sigmas := p.Scheduler.SigmasFrom(lin, 0)
	for i := range o.Steps {
		if x, err = p.teach.start(i, x); err != nil {
			return nil, err
		}
		dt := sigmas[i+1] - sigmas[i]
		if dt == 0 { // the reference's last step: no change whatever the model says
			if o.OnStep != nil {
				o.OnStep(i, x, nil)
			}
			continue
		}
		endProfile := stepProfile(i, p.Dev)
		t := (1000 - sigmas[i]*1000) / 1000
		v, err := p.Transformer.ForwardWith(x, cond, direct, t)
		if err != nil {
			return nil, fmt.Errorf("ming-image step %d: %w", i, err)
		}
		if cfg {
			u, err := p.Transformer.ForwardWith(x, zero, zeroDirect, t)
			if err != nil {
				return nil, fmt.Errorf("ming-image step %d (unconditional): %w", i, err)
			}
			if u, err = ops.Sub(v, u); err != nil {
				return nil, err
			}
			if u, err = ops.Affine(u, float64(o.Guidance), 0); err != nil {
				return nil, err
			}
			if v, err = ops.Add(v, u); err != nil {
				return nil, err
			}
		}
		d, err := ops.Affine(v, -float64(dt), 0) // the velocity is the model's output negated
		if err != nil {
			return nil, err
		}
		if x, err = ops.Add(x, d); err != nil {
			return nil, err
		}
		if o.OnStep != nil {
			o.OnStep(i, x, v)
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), x)
	}
	if p.opts.Sequential {
		p.Transformer = nil
	}
	releaseMemory()

	res := &MingImageResult{Cond: cond, Direct: direct, IDs: ids, Sigmas: sigmas}
	if res.Latents, err = x.Reshape(1, C, h, w); err != nil {
		return nil, err
	}
	z, err := ops.Affine(res.Latents, 1/p.vaeScale, p.vaeShift)
	if err != nil {
		return nil, err
	}
	if p.VAE == nil {
		if p.VAE, err = models.LoadQwenImageVAE(p.sub("vae"), p.Dev); err != nil {
			return nil, fmt.Errorf("ming-image vae: %w", err)
		}
	}
	img, err := decodeVAE(p.VAE.Decode, z, p.VAE.Scale(), p.offload)
	if err != nil {
		return nil, fmt.Errorf("ming-image vae: %w", err)
	}
	if p.opts.Sequential {
		p.VAE = nil
		releaseMemory()
	}
	if img, err = img.To(device.CPU()); err != nil {
		return nil, err
	}
	if img, err = img.Contiguous(); err != nil {
		return nil, err
	}
	px := slices.Clone(tensor.MustSlice[float32](img))
	for i, v := range px {
		px[i] = min(max(v/2+0.5, 0), 1)
	}
	if res.Decoded, err = tensor.New(px, img.Shape().Dims(), device.CPU()); err != nil {
		return nil, err
	}
	res.Image, err = mingPixels(res.Decoded, o.Width, o.Height)
	pt.mark("vae decode", nil)
	return res, err
}

// offload frees every model but the VAE (a decode that ran out of memory).
func (p *MingImage) offload() bool {
	if p.Encoder == nil && p.Connector == nil && p.Transformer == nil {
		return false
	}
	p.Encoder, p.Connector, p.Projector, p.Transformer = nil, nil, nil, nil
	return true
}

// mingPixels rounds (1, C, H, W) values to 8 bits and resizes them to w x h
// as Pillow does (Lanczos; RGBA with premultiplied colours).
func mingPixels(x *tensor.Tensor, w, h int) (*tensor.Tensor, error) {
	C, H, W := x.Dim(1), x.Dim(2), x.Dim(3)
	if C != 3 && C != 4 {
		return nil, fmt.Errorf("ming-image: the VAE decodes to %d channels", C)
	}
	v := tensor.MustSlice[float32](x)
	b := make([]uint8, C*H*W)
	for i, f := range v {
		b[(i%(H*W))*C+i/(H*W)] = uint8(math.RoundToEven(float64(f * 255)))
	}
	if w != W || h != H {
		if C == 4 {
			b = models.ResizeRGBALanczos(b, W, H, w, h)
		} else {
			b = models.ResizeRGBLanczos(b, W, H, w, h)
		}
	}
	out := make([]float32, C*h*w)
	for i, f := range b {
		out[(i%C)*h*w+i/C] = float32(f) / 255
	}
	return tensor.New(out, []int{1, C, h, w}, device.CPU())
}

// MingImageSize is the size an image of w x h pixels is generated at: of the
// model's 1024- or 2048-level sizes (the level nearer to the square root of
// the area, the smaller on a tie) the one with the nearest ratio.
func MingImageSize(w, h int) (int, int, error) {
	if w <= 0 || h <= 0 || 4*w < h || 4*h < w {
		return 0, 0, fmt.Errorf("ming-image: size %dx%d: the sides' ratio must be between 1:4 and 4:1", w, h)
	}
	table := mingSizes1024
	if side := math.RoundToEven(math.Sqrt(float64(w) * float64(h))); side > 1536 {
		table = mingSizes2048
	}
	// The reference compares the ratio of 512 to a truncated width.
	ratio := 512 / float64(int(512*(float64(w)/float64(h))))
	best := table[0]
	for _, s := range table[1:] {
		if math.Abs(s.ratio-ratio) < math.Abs(best.ratio-ratio) {
			best = s
		}
	}
	return best.w, best.h, nil
}

type mingSize struct {
	ratio float64 // height over width, as the model's tables round it
	h, w  int
}

// The sizes the model was trained at, in the reference's order (bailingmm_utils.py,
// process_ratio): of equally near ratios the first is taken.
var (
	mingSizes1024 = []mingSize{
		{0.25, 512, 2048}, {0.26, 512, 1984}, {0.27, 512, 1920}, {0.28, 512, 1856}, {0.32, 576, 1792}, {0.33, 576, 1728},
		{0.35, 576, 1664}, {0.4, 640, 1600}, {0.42, 640, 1536}, {0.48, 704, 1472}, {0.5, 704, 1408}, {0.52, 704, 1344},
		{0.5581, 768, 1376}, {0.5625, 720, 1280}, {0.5647, 768, 1360}, {0.57, 768, 1344}, {0.6, 768, 1280}, {0.622, 816, 1312},
		{0.625, 800, 1280}, {0.65, 832, 1280}, {0.6582, 832, 1264}, {0.6667, 832, 1248}, {0.6709, 848, 1264}, {0.68, 832, 1216},
		{0.7013, 864, 1232}, {0.72, 832, 1152}, {0.7467, 896, 1200}, {0.75, 864, 1152}, {0.7568, 896, 1184}, {0.78, 896, 1152},
		{0.8, 896, 1120}, {0.8056, 928, 1152}, {0.82, 896, 1088}, {0.88, 960, 1088}, {0.94, 960, 1024}, {0.9846, 1024, 1040},
		{1.0, 1024, 1024}, {1.07, 1024, 960}, {1.13, 1088, 960}, {1.21, 1088, 896}, {1.2414, 1152, 928}, {1.25, 1120, 896},
		{1.2807, 1168, 912}, {1.29, 1152, 896}, {1.3333, 1152, 864}, {1.3393, 1200, 896}, {1.38, 1152, 832}, {1.46, 1216, 832},
		{1.4906, 1264, 848}, {1.5, 1248, 832}, {1.6, 1280, 800}, {1.67, 1280, 768}, {1.75, 1344, 768}, {1.7708, 1360, 768},
		{1.7778, 1280, 720}, {2.0, 1408, 704}, {2.09, 1472, 704}, {2.4, 1536, 640}, {2.5, 1600, 640}, {2.89, 1664, 576},
		{3.0, 1728, 576}, {3.11, 1792, 576}, {3.62, 1856, 512}, {3.75, 1920, 512}, {3.88, 1984, 512}, {4.0, 2048, 512},
	}
	mingSizes2048 = []mingSize{
		{0.25, 1024, 4096}, {0.26, 1024, 3968}, {0.27, 1024, 3840}, {0.28, 1024, 3712}, {0.32, 1152, 3584}, {0.33, 1152, 3456},
		{0.35, 1152, 3328}, {0.4, 1280, 3200}, {0.42, 1280, 3072}, {0.48, 1408, 2944}, {0.5, 1408, 2816}, {0.52, 1408, 2688},
		{0.5625, 1440, 2560}, {0.57, 1536, 2688}, {0.6, 1536, 2560}, {0.6667, 1664, 2496}, {0.68, 1664, 2432}, {0.72, 1664, 2304},
		{0.75, 1824, 2432}, {0.78, 1792, 2304}, {0.7917, 1824, 2304}, {0.8, 1792, 2240}, {0.82, 1792, 2176}, {0.88, 1920, 2176},
		{0.94, 1920, 2048}, {1.0, 2048, 2048}, {1.07, 2048, 1920}, {1.13, 2176, 1920}, {1.21, 2176, 1792}, {1.25, 2240, 1792},
		{1.2632, 2304, 1824}, {1.29, 2304, 1792}, {1.3333, 2432, 1824}, {1.38, 2304, 1664}, {1.46, 2432, 1664}, {1.5, 2496, 1664},
		{1.67, 2560, 1536}, {1.75, 2688, 1536}, {1.7778, 2560, 1440}, {2.0, 2816, 1408}, {2.09, 2944, 1408}, {2.4, 3072, 1280},
		{2.5, 3200, 1280}, {2.89, 3328, 1152}, {3.0, 3456, 1152}, {3.11, 3584, 1152}, {3.62, 3712, 1024}, {3.75, 3840, 1024},
		{3.88, 3968, 1024}, {4.0, 4096, 1024}, {0.2941, 1120, 3808}, {0.3043, 1120, 3680}, {0.3679, 1248, 3392}, {0.3846, 1280, 3328},
		{0.433, 1344, 3104}, {0.4574, 1376, 3008}, {0.4681, 1408, 3008}, {0.5465, 1504, 2752}, {0.6296, 1632, 2592}, {0.6582, 1664, 2528},
		{0.7432, 1760, 2368}, {0.8551, 1888, 2208}, {0.9692, 2016, 2080}, {1.0317, 2080, 2016}, {1.1695, 2208, 1888}, {1.3455, 2368, 1760},
		{1.5192, 2528, 1664}, {1.5882, 2592, 1632}, {1.8298, 2752, 1504}, {1.913, 2816, 1472}, {2.1364, 3008, 1408}, {2.186, 3008, 1376},
		{2.3095, 3104, 1344}, {2.6, 3328, 1280}, {2.7179, 3392, 1248}, {3.2857, 3680, 1120}, {3.4, 3808, 1120},
	}
)
