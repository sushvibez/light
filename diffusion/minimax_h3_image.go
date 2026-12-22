package diffusion

import (
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// MiniMaxH3ImageClass is the pipeline class in MiniMax-H3-Image's
// model_index.json.
const MiniMaxH3ImageClass = "MiniMaxH3ImagePipeline"

// MiniMaxH3Image is MiniMax-H3-Image (diffusers' MiniMaxH3ImageModularPipeline):
// MiniMax-H3's conditioner (Qwen3-VL-32B read at hidden layer 50), its
// 33B DiT over [text | image] rows with one output head per step of a fixed
// 6-step schedule and no guidance, and a ViT image decoder. The folders read
// are transformer_diffusers and vae_diffusers.
//
// Each model is loaded when it runs; with Sequential it is freed after.
type MiniMaxH3Image struct {
	Dev         device.Device
	Tok         tokenizer.Tokenizer
	TextEncoder *models.Llama
	Vision      *models.Qwen35Vision
	Transformer *models.MiniMaxH3Transformer
	VAE         *models.MiniMaxH3VAE
	// TextLayer is the conditioner hidden state read (50), Sigmas the fixed
	// schedule.
	TextLayer int
	Sigmas    []float32

	dir    string
	encDir string // the text encoder's, without a Components folder
	encDev device.Device
	opts   MiniMaxH3ImageLoadOptions
	tcfg   models.MiniMaxH3Config
	vcfg   *models.MiniMaxH3VAE // Cfg only
	adaln  map[string][]*tensor.Tensor

	bounds   h3ImageBounds
	streamed bool
	promptMemo
	tags  []int           // of the remembered prompt
	teach *teacherForcing // tests: cond["embeds"] with its tags
}

// MiniMaxH3ImageLoadOptions adjust LoadMiniMaxH3Image.
type MiniMaxH3ImageLoadOptions struct {
	// Storage16 keeps the linears at BF16 (BF16 compute on CUDA).
	Storage16     bool
	EncoderDevice device.Device // runs the conditioner elsewhere (nil: dev)
	StreamEncoder bool          // the conditioner's layers uploaded as they run
	Sequential    bool          // free each model after its phase
	KeepFP8       bool          // FP8 DiT weights stay at 8 bits
	// Stream uploads the DiT's blocks per step, Slots (default 2) at a time,
	// but for the first Resident. FitDevice, on CUDA, sets both from the
	// memory free when the DiT loads (no streaming when all of it fits).
	Stream, FitDevice bool
	Resident, Slots   int
	// Components replaces the "transformer" and "text_encoder" folders.
	Components map[string]string
	// AdaLNCache is MiniMaxH3LoadOptions.AdaLNCache.
	AdaLNCache string
	// Notes, when set, hears how the DiT was placed.
	Notes func(string)
}

// MiniMaxH3ImageOptions control one image.
type MiniMaxH3ImageOptions struct {
	Prompt string
	// Images are an edit's references, "Picture 1", "Picture 2", ... to the
	// model. Each adds rows to the sequence: 1024 to 4096 for a square one.
	Images []image.Image
	// Width, Height default to 2048 x 2048, or with Images to the first one's
	// shape at that area.
	Width, Height int
	// MinArea is the fewest pixels generated (default 2048 x 2048, which the
	// model is trained for): a smaller image is made at that area and
	// resized down.
	MinArea int
	Steps   int // 0 or the schedule's 6
	Seed    uint64
	Latents *tensor.Tensor // (1, C, H/16, W/16) of the generated canvas, to match a reference run
	// PostNoise and RefNoise are the draws of each reference's posterior and
	// of its noise, (1, C, h, w), to match a reference run.
	PostNoise, RefNoise []*tensor.Tensor
	// OnStep, when set, sees each step's latent rows and velocity.
	OnStep func(step int, x, v *tensor.Tensor)
}

// MiniMaxH3ImageResult is a generated image and what produced it.
type MiniMaxH3ImageResult struct {
	Image   *tensor.Tensor // (1, 3, H, W) in [0, 1], in 8-bit steps, on the CPU
	Latents *tensor.Tensor // (1, C, h, w), normalised
	Embeds  *tensor.Tensor
	IDs     []int64
	Tags    []int            // of the text rows
	Refs    []*tensor.Tensor // the references' latents (1, C, 1, h, w), normalised, before noise
}

func (p *MiniMaxH3Image) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	switch s {
	case "transformer", "vae":
		s += "_diffusers"
	case "text_encoder":
		return p.encDir
	}
	return filepath.Join(p.dir, s)
}

// minimaxH3ImageFiles returns the pipeline's folder, fetching what it reads:
// of the repo's two copies of the DiT and the VAE only the diffusers one.
// The text encoder (encDir) comes from MiniMax-H3's repo, whose files are the
// same, unless this repo has more of it in the cache.
func minimaxH3ImageFiles(repo string, progress DownloadProgress, comp map[string]string) (dir, encDir string, err error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, filepath.Join(repo, "text_encoder"), nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", "", err
	}
	fetch := func(repo string, f hub.RepoFile) (string, error) {
		var pr hub.Progress
		if progress != nil {
			pr = func(done, total int64) { progress(f.Name, done, total) }
		}
		path, err := hub.DownloadWithProgress(repo, "main", f.Name, pr)
		if err != nil {
			return "", fmt.Errorf("minimax-h3-image: %s/%s: %w", repo, f.Name, err)
		}
		return filepath.Dir(path), nil
	}
	for _, f := range files {
		folder, _, sub := strings.Cut(f.Name, "/")
		weights := strings.HasSuffix(f.Name, ".safetensors")
		switch {
		case f.Name == "model_index.json", f.Name == "modular_model_index.json":
		case !sub:
			continue
		case folder == "tokenizer", folder == "vae_diffusers":
		case folder == "transformer_diffusers" && (!weights || comp["transformer"] == ""):
		default:
			continue
		}
		d, err := fetch(repo, f)
		if err != nil {
			return "", "", err
		}
		if f.Name == "model_index.json" {
			dir = d
		}
	}
	if dir == "" {
		return "", "", fmt.Errorf("minimax-h3-image: %s has no model_index.json", repo)
	}
	if comp["text_encoder"] != "" {
		return dir, "", nil
	}
	enc := convert.TextEncoderSource(repo)
	if enc != repo {
		if files, err = hub.ListFiles(enc, "main"); err != nil {
			return "", "", err
		}
	}
	for _, f := range files {
		if strings.HasPrefix(f.Name, "text_encoder/") {
			if encDir, err = fetch(enc, f); err != nil {
				return "", "", err
			}
		}
	}
	return dir, encDir, nil
}

// LoadMiniMaxH3Image opens a MiniMax-H3-Image repo or folder. The weights
// load in Generate.
func LoadMiniMaxH3Image(repo string, dev device.Device, o MiniMaxH3ImageLoadOptions) (*MiniMaxH3Image, error) {
	for c := range o.Components {
		if c != "transformer" && c != "text_encoder" {
			return nil, fmt.Errorf("minimax-h3-image: no separate %s", c)
		}
	}
	if te := o.Components["text_encoder"]; te != "" { // before any download
		if err := checkH3TextEncoder(te); err != nil {
			return nil, err
		}
	}
	dir, encDir, err := minimaxH3ImageFiles(repo, nil, o.Components)
	if err != nil {
		return nil, err
	}
	p := &MiniMaxH3Image{Dev: dev, encDev: dev, dir: dir, encDir: encDir, opts: o, TextLayer: 50}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if err := checkH3TextEncoder(p.sub("text_encoder")); err != nil {
		return nil, err
	}
	var idx struct {
		Class string `json:"_class_name"`
		Layer int    `json:"light_text_encoder_layer"`
	}
	mod := struct {
		Sigmas []float32 `json:"sample_sigmas"`
		h3ImageBounds
	}{h3ImageBounds: minimaxH3ImageBounds}
	for _, f := range []struct {
		name string
		dst  any
	}{{"model_index.json", &idx}, {"modular_model_index.json", &mod}} {
		raw, err := os.ReadFile(filepath.Join(dir, f.name))
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(raw, f.dst); err != nil {
			return nil, fmt.Errorf("%s: %w", f.name, err)
		}
	}
	if idx.Class != MiniMaxH3ImageClass {
		return nil, fmt.Errorf("minimax-h3-image: %s is a %s", repo, idx.Class)
	}
	if idx.Layer > 0 {
		p.TextLayer = idx.Layer
	}
	p.Sigmas, p.bounds = mod.Sigmas, mod.h3ImageBounds
	if p.Tok, err = tokenizer.Load(filepath.Join(p.sub("tokenizer"), "tokenizer.json")); err != nil {
		return nil, fmt.Errorf("minimax-h3-image tokenizer: %w", err)
	}
	if p.tcfg, err = models.ReadMiniMaxH3Config(p.sub("transformer")); err != nil {
		return nil, fmt.Errorf("minimax-h3-image transformer: %w", err)
	}
	if !p.tcfg.Image() {
		return nil, fmt.Errorf("minimax-h3-image: %s is a %s, want %s (transformer_diffusers)", p.sub("transformer"), p.tcfg.Class, models.MiniMaxH3ImageClass)
	}
	if n := len(p.Sigmas) - 1; n != p.tcfg.StepHeads {
		return nil, fmt.Errorf("minimax-h3-image: a schedule of %d steps for a transformer with %d output heads", n, p.tcfg.StepHeads)
	}
	vcfg, err := models.ReadMiniMaxH3VAEConfig(p.sub("vae"))
	if err != nil {
		return nil, fmt.Errorf("minimax-h3-image vae: %w", err)
	}
	if !vcfg.Image() {
		return nil, fmt.Errorf("minimax-h3-image: %s is a %s", p.sub("vae"), vcfg.Class)
	}
	p.vcfg = &models.MiniMaxH3VAE{Cfg: vcfg}
	return p, nil
}

// DefaultSteps is the fixed schedule's step count.
func (p *MiniMaxH3Image) DefaultSteps() int { return len(p.Sigmas) - 1 }

// store16 runs a model's load with 16-bit weights when s16.
func store16(s16, mixed bool, f func() error) error {
	switch {
	case s16 && mixed:
		return nn.WithWeightStorage16Mixed(dtype.BF16, f)
	case s16:
		return nn.WithWeightStorage16(dtype.BF16, f)
	}
	return f()
}

func (p *MiniMaxH3Image) loadEncoder() error {
	dir := p.sub("text_encoder")
	s16 := p.opts.Storage16 || h3FP8Folder(dir)
	stream := p.opts.StreamEncoder
	if p.opts.FitDevice && !stream && device.IsCUDA(p.encDev) {
		sz, err := pipelineSizes(dir, p.TextLayer, p.sub("transformer"), s16, true)
		if err != nil {
			return err
		}
		if stream = sz.Encoder+h3EncoderWork > deviceFree(); stream {
			p.note("text encoder: %.1f GB do not fit the device, its layers are streamed", float64(sz.Encoder)/1e9)
		}
	}
	err := store16(s16, false, func() (err error) {
		p.TextEncoder, err = models.LoadCausalLMFromHFOpts(dir, p.encDev, dtype.F32,
			models.CausalLMOptions{Layers: p.TextLayer, Stream: stream})
		return err
	})
	if err != nil {
		return fmt.Errorf("minimax-h3-image text_encoder: %w", err)
	}
	return nil
}

func (p *MiniMaxH3Image) loadVAE() (err error) {
	if p.VAE != nil {
		return nil
	}
	if p.VAE, err = models.LoadMiniMaxH3VAE(p.sub("vae"), p.Dev); err != nil {
		return fmt.Errorf("minimax-h3-image vae: %w", err)
	}
	return nil
}

// h3EncoderWork is the room left beside a resident text encoder: the vision
// tower at F32 (2.4 GB) and the activations.
const h3EncoderWork = 4 << 30

func (p *MiniMaxH3Image) note(format string, args ...any) {
	if p.opts.Notes != nil {
		p.opts.Notes(fmt.Sprintf(format, args...))
	}
}

// Streamed reports whether the last DiT loaded had its blocks streamed.
func (p *MiniMaxH3Image) Streamed() bool { return p.streamed }

// h3Placement is how many of the DiT's blocks stay on the device.
type h3Placement struct {
	stream   bool
	resident int
}

// fitMiniMaxH3 places layers blocks of block bytes in free: the rest of the
// model and a sequence's buffers come first, then slots + 1 streamed blocks.
func fitMiniMaxH3(free, rest, work, block int64, layers, slots int) h3Placement {
	left := free - rest - work
	if left >= int64(layers)*block {
		return h3Placement{resident: layers}
	}
	return h3Placement{stream: true, resident: int(max(left/max(block, 1)-int64(slots+1), 0))}
}

// h3Work is the device memory of a forward over S rows beside the weights:
// the fused blocks' buffers, six copies of the F32 residual stream and 1 GiB
// to spare.
func h3Work(c models.MiniMaxH3Config, S int, total int64) int64 {
	return models.MiniMaxH3ScratchBytes(c, S, total) + 6*4*int64(S)*int64(c.Hidden) + 1<<30
}

func (p *MiniMaxH3Image) placement(S int) (h3Placement, error) {
	o := p.opts
	pl := h3Placement{stream: o.Stream, resident: o.Resident}
	if !o.FitDevice || !device.IsCUDA(p.Dev) {
		return pl, nil
	}
	return fitH3Folder(p.sub("transformer"), p.tcfg, S, o.Slots, o.Storage16, o.KeepFP8, false, 0, p.note)
}

// h3VideoSpare is left free beside a video's estimated needs: streamed blocks
// and adapters' buffers that wait for a collection.
const h3VideoSpare = 2 << 30

// fitH3Folder places the DiT in dir in the CUDA memory that is free now, for
// a sequence of S rows and extra other bytes; adaln: with its AdaLN
// projections on the device.
func fitH3Folder(dir string, cfg models.MiniMaxH3Config, S, slots int, s16, keep8, adaln bool, extra int64, note func(string, ...any)) (h3Placement, error) {
	var pl h3Placement
	var block, rest int64
	if err := eachTensor(dir, func(name, dt string, n int64, rank int) {
		b := deviceBytes(dt, n, rank, s16, keep8)
		switch {
		case !adaln && strings.Contains(name, ".adaln_proj."): // on the host
		case strings.HasPrefix(name, "transformer_blocks.0."):
			block += b
		case !strings.HasPrefix(name, "transformer_blocks."):
			rest += b
		}
	}); err != nil {
		return pl, err
	}
	if slots <= 0 {
		slots = 2
	}
	_, total, _ := device.CUDAMemInfo(0)
	pl = fitMiniMaxH3(deviceFree(), rest+extra, h3Work(cfg, S, int64(total)), block, cfg.NumLayers, slots)
	if pl.stream && note != nil {
		n := cfg.NumLayers - pl.resident
		note("transformer: %d of %d blocks stay on the device, %d are streamed each step (%.1f GB)", pl.resident, cfg.NumLayers, n,
			float64(n)*float64(block)/1e9)
	}
	return pl, nil
}

func (p *MiniMaxH3Image) loadTransformer(S int) error {
	pl, err := p.placement(S)
	if err != nil {
		return err
	}
	if err := store16(p.opts.Storage16, true, func() (err error) {
		p.Transformer, err = models.LoadMiniMaxH3TransformerOpts(p.sub("transformer"), p.Dev, models.MiniMaxH3TransformerLoadOptions{
			KeepFP8: p.opts.KeepFP8, Stream: pl.stream, Resident: pl.resident, Slots: p.opts.Slots, HostAdaLN: true})
		return err
	}); err != nil {
		p.Transformer = nil
		return fmt.Errorf("minimax-h3-image transformer: %w", err)
	}
	p.streamed = pl.stream
	// The schedule is fixed, so the AdaLN rows (26 GB of projections read)
	// are computed once for all the images.
	if p.adaln == nil {
		p.adaln = p.Transformer.AdaLNRows()
	} else {
		p.Transformer.SetAdaLNRows(p.adaln)
	}
	return nil
}

// MiniMaxH3ImageCanvas is the size an image of w x h pixels is generated at:
// at least minArea pixels, both sides multiples of 32.
func MiniMaxH3ImageCanvas(w, h, minArea int) (int, int, error) {
	if w <= 0 || h <= 0 {
		return 0, 0, fmt.Errorf("minimax-h3-image: size %dx%d", w, h)
	}
	if minArea < 1024 || minArea > 4096*4096 {
		return 0, 0, fmt.Errorf("minimax-h3-image: minimum area %d, want 1024 to %d", minArea, 4096*4096)
	}
	s := math.Max(1, math.Sqrt(float64(minArea)/float64(w*h)))
	side := func(v int) int { return max(32, int(math.RoundToEven(float64(v)*s/32))*32) }
	return side(w), side(h), nil
}

// Generate makes one image.
func (p *MiniMaxH3Image) Generate(o MiniMaxH3ImageOptions) (*MiniMaxH3ImageResult, error) {
	if o.Prompt == "" {
		return nil, errors.New("minimax-h3-image: empty prompt")
	}
	if o.Steps != 0 && o.Steps != p.DefaultSteps() {
		return nil, fmt.Errorf("minimax-h3-image: %d steps: the model has one output head for each of its %d steps", o.Steps, p.DefaultSteps())
	}
	if (o.Width == 0) != (o.Height == 0) {
		return nil, errors.New("minimax-h3-image: give both a width and a height, or neither")
	}
	if o.Width == 0 {
		o.Width, o.Height = 2048, 2048
		if len(o.Images) > 0 {
			o.Width, o.Height = MiniMaxH3ImageEditSize(o.Images[0])
		}
	}
	if o.MinArea == 0 {
		o.MinArea = 2048 * 2048
	}
	W, H, err := MiniMaxH3ImageCanvas(o.Width, o.Height, o.MinArea)
	if err != nil {
		return nil, err
	}
	r, C := p.vcfg.SpatialRatio(), p.tcfg.InChannels
	ph, pw := p.tcfg.PatchSize[1], p.tcfg.PatchSize[2]
	if W%(r*pw) != 0 || H%(r*ph) != 0 {
		return nil, fmt.Errorf("minimax-h3-image: a %dx%d canvas is no multiple of %dx%d", W, H, r*pw, r*ph)
	}
	lw, lh := W/r, H/r
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	pt := newPhaseTimer()

	refs, err := p.references(o.Images)
	if err != nil {
		return nil, err
	}
	embeds, ids, tags, err := p.conditioning(o.Prompt, refs, pt)
	if err != nil {
		return nil, err
	}
	var blocks []h3RefBlock
	var lats []*tensor.Tensor
	if len(refs.vae) > 0 {
		if err := p.loadVAE(); err != nil {
			return nil, err
		}
		if lats, err = p.encodeReferences(refs.vae, o.PostNoise, rng); err != nil {
			return nil, err
		}
		for _, z := range lats {
			blocks = append(blocks, h3RefBlock{Kind: "image", F: 1, H: z.Dim(3), W: z.Dim(4)})
		}
		if p.opts.Sequential {
			p.VAE = nil
			releaseMemory()
		}
		pt.mark("vae encode", nil)
	}
	x := o.Latents
	if x == nil {
		if x, err = randnTensor(rng, []int{1, C, lh, lw}, p.Dev); err != nil {
			return nil, err
		}
	} else if x.NumElements() != C*lh*lw {
		return nil, fmt.Errorf("minimax-h3-image: latents %v, want (1, %d, %d, %d)", x.Shape(), C, lh, lw)
	} else if x, err = x.To(p.Dev); err != nil {
		return nil, err
	}
	if x, err = x.Reshape(1, C, 1, lh, lw); err != nil {
		return nil, err
	}
	gen, err := minimaxPatchify(x)
	if err != nil {
		return nil, err
	}
	var cond *tensor.Tensor // the references' rows, which no step changes
	if len(lats) > 0 {
		if cond, err = p.referenceRows(lats, o.RefNoise, rng); err != nil {
			return nil, err
		}
	}
	l, nref, _, err := MiniMaxH3PackRef2VA(tags, blocks, 1, lh, lw, 0, ph, pw)
	if err != nil {
		return nil, err
	}

	if p.Transformer == nil {
		if err := p.loadTransformer(l.S()); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	steps := p.DefaultSteps()
	var sets [][]float32
	for i := range steps {
		minimaxRowTimesteps(l, nref, 0, 1-p.Sigmas[i], 0, minimaxH3NoiseAug)
		sets = append(sets, l.Timesteps)
	}
	storage := fmt.Sprintf("%v %v %v", p.Dev.Kind(), p.opts.Storage16, p.opts.KeepFP8)
	if err := h3AdaLNRows(p.Transformer, p.opts.AdaLNCache, p.sub("transformer"), nil, storage, sets); err != nil {
		return nil, err
	}
	pt.mark("host adaln", nil)
	for i := range steps {
		if gen, err = p.teach.start(i, gen); err != nil {
			return nil, err
		}
		minimaxRowTimesteps(l, nref, 0, 1-p.Sigmas[i], 0, minimaxH3NoiseAug)
		endProfile := stepProfile(i, p.Dev)
		rows := gen
		if cond != nil {
			if rows, err = ops.Concat([]*tensor.Tensor{cond, gen}, 0); err != nil {
				return nil, err
			}
		}
		v, err := p.Transformer.ForwardImage(rows, embeds, l, i)
		if err != nil {
			return nil, fmt.Errorf("minimax-h3-image step %d: %w", i, err)
		}
		if v, err = v.Reshape(v.Dim(1), v.Dim(2)); err != nil {
			return nil, err
		}
		if v, err = v.Narrow(0, nref, v.Dim(0)-nref); err != nil {
			return nil, err
		}
		d, err := ops.Affine(v, float64(p.Sigmas[i]-p.Sigmas[i+1]), 0)
		if err != nil {
			return nil, err
		}
		if gen, err = ops.Add(gen, d); err != nil {
			return nil, err
		}
		if o.OnStep != nil {
			o.OnStep(i, gen, v)
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), gen)
	}
	p.Transformer.DropBuffers()
	if p.opts.Sequential {
		p.Transformer = nil
	}
	releaseMemory()

	res := &MiniMaxH3ImageResult{Embeds: embeds, IDs: ids, Tags: tags, Refs: lats}
	if x, err = minimaxUnpatchify(gen, C, 1, lh, lw); err != nil {
		return nil, err
	}
	if res.Latents, err = x.Reshape(1, C, lh, lw); err != nil {
		return nil, err
	}
	if err := p.loadVAE(); err != nil {
		return nil, err
	}
	z, err := channelAffine(res.Latents, p.VAE.Cfg.LatentsStd, p.VAE.Cfg.LatentsMean)
	if err != nil {
		return nil, err
	}
	img, err := p.VAE.DecodeImage(z)
	if err != nil {
		return nil, err
	}
	if p.opts.Sequential {
		p.VAE = nil
		releaseMemory()
	}
	res.Image, err = h3ImagePixels(img, o.Width, o.Height)
	pt.mark("vae decode", nil)
	return res, err
}

// conditioning is the states of the references and the prompt, the last
// image's when they are the same.
func (p *MiniMaxH3Image) conditioning(prompt string, refs *h3ImageRefs, pt *phaseTimer) (*tensor.Tensor, []int64, []int, error) {
	if p.teach.forced() {
		if len(refs.items) > 0 {
			return nil, nil, nil, errors.New("minimax-h3-image: forced conditioning is for text to image")
		}
		e, err := p.teach.need("embeds")
		if err == nil && len(p.teach.tags) == 0 {
			err = errors.New("minimax-h3-image: forced conditioning without its token tags")
		}
		return e, nil, p.teach.tags, err
	}
	key := refs.key + " " + prompt
	if c, ok := p.reuse(key, false); ok {
		return c.embeds, c.ids, p.tags, nil
	}
	if p.TextEncoder == nil {
		if err := p.loadEncoder(); err != nil {
			return nil, nil, nil, err
		}
		pt.mark("load encoder", nil)
	}
	e := h3TextEncoder{tok: p.Tok, llm: p.TextEncoder, vision: p.Vision, visionDir: p.sub("text_encoder"),
		encDev: p.encDev, dev: p.Dev, layer: p.TextLayer, maxLen: minimaxH3ImageTokens}
	p.encodes++
	embeds, ids, tags, err := e.encode(prompt, refs.items)
	if err != nil {
		return nil, nil, nil, err
	}
	p.Vision = e.vision
	p.prompt, p.tags = promptCache{key: key, embeds: embeds, ids: ids}, tags
	if p.opts.Sequential {
		p.TextEncoder, p.Vision, e = nil, nil, h3TextEncoder{}
		releaseMemory()
	}
	pt.mark("encode", embeds)
	return embeds, ids, tags, nil
}

// minimaxH3ImageTokens is the prompt's window.
const minimaxH3ImageTokens = 4096

// h3ImagePixels undoes the ImageNet normalisation, truncates to 8 bits as
// the reference does, and resizes to w x h (Pillow's Lanczos).
func h3ImagePixels(img *tensor.Tensor, w, h int) (*tensor.Tensor, error) {
	H, W := img.Dim(2), img.Dim(3)
	px := tensor.MustSlice[float32](img)
	rgb := make([]uint8, 3*H*W)
	for c := range 3 {
		s, m := minimaxH3PixelStd[c], minimaxH3PixelMean[c]
		for i, v := range px[c*H*W : (c+1)*H*W] {
			rgb[3*i+c] = uint8(min(max(v*s+m, 0), 1) * 255)
		}
	}
	if w != W || h != H {
		rgb = models.ResizeRGBLanczos(rgb, W, H, w, h)
	}
	out := make([]float32, 3*h*w)
	for i, v := range rgb {
		out[(i%3)*h*w+i/3] = float32(v) / 255
	}
	return tensor.New(out, []int{1, 3, h, w}, device.CPU())
}
