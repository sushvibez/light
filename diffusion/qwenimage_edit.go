package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// QwenImageEdit is diffusers' QwenImageEditPlusPipeline (Qwen-Image-Edit-2509
// and -2511): one to three condition images and an instruction; with Single,
// its QwenImageEditPipeline (the first Qwen-Image-Edit, the same transformer
// architecture): one image, read by both at about 1024² pixels, and no
// "Picture 1:" label in the prompt. Each image is read twice: by Qwen2.5-VL (resized to about 384² pixels; its vision
// tokens stand in the prompt as "Picture i") and by the VAE (about 1024²;
// its latents join the target's in the transformer's sequence, numbered on
// RoPE's frame axis). The text encoder's last-layer states (final norm
// applied, the 64 system-prompt tokens dropped) condition the Qwen-Image
// MMDiT; true CFG on a negative prompt with the guided velocity rescaled to
// the conditional one's norm per token; flow-matching Euler with a dynamic
// exponential shift and a terminal stretch. The models load in turn: the
// vision tower and text encoder for the prompts, then the transformer.
type QwenImageEdit struct {
	Tok       tokenizer.Tokenizer
	VAE       *models.QwenImageVAE
	Scheduler *FlowMatchEuler
	Dev       device.Device
	// Single is the first Qwen-Image-Edit's pipeline (QwenImageEditPipeline).
	Single bool

	encDev device.Device
	dir    string
	opts   QwenImageEditLoadOptions
	depth  int                // the text encoder's decoder layers
	loras  []*models.FluxLoRA // parsed once, applied at each transformer load
}

// QwenImageEditLoadOptions adjust LoadQwenImageEdit.
type QwenImageEditLoadOptions struct {
	TokenizerJSON string        // overrides <repo>/processor/tokenizer.json
	EncoderDevice device.Device // the text encoder's device (nil: dev)
	Storage16     bool          // BF16 weight storage for the text encoder and transformer
	Mixed16       bool          // BF16 transformer GEMMs on CUDA (needs Storage16)
	KeepFP8       bool          // keep an FP8 transformer at 8 bits
	// Stream builds the transformer's blocks per pass (Slots of them held),
	// for a transformer larger than the device.
	Stream bool
	Slots  int
	// StreamEncoder runs the text encoder layer by layer (about two layers
	// on the device at once).
	StreamEncoder bool
	// Components replaces component folders ("transformer", "text_encoder").
	// The transformer may also be one .safetensors file (lightx2v's scaled
	// FP8 qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors, ComfyUI's
	// scaled FP8), configured by the repo's transformer/config.json.
	Components map[string]string
	// Loras are transformer adapters (models.LoadQwenImageEditLoRA's
	// layouts), applied as side paths in order. A few-step one (Lightning)
	// also wants its schedule: QwenImageEditOptions Shift, NoShiftTerminal,
	// TrueCFG 1 and its step count.
	Loras []FluxLoRA
}

// QwenImageEditOptions control one edit.
type QwenImageEditOptions struct {
	Prompt string
	// Negative is the negative prompt (" " when empty) under TrueCFG > 1.
	Negative string
	Images   []image.Image // the condition images, 1 to 3 (the pipeline's "Picture 1" ...)
	// TrueCFG is true_cfg_scale (default 4; 1 turns guidance off).
	TrueCFG float32
	Steps   int // default 40
	// Width and Height default to about 1024² pixels at the last image's
	// aspect ratio; both are rounded down to a multiple of 16.
	Width, Height int
	Seed          uint64
	Latents       *tensor.Tensor // packed initial noise (1, h/2·w/2, 4·z_dim), to match a reference run
	// ConditionArea and VAEArea are the pixels each image is resized to for
	// the vision tower and the VAE (default 384² and 1024²).
	ConditionArea, VAEArea int
	// Shift, when above 0, replaces the scheduler's size-dependent shift by
	// this one at every size (exponential, mu = ln Shift): few-step LoRAs
	// such as Lightning are distilled at 3.
	Shift float64
	// NoShiftTerminal drops the scheduler's stretch of the last sigma to its
	// shift_terminal, as few-step LoRAs are distilled without it.
	NoShiftTerminal bool
	OnStep          func(step int, x, v *tensor.Tensor)
}

// QwenImageEditResult is an edited image and what produced it.
type QwenImageEditResult struct {
	Image          *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	Embeds, NegEmb *tensor.Tensor // the prompt states (1, L, D); NegEmb nil without guidance
	Sigmas         []float32
}

const qwenImageEditTemplate = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"

const qwenImageEditDrop = 64 // the template's tokens in front of the user text

func (p *QwenImageEdit) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// LoadQwenImageEdit opens a QwenImageEditPlusPipeline or QwenImageEditPipeline
// folder (or Hub repo): the tokenizer, VAE and scheduler; the encoders and
// transformer load per edit.
func LoadQwenImageEdit(repo string, dev device.Device, o QwenImageEditLoadOptions) (*QwenImageEdit, error) {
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
	if idx.Class != "QwenImageEditPlusPipeline" && idx.Class != "QwenImageEditPipeline" {
		return nil, fmt.Errorf("qwen-image edit: %s is a %s, not a QwenImageEditPlusPipeline (Qwen-Image-Edit-2509 / 2511) or QwenImageEditPipeline (Qwen-Image-Edit)", repo, idx.Class)
	}
	p := &QwenImageEdit{dir: dir, opts: o, Dev: dev, encDev: dev, Single: idx.Class == "QwenImageEditPipeline"}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if p.depth, err = models.HFNumLayers(p.sub("text_encoder")); err != nil {
		return nil, fmt.Errorf("qwen-image edit text_encoder: %w", err)
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = filepath.Join(p.sub("processor"), "tokenizer.json")
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("qwen-image edit tokenizer: %w", err)
	}
	if p.VAE, err = models.LoadQwenImageVAE(p.sub("vae"), dev); err != nil {
		return nil, fmt.Errorf("qwen-image edit vae: %w", err)
	}
	if !p.VAE.HasEncoder() {
		return nil, fmt.Errorf("qwen-image edit: the VAE has no encoder weights")
	}
	if p.Scheduler, err = LoadFlowMatchEuler(p.sub("scheduler")); err != nil {
		return nil, err
	}
	return p, nil
}

// qwenEditSize is calculate_dimensions: about area pixels at the ratio of a
// w x h image, both sides multiples of 32 (Python's round).
func qwenEditSize(area, w, h int) (int, int) {
	ratio := float64(w) / float64(h)
	ow := math.Sqrt(float64(area) * ratio)
	oh := ow / ratio
	round := func(v float64) int { return int(math.RoundToEven(v/32)) * 32 }
	return round(ow), round(oh)
}

// qwenEditRGB is img as RGB bytes (alpha dropped, as Pillow's convert("RGB")),
// resized with Pillow's Lanczos to w x h.
func qwenEditRGB(img image.Image, w, h int) ([]uint8, error) {
	rgb, iw, ih := models.ImageRGB(img)
	if iw == 0 || ih == 0 {
		return nil, fmt.Errorf("an empty image")
	}
	if iw == w && ih == h {
		return rgb, nil
	}
	return models.ResizeRGBLanczos(rgb, iw, ih, w, h), nil
}

// qwenEditVision is what the vision tower made of the condition images.
type qwenEditVision struct {
	feats *tensor.Tensor // the merged tokens of all images, in order
	grids [][3]int
	merge int
}

// see runs the text encoder folder's vision tower on the images resized
// to about area pixels.
func (p *QwenImageEdit) see(imgs []image.Image, area int) (*qwenEditVision, error) {
	tower, err := models.LoadQwen25VisionFromHF(p.sub("text_encoder"), p.encDev)
	if err != nil {
		return nil, fmt.Errorf("qwen-image edit vision tower: %w", err)
	}
	pc := tower.Cfg
	cfg := models.Qwen35ImageConfig{PatchSize: pc.PatchSize, TemporalPatchSize: pc.TemporalPatchSize, MergeSize: pc.SpatialMergeSize,
		MinPixels: 3136, MaxPixels: 12845056,
		Mean: []float64{0.48145466, 0.4578275, 0.40821073}, Std: []float64{0.26862954, 0.26130258, 0.27577711},
		TorchResize: true} // transformers 5's processor: torchvision's uint8 bicubic
	if err := readQwenEditProcessor(p.sub("processor"), &cfg); err != nil {
		return nil, err
	}
	v := &qwenEditVision{merge: pc.SpatialMergeSize}
	var feats []*tensor.Tensor
	for i, img := range imgs {
		b := img.Bounds()
		w, h := qwenEditSize(area, b.Dx(), b.Dy())
		rgb, err := qwenEditRGB(img, w, h)
		if err != nil {
			return nil, fmt.Errorf("qwen-image edit: image %d: %w", i+1, err)
		}
		px, grid, err := models.Qwen35ImagePatches(rgbImage(rgb, w, h), cfg)
		if err != nil {
			return nil, fmt.Errorf("qwen-image edit: image %d: %w", i+1, err)
		}
		n := grid[1] * grid[2]
		pt, err := tensor.New(px, []int{n, len(px) / n}, p.encDev)
		if err != nil {
			return nil, err
		}
		f, err := tower.Forward(pt, [][3]int{grid})
		if err != nil {
			return nil, fmt.Errorf("qwen-image edit vision tower: image %d: %w", i+1, err)
		}
		feats, v.grids = append(feats, f), append(v.grids, grid)
	}
	if v.feats, err = ops.Concat(feats, 0); err != nil {
		return nil, err
	}
	return v, nil
}

// readQwenEditProcessor reads min / max pixels and the normalisation from
// processor/preprocessor_config.json when it is there.
func readQwenEditProcessor(dir string, c *models.Qwen35ImageConfig) error {
	raw, err := os.ReadFile(filepath.Join(dir, "preprocessor_config.json"))
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	var pc struct {
		Min  int       `json:"min_pixels"`
		Max  int       `json:"max_pixels"`
		Mean []float64 `json:"image_mean"`
		Std  []float64 `json:"image_std"`
		Size struct {
			Short int `json:"shortest_edge"`
			Long  int `json:"longest_edge"`
		} `json:"size"`
	}
	if err := json.Unmarshal(raw, &pc); err != nil {
		return fmt.Errorf("qwen-image edit preprocessor_config.json: %w", err)
	}
	if pc.Size.Short > 0 && pc.Size.Long > 0 { // what the processor reads (min / max pixels mirror it)
		c.MinPixels, c.MaxPixels = pc.Size.Short, pc.Size.Long
	} else if pc.Min > 0 && pc.Max > 0 {
		c.MinPixels, c.MaxPixels = pc.Min, pc.Max
	}
	if len(pc.Mean) == 3 && len(pc.Std) == 3 {
		c.Mean, c.Std = pc.Mean, pc.Std
	}
	return nil
}

// qwenEditPictures is what stands in front of the prompt for n images:
// "Picture i: <|vision_start|><|image_pad|><|vision_end|>" for each, or,
// for the first Qwen-Image-Edit (single), the one image's tokens unlabelled.
func qwenEditPictures(n int, single bool) string {
	const tok = "<|vision_start|><|image_pad|><|vision_end|>"
	if single {
		return tok
	}
	var b strings.Builder
	for i := range n {
		fmt.Fprintf(&b, "Picture %d: %s", i+1, tok)
	}
	return b.String()
}

// encode is _get_qwen_prompt_embeds: the templated prompt with
// qwenEditPictures in front, the pads repeated once per merged vision
// token, through the text encoder with MRoPE positions; the last layer's states without the
// template's first 64 tokens.
func (p *QwenImageEdit) encode(enc *models.Llama, prompt string, v *qwenEditVision) (*tensor.Tensor, error) {
	raw := p.Tok.Encode(fmt.Sprintf(qwenImageEditTemplate, qwenEditPictures(len(v.grids), p.Single)+prompt))
	pad := enc.Cfg.ImageTokenID
	if pad == 0 || int64(p.Tok.TokenToID("<|image_pad|>")) != pad {
		return nil, fmt.Errorf("qwen-image edit: the text encoder's image_token_id %d is not the tokenizer's <|image_pad|>", pad)
	}
	var ids []int64
	n := 0
	for _, id := range raw {
		if int64(id) != pad {
			ids = append(ids, int64(id))
			continue
		}
		if n >= len(v.grids) {
			return nil, fmt.Errorf("qwen-image edit: more <|image_pad|> in the prompt than images")
		}
		g := v.grids[n]
		for range g[0] * g[1] * g[2] / (v.merge * v.merge) {
			ids = append(ids, pad)
		}
		n++
	}
	if n != len(v.grids) {
		return nil, fmt.Errorf("qwen-image edit: %d <|image_pad|> for %d images", n, len(v.grids))
	}
	if len(ids) <= qwenImageEditDrop {
		return nil, fmt.Errorf("qwen-image edit: prompt shorter than the template")
	}
	pos, _, err := models.Qwen35RopeIndex(ids, pad, v.grids, v.merge)
	if err != nil {
		return nil, err
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, err
	}
	h, err := enc.HiddenStatesQwen3VL(x, v.feats, nil, pos, p.depth)
	if err != nil {
		return nil, err
	}
	if h, err = h.Narrow(1, qwenImageEditDrop, len(ids)-qwenImageEditDrop); err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	if h.DType() != dtype.F32 {
		if h, err = ops.Cast(h, dtype.F32); err != nil {
			return nil, err
		}
	}
	return h.To(p.Dev)
}

// imageLatents are the condition images through the VAE (resized to about
// area pixels): normalised, packed, concatenated; and their shapes in
// 2 x 2 latent patches.
func (p *QwenImageEdit) imageLatents(imgs []image.Image, area int) (*tensor.Tensor, [][3]int, error) {
	unit := p.VAE.Scale()
	C := p.VAE.Cfg.ZDim
	mean, err := tensor.New(p.VAE.Cfg.LatentsMean, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, nil, err
	}
	std, err := tensor.New(p.VAE.Cfg.LatentsStd, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, nil, err
	}
	var parts []*tensor.Tensor
	var shapes [][3]int
	for i, img := range imgs {
		b := img.Bounds()
		w, h := qwenEditSize(area, b.Dx(), b.Dy())
		rgb, err := qwenEditRGB(img, w, h)
		if err != nil {
			return nil, nil, fmt.Errorf("qwen-image edit: image %d: %w", i+1, err)
		}
		px := make([]float32, 3*h*w)
		for c := range 3 {
			for j := range h * w {
				px[c*h*w+j] = float32(rgb[j*3+c])/255*2 - 1
			}
		}
		x, err := tensor.New(px, []int{1, 3, h, w}, p.Dev)
		if err != nil {
			return nil, nil, err
		}
		z, err := p.VAE.EncodeMean(x)
		if err != nil {
			return nil, nil, fmt.Errorf("qwen-image edit vae: image %d: %w", i+1, err)
		}
		if z, err = ops.Sub(z, mean); err != nil {
			return nil, nil, err
		}
		if z, err = ops.Div(z, std); err != nil {
			return nil, nil, err
		}
		if z, err = packLatents(z); err != nil {
			return nil, nil, err
		}
		parts = append(parts, z)
		shapes = append(shapes, [3]int{1, h / unit / 2, w / unit / 2})
	}
	all, err := ops.Concat(parts, 1)
	return all, shapes, err
}

// guide is true CFG with the norm rescale: c = neg + s·(cond − neg), then
// c · |cond| / |c| per token.
func qwenEditGuide(cond, neg *tensor.Tensor, s float32) (*tensor.Tensor, error) {
	c, err := cfgCombine(neg, cond, s)
	if err != nil {
		return nil, err
	}
	norm := func(x *tensor.Tensor) (*tensor.Tensor, error) { // sqrt of the sum of squares over the last axis
		sq, err := ops.Mul(x, x)
		if err != nil {
			return nil, err
		}
		if sq, err = ops.Sum(sq, ops.ReduceOptions{Axes: []int{x.Rank() - 1}, KeepDims: true}); err != nil {
			return nil, err
		}
		return ops.Sqrt(sq)
	}
	nc, err := norm(cond)
	if err != nil {
		return nil, err
	}
	nn, err := norm(c)
	if err != nil {
		return nil, err
	}
	r, err := ops.Div(nc, nn)
	if err != nil {
		return nil, err
	}
	return ops.Mul(c, r)
}

// Generate runs one edit.
func (p *QwenImageEdit) Generate(o QwenImageEditOptions) (*QwenImageEditResult, error) {
	if n := len(o.Images); n == 0 || n > 3 {
		return nil, fmt.Errorf("qwen-image edit: %d condition images, want 1 to 3", n)
	}
	if p.Single && len(o.Images) != 1 {
		return nil, fmt.Errorf("qwen-image edit: Qwen-Image-Edit (QwenImageEditPipeline) edits one image, not %d (2509 / 2511 take up to 3)", len(o.Images))
	}
	if o.Steps == 0 {
		o.Steps = 40
	}
	if o.TrueCFG == 0 {
		o.TrueCFG = 4
	}
	if o.VAEArea == 0 {
		o.VAEArea = 1024 * 1024
	}
	if o.ConditionArea == 0 {
		o.ConditionArea = 384 * 384
		if p.Single { // the vision tower sees the VAE's image
			o.ConditionArea = o.VAEArea
		}
	}
	if o.Negative == "" {
		o.Negative = " "
	}
	last := o.Images[len(o.Images)-1].Bounds()
	if last.Empty() {
		return nil, fmt.Errorf("qwen-image edit: image %d is empty", len(o.Images))
	}
	dw, dh := qwenEditSize(1024*1024, last.Dx(), last.Dy())
	if o.Width == 0 {
		o.Width = dw
	}
	if o.Height == 0 {
		o.Height = dh
	}
	unit := p.VAE.Scale()
	o.Width, o.Height = o.Width/(2*unit)*(2*unit), o.Height/(2*unit)*(2*unit)
	if o.Width == 0 || o.Height == 0 {
		return nil, fmt.Errorf("qwen-image edit: the size is below %d pixels", 2*unit)
	}
	pt := newPhaseTimer()
	cfg := o.TrueCFG > 1

	// Prompts: the vision tower, then the text encoder, each freed after.
	vis, err := p.see(o.Images, o.ConditionArea)
	if err != nil {
		return nil, err
	}
	releaseMemory()
	pt.mark("vision tower", vis.feats)
	var enc *models.Llama
	if err := store16(p.opts.Storage16, false, func() (err error) {
		enc, err = models.LoadCausalLMFromHFOpts(p.sub("text_encoder"), p.encDev, dtype.F32, models.CausalLMOptions{Layers: p.depth, Stream: p.opts.StreamEncoder})
		return
	}); err != nil {
		return nil, fmt.Errorf("qwen-image edit text_encoder: %w", err)
	}
	res := &QwenImageEditResult{}
	if res.Embeds, err = p.encode(enc, o.Prompt, vis); err != nil {
		return nil, err
	}
	if cfg {
		if res.NegEmb, err = p.encode(enc, o.Negative, vis); err != nil {
			return nil, err
		}
	}
	enc, vis = nil, nil
	releaseMemory()
	pt.mark("text encoder", res.Embeds)

	cond, condShapes, err := p.imageLatents(o.Images, o.VAEArea)
	if err != nil {
		return nil, err
	}
	pt.mark("vae encode", cond)
	var tr *models.QwenImageTransformer
	if err := store16(p.opts.Storage16, p.opts.Mixed16, func() (err error) {
		lo := models.FluxTransformerLoadOptions{KeepFP8: p.opts.KeepFP8, Stream: p.opts.Stream, Slots: p.opts.Slots}
		src := p.sub("transformer")
		if st, serr := os.Stat(src); serr == nil && !st.IsDir() { // one .safetensors (lightx2v's scaled FP8): the repo's config
			tr, err = models.LoadQwenImageTransformerFile(filepath.Join(p.dir, "transformer"), src, p.Dev, lo)
		} else {
			tr, err = models.LoadQwenImageTransformer(src, p.Dev, lo)
		}
		return
	}); err != nil {
		return nil, fmt.Errorf("qwen-image edit transformer: %w", err)
	}
	if err := applyLoadedLoras(tr.Flux, p.opts.Loras, &p.loras, models.LoadQwenImageEditLoRA); err != nil {
		return nil, fmt.Errorf("qwen-image edit: %w", err)
	}
	pt.mark("load transformer", nil)
	C := p.VAE.Cfg.ZDim
	if tr.Cfg.InChannels != 4*C {
		return nil, fmt.Errorf("qwen-image edit: transformer in_channels %d for a %d-channel VAE", tr.Cfg.InChannels, C)
	}
	h, w := o.Height/unit, o.Width/unit
	S := (h / 2) * (w / 2)
	x := o.Latents
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		noise := make([]float32, C*h*w)
		for i := range noise {
			noise[i] = float32(rng.NormFloat64())
		}
		z, err := tensor.New(noise, []int{1, C, h, w}, p.Dev)
		if err != nil {
			return nil, err
		}
		if x, err = packLatents(z); err != nil {
			return nil, err
		}
	}
	if x.Rank() != 3 || x.Dim(1) != S || x.Dim(2) != 4*C {
		return nil, fmt.Errorf("qwen-image edit: latents %v, want (1, %d, %d)", x.Shape(), S, 4*C)
	}
	shapes := append([][3]int{{1, h / 2, w / 2}}, condShapes...)
	sch := *p.Scheduler
	if o.Shift > 0 {
		sch.UseDynamicShifting, sch.BaseShift, sch.MaxShift = true, math.Log(o.Shift), math.Log(o.Shift)
	}
	if o.NoShiftTerminal {
		sch.ShiftTerminal = nil
	}
	res.Sigmas = sch.Sigmas(o.Steps, S)
	velocity := func(in *tensor.Tensor, text *tensor.Tensor, t float32) (*tensor.Tensor, error) {
		v, err := tr.Forward(models.QwenImageInputs{Image: in, Shapes: shapes, Text: text, Timestep: t})
		if err != nil {
			return nil, err
		}
		if v, err = v.Narrow(1, 0, S); err != nil {
			return nil, err
		}
		return v.Contiguous()
	}
	for i := range o.Steps {
		t := (res.Sigmas[i] * 1000) / 1000
		endProfile := stepProfile(i, p.Dev)
		in, err := ops.Concat([]*tensor.Tensor{x, cond}, 1)
		if err != nil {
			return nil, err
		}
		v, err := velocity(in, res.Embeds, t)
		if err != nil {
			return nil, fmt.Errorf("qwen-image edit step %d: %w", i, err)
		}
		if cfg {
			nv, err := velocity(in, res.NegEmb, t)
			if err != nil {
				return nil, fmt.Errorf("qwen-image edit step %d (negative): %w", i, err)
			}
			if v, err = qwenEditGuide(v, nv, o.TrueCFG); err != nil {
				return nil, err
			}
		}
		dt, err := tensor.New([]float32{res.Sigmas[i+1] - res.Sigmas[i]}, []int{1}, p.Dev)
		if err != nil {
			return nil, err
		}
		d, err := ops.Mul(v, dt)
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
	tr = nil
	releaseMemory()
	// Unpack, de-normalise, decode.
	z, err := x.Reshape(1, h/2, w/2, C, 2, 2)
	if err != nil {
		return nil, err
	}
	if z, err = z.Permute(0, 3, 1, 4, 2, 5); err != nil {
		return nil, err
	}
	if z, err = z.Contiguous(); err != nil {
		return nil, err
	}
	if z, err = z.Reshape(1, C, h, w); err != nil {
		return nil, err
	}
	std, err := tensor.New(p.VAE.Cfg.LatentsStd, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	mean, err := tensor.New(p.VAE.Cfg.LatentsMean, []int{1, C, 1, 1}, p.Dev)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Mul(z, std); err != nil {
		return nil, err
	}
	if z, err = ops.Add(z, mean); err != nil {
		return nil, err
	}
	img, err := decodeVAE(p.VAE.Decode, z, 0, nil)
	if err != nil {
		return nil, err
	}
	if res.Image, err = toUnitRange(img); err != nil {
		return nil, err
	}
	pt.mark("vae decode", res.Image)
	return res, nil
}
