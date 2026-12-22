package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Vidu S3 Editing Mini's fixed facts (engine/apps/validate_transformers.py).
const (
	ViduS3FPS        = 24
	ViduS3Resolution = 512 // backbone area preset; the output is twice the size
	viduS3MinFrames  = 9
	viduS3WanRepo    = "Wan-AI/Wan2.2-TI2V-5B"
	viduS3WanFile    = "Wan2.2_VAE.pth"
	// ViduS3TextEncoder is Vidu's text encoder (gated: accept the T5Gemma
	// terms on Hugging Face); only its encoder shards are downloaded.
	ViduS3TextEncoder = "google/t5gemma-9b-9b-prefixlm-it"
	viduS3MaxTextLen  = 4096
)

// ViduS3 is Vidu S3 Editing Mini (GensPI/Vidu-S3, Vidu S3 Community
// License): a source video, an edit prompt and one or two reference images
// in, the edited video at twice the backbone resolution out. The backbone
// edits one latent frame at a time (prefill with the references and the
// caption, then a rolling KV cache); the refiner upscales each 2x with the
// previous decoded frame, re-encoded, as its reference; LightVAE decodes as
// it goes. The prompt is encoded by T5Gemma 9B's encoder (EncodePrompt).
type ViduS3 struct {
	Dev      device.Device
	Backbone *models.ViduS3Backbone
	Refiner  *models.ViduS3Refiner
	VAE      *models.WanVAE
	// Sequential frees the backbone before the refiner is loaded (25 GB +
	// 13 GB of BF16 weights); set by LoadViduS3.
	Sequential bool

	backboneDir, refinerDir string
	textRepo                string
	text                    *models.Gemma3
	encDev                  device.Device
	storage16               bool
}

// ViduS3LoadOptions adjust LoadViduS3.
type ViduS3LoadOptions struct {
	// Storage16 keeps the linears at BF16 (as Vidu runs; on CUDA BF16
	// tensor-core GEMMs). Default F32 doubles the 38 GB.
	Storage16 bool
	// Quantized picks the backbone's W8A8 export instead of the BF16 one
	// (the refiner is W8A8 only, dequantised at load).
	Quantized bool
	// WanVAE is Wan2.2_VAE.pth (default: downloaded from
	// Wan-AI/Wan2.2-TI2V-5B, 2.8 GB); LightVAE replaces its decoder.
	WanVAE string
	// KeepLoaded holds the backbone and the refiner together.
	KeepLoaded bool
	// TextEncoder is the T5Gemma checkpoint (folder or repo; default
	// ViduS3TextEncoder) and EncoderDevice where it runs (default: the
	// pipeline's device).
	TextEncoder   string
	EncoderDevice device.Device
}

// viduS3Fetch returns the local folder of repo/sub: repo is a local
// checkout or a Hugging Face repo (GensPI/Vidu-S3), whose files under sub/
// are downloaded.
func viduS3Fetch(repo, sub string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return filepath.Join(repo, filepath.FromSlash(sub)), nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	dir := ""
	for _, f := range files {
		if !strings.HasPrefix(f.Name, sub+"/") {
			continue
		}
		p, err := hub.Download(repo, "main", f.Name)
		if err != nil {
			return "", err
		}
		if strings.Count(strings.TrimPrefix(f.Name, sub+"/"), "/") == 0 {
			dir = filepath.Dir(p)
		}
	}
	if dir == "" {
		return "", fmt.Errorf("vidu s3: %s has no %s/", repo, sub)
	}
	return dir, nil
}

// LoadViduS3 loads Editing Mini from repo (GensPI/Vidu-S3 or a local copy
// with its layout): editing-mini/backbone/{bf16,quantized},
// refiner/editing/quantized and lightvae/decoder.safetensors, plus the
// Wan2.2 VAE's encoder. The backbone and the refiner load when Edit needs
// them.
func LoadViduS3(repo string, dev device.Device, o ViduS3LoadOptions) (*ViduS3, error) {
	p := &ViduS3{Dev: dev, Sequential: !o.KeepLoaded, storage16: o.Storage16,
		textRepo: o.TextEncoder, encDev: o.EncoderDevice}
	if p.textRepo == "" {
		p.textRepo = ViduS3TextEncoder
	}
	if p.encDev == nil {
		p.encDev = dev
	}
	sub := "editing-mini/backbone/bf16"
	if o.Quantized {
		sub = "editing-mini/backbone/quantized"
	}
	var err error
	if p.backboneDir, err = viduS3Fetch(repo, sub); err != nil {
		return nil, err
	}
	if p.refinerDir, err = viduS3Fetch(repo, "refiner/editing/quantized"); err != nil {
		return nil, err
	}
	light, err := viduS3Fetch(repo, "lightvae")
	if err != nil {
		return nil, err
	}
	wan := o.WanVAE
	if wan == "" {
		if wan, err = hub.Download(viduS3WanRepo, "main", viduS3WanFile); err != nil {
			return nil, fmt.Errorf("vidu s3: %s: %w", viduS3WanFile, err)
		}
	}
	if p.VAE, err = models.LoadViduS3VAE(wan, filepath.Join(light, "decoder.safetensors"), dev); err != nil {
		return nil, err
	}
	if device.IsCUDA(dev) {
		p.VAE.SetConv16(dtype.BF16) // Vidu runs the VAE in BF16
	}
	return p, nil
}

// viduS3FetchT5Gemma returns a local T5Gemma folder: repo itself, or the
// Hub snapshot with the config, the tokenizer and the shards that hold
// encoder tensors.
func viduS3FetchT5Gemma(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	cfg, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return "", err
	}
	for _, f := range []string{"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"} {
		if _, err := hub.Download(repo, "main", f); err != nil && f == "tokenizer.json" {
			return "", err
		}
	}
	idx, err := hub.Download(repo, "main", "model.safetensors.index.json")
	if err != nil { // a single file
		if _, err := hub.Download(repo, "main", "model.safetensors"); err != nil {
			return "", err
		}
		return filepath.Dir(cfg), nil
	}
	raw, err := os.ReadFile(idx)
	if err != nil {
		return "", err
	}
	var index struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &index); err != nil {
		return "", fmt.Errorf("t5gemma index: %w", err)
	}
	shards := map[string]bool{}
	for name, file := range index.WeightMap {
		if strings.HasPrefix(name, "encoder.") || strings.HasPrefix(name, "model.encoder.") {
			shards[file] = true
		}
	}
	for f := range shards {
		if _, err := hub.Download(repo, "main", f); err != nil {
			return "", err
		}
	}
	return filepath.Dir(cfg), nil
}

// EncodePrompt runs T5Gemma's encoder on a caption (special tokens added
// by the tokenizer's template, at most 4096 tokens), returning its hidden
// states (1, L, 3584) on the host for ViduS3Options.Prompt. With
// Sequential the encoder is freed afterwards.
func (p *ViduS3) EncodePrompt(prompt string) (*tensor.Tensor, error) {
	dir, err := viduS3FetchT5Gemma(p.textRepo)
	if err != nil {
		return nil, fmt.Errorf("vidu s3 text encoder: %w", err)
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	var ids []int32
	if te, ok := tok.(tokenizer.TemplateEncoder); ok {
		ids = te.EncodeWithSpecial(prompt)
	} else {
		ids = tok.Encode(prompt)
	}
	if len(ids) > viduS3MaxTextLen {
		ids = ids[:viduS3MaxTextLen]
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("vidu s3: empty prompt")
	}
	wdt := dtype.F32
	if p.storage16 {
		wdt = dtype.BF16
	}
	if p.text == nil {
		// Vidu runs T5Gemma under transformers 4.x's sdpa attention, which
		// drops Gemma 2's attention logit softcap.
		if p.text, err = models.LoadT5GemmaEncoderOpts(dir, p.encDev, wdt, models.T5GemmaOptions{NoAttnSoftcap: true}); err != nil {
			return nil, err
		}
	}
	id64 := make([]int64, len(ids))
	for i, v := range ids {
		id64[i] = int64(v)
	}
	t, err := tensor.New(id64, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, err
	}
	h, err := models.T5GemmaEncode(p.text, t)
	if err != nil {
		return nil, err
	}
	if p.Sequential {
		p.text = nil
		defer runtime.GC()
	}
	return h.To(device.CPU())
}

func (p *ViduS3) loadBackbone() error {
	if p.Backbone != nil {
		return nil
	}
	m, err := models.LoadViduS3BackboneOpts(p.backboneDir, p.Dev, p.storage16)
	if err != nil {
		return err
	}
	p.Backbone = m
	return nil
}

func (p *ViduS3) loadRefiner() error {
	if p.Refiner != nil {
		return nil
	}
	m, err := models.LoadViduS3RefinerOpts(p.refinerDir, p.Dev, p.storage16)
	if err != nil {
		return err
	}
	p.Refiner = m
	return nil
}

// ViduS3Options is one edit.
type ViduS3Options struct {
	// Source is the clip (1, 3, F, H, W) in [-1, 1] at the backbone size
	// (multiples of 16; ViduS3Size); it is padded with its last frame to
	// at least 9 frames on the 1 + 4k grid, and the output cut back to F.
	Source *tensor.Tensor
	// References are zero to two images (1, 3, 1, h, w) in [-1, 1]
	// (ViduS3Size of each), <Image1> and <Image2> in the prompt. With
	// none, the first source frame stands in, as Vidu does for text-only
	// edits.
	References []*tensor.Tensor
	// Prompt is T5Gemma 9B's encoder output (1, L, 3584) for the caption
	// (EncodePrompt) and Mask its attention mask (nil: all rows).
	Prompt *tensor.Tensor
	Mask   []float32
	Seed   int64
	// BackboneNoise / RefinerNoise, when set, give the unit noise of chunk
	// i, (1, C, 1, h, w) and (1, C, 1, 2h, 2w) (default: seeded Go
	// generators; Vidu's torch generators are not reproduced).
	BackboneNoise, RefinerNoise func(i int) *tensor.Tensor
	// Teacher forcing, to tell one chunk's error from the drift the chunks
	// feed forward (each nil by default, or returning nil: Light's own).
	// SourceLatents / ReferenceLatents replace the VAE encodes of Source
	// and References (normalised, (1, C, T, h, w) and (1, C, 1, h', w'));
	// BackboneMid(i) is chunk i's state at the last Euler step's time whose
	// K/V the backbone's cache keeps (models.ViduS3Backbone.ChunkForced);
	// RefinerInput(i) the low-resolution frame the refiner gets for chunk
	// i, and RefinerReference(i) (i >= 1) its HR reference in place of
	// Light's re-encoded last decoded frame.
	SourceLatents                               *tensor.Tensor
	ReferenceLatents                            []*tensor.Tensor
	BackboneMid, RefinerInput, RefinerReference func(i int) *tensor.Tensor
	// Trace, when set, sees the intermediate latents: "source", "mid<i>"
	// (chunk i's state at the last Euler step), "low<i>", "refined<i>",
	// "feedback<i>"; with BackboneMid also "forced<i>", the last Euler
	// step taken from BackboneMid(i).
	Trace func(name string, t *tensor.Tensor)
	// Progress, when set, hears each stage's chunks.
	Progress func(stage string, i, n int)
}

// ViduS3Size is Vidu's editing_resolution: (height, width), multiples of
// 16, with about side² pixels and the aspect of w x h.
func ViduS3Size(side, w, h int) (int, int) {
	s := math.Sqrt(float64(side*side) / float64(w*h))
	return max(1, int(float64(h)*s/16)) * 16, max(1, int(float64(w)*s/16)) * 16
}

// ViduS3Pixels converts images (an RGBA one over white, as Vidu's
// references) to (1, 3, F, H, W) in [-1, 1], resized to w x h
// (antialiased bilinear).
func ViduS3Pixels(frames []image.Image, w, h int) (*tensor.Tensor, error) {
	F := len(frames)
	px := make([]float32, 3*F*h*w)
	for f, im := range frames {
		b := im.Bounds()
		rgba := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
		draw.Draw(rgba, rgba.Bounds(), &image.Uniform{C: color.White}, image.Point{}, draw.Src)
		draw.Draw(rgba, rgba.Bounds(), im, b.Min, draw.Over)
		src := make([]uint8, 3*b.Dx()*b.Dy())
		for i := range b.Dx() * b.Dy() {
			copy(src[3*i:3*i+3], rgba.Pix[4*i:4*i+3])
		}
		dst := src
		if b.Dx() != w || b.Dy() != h {
			dst = models.TorchResizeRGB(src, b.Dx(), b.Dy(), w, h, false)
		}
		for i := range w * h {
			for c := range 3 {
				px[(c*F+f)*h*w+i] = float32(dst[3*i+c])/127.5 - 1
			}
		}
	}
	return tensor.New(px, []int{1, 3, F, h, w}, device.CPU())
}

func viduS3Normal(rng *rand.Rand, dims ...int) (*tensor.Tensor, error) {
	n := 1
	for _, d := range dims {
		n *= d
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return tensor.New(v, dims, device.CPU())
}

// encode is Vidu's normalised VAE encode: (mean − latents_mean) / std.
func (p *ViduS3) encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	xd, err := x.To(p.Dev)
	if err != nil {
		return nil, err
	}
	if xd.DType() != dtype.F32 {
		if xd, err = ops.Cast(xd, dtype.F32); err != nil {
			return nil, err
		}
	}
	z, err := p.VAE.EncodeMean(xd)
	if err != nil {
		return nil, err
	}
	return p.VAE.NormalizeLatents(z)
}

func viduS3Frame(x *tensor.Tensor, i int) (*tensor.Tensor, error) {
	f, err := x.Narrow(2, i, 1)
	if err != nil {
		return nil, err
	}
	return f.Contiguous()
}

// Edit runs one edit and returns the video (1, 3, F, 2H, 2W) in [-1, 1].
func (p *ViduS3) Edit(o ViduS3Options) (*tensor.Tensor, error) {
	src := o.Source
	if src == nil || src.Rank() != 5 || src.Dim(0) != 1 || src.Dim(1) != 3 || src.Dim(3)%16 != 0 || src.Dim(4)%16 != 0 {
		return nil, fmt.Errorf("vidu s3: source must be (1, 3, F, H, W) with H, W multiples of 16")
	}
	if o.Prompt == nil {
		return nil, fmt.Errorf("vidu s3: no prompt hidden states")
	}
	if len(o.References) > 2 {
		return nil, fmt.Errorf("vidu s3: at most two references")
	}
	trace := func(name string, t *tensor.Tensor) {
		if o.Trace != nil {
			o.Trace(name, t)
		}
	}
	progress := func(stage string, i, n int) {
		if o.Progress != nil {
			o.Progress(stage, i, n)
		}
	}
	// The causal VAE takes a head frame and groups of four.
	F := src.Dim(2)
	n := max(viduS3MinFrames, F)
	n += ((1-n)%4 + 4) % 4
	if n > F {
		last, err := viduS3Frame(src, F-1)
		if err != nil {
			return nil, err
		}
		parts := []*tensor.Tensor{src}
		for range n - F {
			parts = append(parts, last)
		}
		if src, err = ops.Concat(parts, 2); err != nil {
			return nil, err
		}
	}
	forced := func(f func(int) *tensor.Tensor, i int) *tensor.Tensor {
		if f == nil {
			return nil
		}
		return f(i)
	}
	source := o.SourceLatents
	if source == nil {
		var err error
		if source, err = p.encode(src); err != nil {
			return nil, err
		}
	}
	trace("source", source)
	refs := o.ReferenceLatents
	if refs == nil {
		for _, r := range o.References {
			z, err := p.encode(r)
			if err != nil {
				return nil, err
			}
			refs = append(refs, z)
		}
	}
	if len(refs) == 0 {
		first, err := viduS3Frame(source, 0)
		if err != nil {
			return nil, err
		}
		refs = append(refs, first)
	}
	T, C, h, w := source.Dim(2), source.Dim(1), source.Dim(3), source.Dim(4)

	// Backbone: one latent frame a chunk.
	if err := p.loadBackbone(); err != nil {
		return nil, err
	}
	st, err := p.Backbone.Prefill(refs, o.Prompt, o.Mask)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(o.Seed))
	low := make([]*tensor.Tensor, T)
	for i := range T {
		progress("backbone", i, T)
		var noise *tensor.Tensor
		if o.BackboneNoise != nil {
			noise = o.BackboneNoise(i)
		} else if noise, err = viduS3Normal(rng, 1, C, 1, h, w); err != nil {
			return nil, err
		}
		s, err := viduS3Frame(source, i)
		if err != nil {
			return nil, err
		}
		if low[i], err = p.Backbone.ChunkForced(st, s, noise, forced(o.BackboneMid, i)); err != nil {
			return nil, fmt.Errorf("vidu s3 backbone chunk %d: %w", i, err)
		}
		if o.Trace != nil {
			mid, err := st.Mid()
			if err != nil {
				return nil, err
			}
			trace(fmt.Sprintf("mid%d", i), mid)
			if f := st.ForcedOut(); f != nil {
				trace(fmt.Sprintf("forced%d", i), f)
			}
		}
		trace(fmt.Sprintf("low%d", i), low[i])
	}
	if p.Sequential {
		p.Backbone = nil
		runtime.GC()
	}

	// Refiner + LightVAE, the last decoded frame fed back as the next
	// frame's HR reference.
	if err := p.loadRefiner(); err != nil {
		return nil, err
	}
	p.Refiner.Reset()
	dec := p.VAE.NewDecodeSession()
	var reference *tensor.Tensor
	var frames []*tensor.Tensor
	for i := range T {
		progress("refiner", i, T)
		noise := (*tensor.Tensor)(nil)
		if o.RefinerNoise != nil {
			noise = o.RefinerNoise(i)
		} else if noise, err = models.ViduS3RefinerNoise(o.Seed, i, C, 2*h, 2*w); err != nil {
			return nil, err
		}
		lr := low[i]
		if x := forced(o.RefinerInput, i); x != nil {
			lr = x
		}
		if x := forced(o.RefinerReference, i); x != nil && i > 0 {
			reference = x
		}
		refined, err := p.Refiner.Refine(lr, reference, noise)
		if err != nil {
			return nil, fmt.Errorf("vidu s3 refiner chunk %d: %w", i, err)
		}
		trace(fmt.Sprintf("refined%d", i), refined)
		z, err := p.VAE.DenormalizeLatents(refined)
		if err != nil {
			return nil, err
		}
		out, err := dec.Decode(z)
		if err != nil {
			return nil, err
		}
		frames = append(frames, out)
		if i+1 < T {
			last, err := viduS3Frame(out, out.Dim(2)-1)
			if err != nil {
				return nil, err
			}
			if reference, err = p.encode(last); err != nil {
				return nil, err
			}
			trace(fmt.Sprintf("feedback%d", i), reference)
		}
	}
	if p.Sequential {
		p.Refiner = nil
		runtime.GC()
	}
	video, err := ops.Concat(frames, 2)
	if err != nil {
		return nil, err
	}
	if video.Dim(2) > F {
		if video, err = video.Narrow(2, 0, F); err != nil {
			return nil, err
		}
		return video.Contiguous()
	}
	return video, nil
}

// SaveViduS3Video writes an edit's video ([-1, 1]) at 24 fps.
func SaveViduS3Video(path string, v *tensor.Tensor) error {
	u, err := ops.Affine(v, 0.5, 0.5)
	if err != nil {
		return err
	}
	if u, err = ops.Clamp(u, 0, 1); err != nil {
		return err
	}
	return SaveWanVideo(path, u, ViduS3FPS)
}
