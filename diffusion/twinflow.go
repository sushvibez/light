package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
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

// TwinFlowQwenImage is TwinFlow-Qwen-Image (inclusionAI/TwinFlow): Qwen-Image
// trained for 1 to 4 steps with self-adversarial flows. The Qwen-Image
// pipeline's text encoder (Qwen2.5-VL, last-layer states without the 34
// template tokens), the Qwen-Image MMDiT with a second timestep embedder
// (temb = emb(t) + emb2(tt)·(t − tt), tt = 0 when sampling) and VAE, and
// the repo's UnifiedSampler (UCGM-S, first order): at each t the model's
// velocity F gives x̂ = x − t·F and ẑ = x + (1 − t)·F, and the next state
// is (1 − t')·x̂ + t'·(√(1 − s)·ẑ + √s·ε) with fresh noise ε (s = 1 by
// default); the last step returns x̂. No CFG.
type TwinFlowQwenImage struct {
	Tok tokenizer.Tokenizer
	VAE *models.QwenImageVAE
	Dev device.Device

	encDev device.Device
	dir    string
	opts   TwinFlowLoadOptions
	depth  int
}

// TwinFlowLoadOptions adjust LoadTwinFlowQwenImage.
type TwinFlowLoadOptions struct {
	// TokenizerJSON overrides the tokenizer (the repo ships vocab.json and
	// merges.txt only; the default is Qwen2.5-VL-7B-Instruct's tokenizer.json,
	// the same vocabulary).
	TokenizerJSON string
	EncoderDevice device.Device // the text encoder's device (nil: dev)
	Storage16     bool          // BF16 weight storage for the text encoder and transformer
	Mixed16       bool          // BF16 transformer GEMMs on CUDA (needs Storage16)
	Stream        bool          // build the transformer's blocks per pass (Slots held)
	Slots         int
	StreamEncoder bool
}

// TwinFlowOptions control one image.
type TwinFlowOptions struct {
	Prompt string
	// Steps is the number of model evaluations (default 2; the repo's
	// configs are 2 and 4).
	Steps int
	// Gap is rfba_gap_steps: the schedule runs t from 1 − Gap[0] down to
	// Gap[1], then 0 (default 0.001 and 0.6 for 2 steps, 0.5 otherwise).
	Gap [2]float64
	// Stochastic is stochast_ratio s (default 1: each step restarts from
	// fresh noise; below 0 means 0).
	Stochastic float64
	// Width and Height default to 1024 and are rounded down to a multiple of 16.
	Width, Height int
	Seed          uint64
	Latents       *tensor.Tensor // packed initial noise (1, h/2·w/2, 4·z_dim), to match a reference run
	// Draws, when set, gives step i's fresh noise (packed like Latents).
	Draws  func(i int) (*tensor.Tensor, error)
	OnStep func(step int, t float32, xhat *tensor.Tensor)
}

// TwinFlowResult is an image and what produced it.
type TwinFlowResult struct {
	Image  *tensor.Tensor // (1, 3, H, W) in [0, 1], on the CPU
	Embeds *tensor.Tensor // the prompt states (1, L, D)
	Times  []float64      // the schedule, ending in 0
}

const qwenImageTemplate = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"

const qwenImageDrop = 34 // the template's tokens in front of the user text

// twinFlowSub is the pipeline's folder inside inclusionAI/TwinFlow.
const twinFlowSub = "TwinFlow-Qwen-Image-v1.0/TwinFlow-Qwen-Image"

// IsTwinFlow reports whether repo names TwinFlow-Qwen-Image.
func IsTwinFlow(repo string) bool {
	r := strings.ToLower(strings.TrimRight(filepath.ToSlash(repo), "/"))
	return r == "inclusionai/twinflow" || strings.Contains(r, "twinflow-qwen-image")
}

// twinFlowFiles downloads the pipeline folder of inclusionAI/TwinFlow (its
// root model_index.json is empty) and returns its local path; a local
// folder is used as it is.
func twinFlowFiles(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	prefix := twinFlowSub + "/"
	dir := ""
	for _, f := range files {
		if !strings.HasPrefix(f.Name, prefix) || strings.HasSuffix(f.Name, "README.md") || strings.HasSuffix(f.Name, "LICENSE") {
			continue
		}
		path, err := hub.Download(repo, "main", f.Name)
		if err != nil {
			return "", fmt.Errorf("twinflow: %s: %w", f.Name, err)
		}
		if f.Name == prefix+"model_index.json" {
			dir = filepath.Dir(path)
		}
	}
	if dir == "" {
		return "", fmt.Errorf("twinflow: %s has no %s/model_index.json", repo, twinFlowSub)
	}
	return dir, nil
}

// LoadTwinFlowQwenImage opens TwinFlow-Qwen-Image (inclusionAI/TwinFlow or
// a QwenImagePipeline folder with the second time embedder): tokenizer and
// VAE now; the text encoder and transformer load per image.
func LoadTwinFlowQwenImage(repo string, dev device.Device, o TwinFlowLoadOptions) (*TwinFlowQwenImage, error) {
	dir, err := twinFlowFiles(repo)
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
	if idx.Class != "QwenImagePipeline" {
		return nil, fmt.Errorf("twinflow: %s is a %q, not a QwenImagePipeline", repo, idx.Class)
	}
	p := &TwinFlowQwenImage{dir: dir, opts: o, Dev: dev, encDev: dev}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if p.depth, err = models.HFNumLayers(filepath.Join(dir, "text_encoder")); err != nil {
		return nil, fmt.Errorf("twinflow text_encoder: %w", err)
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = filepath.Join(dir, "tokenizer", "tokenizer.json")
		if _, err := os.Stat(tj); err != nil {
			if tj, err = hub.Download("Qwen/Qwen2.5-VL-7B-Instruct", "main", "tokenizer.json"); err != nil {
				return nil, fmt.Errorf("twinflow tokenizer: %w", err)
			}
		}
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("twinflow tokenizer: %w", err)
	}
	if p.VAE, err = models.LoadQwenImageVAE(filepath.Join(dir, "vae"), dev); err != nil {
		return nil, fmt.Errorf("twinflow vae: %w", err)
	}
	return p, nil
}

// PromptIDs are the text encoder's input ids for a prompt (the template
// included).
func (p *TwinFlowQwenImage) PromptIDs(prompt string) []int64 {
	raw := p.Tok.Encode(fmt.Sprintf(qwenImageTemplate, prompt))
	ids := make([]int64, len(raw))
	for i, id := range raw {
		ids[i] = int64(id)
	}
	return ids
}

// encode is the prompt's last-layer states without the template's tokens.
func (p *TwinFlowQwenImage) encode(enc *models.Llama, prompt string) (*tensor.Tensor, error) {
	ids := p.PromptIDs(prompt)
	if len(ids) <= qwenImageDrop {
		return nil, fmt.Errorf("twinflow: prompt shorter than the template")
	}
	var pos [3][]int64
	for a := range pos {
		pos[a] = make([]int64, len(ids))
		for i := range ids {
			pos[a][i] = int64(i)
		}
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, err
	}
	h, err := enc.HiddenStatesQwen3VL(x, nil, nil, pos, p.depth)
	if err != nil {
		return nil, err
	}
	if h, err = h.Narrow(1, qwenImageDrop, len(ids)-qwenImageDrop); err != nil {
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

// TwinFlowTimes is UnifiedSampler's schedule (first order, no Kumaraswamy
// warp): steps times from 1 − gap[0] to gap[1], then 0.
func TwinFlowTimes(steps int, gap [2]float64) []float64 {
	n := steps
	if gap[1] == 0 {
		n++
	}
	ts := make([]float64, 0, steps+1)
	for i := range n {
		u := gap[0]
		if n > 1 {
			u += (1 - gap[1] - gap[0]) * float64(i) / float64(n-1)
		}
		ts = append(ts, 1-u)
	}
	if gap[1] == 0 {
		ts = ts[:len(ts)-1]
	}
	return append(ts, 0)
}

// scaled is a·x + b·y (y may be nil).
func twinFlowMix(x *tensor.Tensor, a float64, y *tensor.Tensor, b float64) (*tensor.Tensor, error) {
	dev := x.Device()
	ka, err := tensor.New([]float32{float32(a)}, []int{1}, dev)
	if err != nil {
		return nil, err
	}
	out, err := ops.Mul(x, ka)
	if err != nil || y == nil {
		return out, err
	}
	kb, err := tensor.New([]float32{float32(b)}, []int{1}, dev)
	if err != nil {
		return nil, err
	}
	yb, err := ops.Mul(y, kb)
	if err != nil {
		return nil, err
	}
	return ops.Add(out, yb)
}

// Generate makes one image.
func (p *TwinFlowQwenImage) Generate(o TwinFlowOptions) (*TwinFlowResult, error) {
	if o.Steps == 0 {
		o.Steps = 2
	}
	if o.Gap == [2]float64{} {
		o.Gap = [2]float64{0.001, 0.5}
		if o.Steps <= 2 {
			o.Gap[1] = 0.6
		}
	}
	if o.Stochastic == 0 {
		o.Stochastic = 1
	} else if o.Stochastic < 0 {
		o.Stochastic = 0
	}
	if o.Width == 0 {
		o.Width = 1024
	}
	if o.Height == 0 {
		o.Height = 1024
	}
	unit := p.VAE.Scale()
	o.Width, o.Height = o.Width/(2*unit)*(2*unit), o.Height/(2*unit)*(2*unit)
	if o.Width == 0 || o.Height == 0 {
		return nil, fmt.Errorf("twinflow: the size is below %d pixels", 2*unit)
	}
	pt := newPhaseTimer()
	var enc *models.Llama
	if err := store16(p.opts.Storage16, false, func() (err error) {
		enc, err = models.LoadCausalLMFromHFOpts(filepath.Join(p.dir, "text_encoder"), p.encDev, dtype.F32, models.CausalLMOptions{Layers: p.depth, Stream: p.opts.StreamEncoder})
		return
	}); err != nil {
		return nil, fmt.Errorf("twinflow text_encoder: %w", err)
	}
	res := &TwinFlowResult{}
	var err error
	if res.Embeds, err = p.encode(enc, o.Prompt); err != nil {
		return nil, err
	}
	enc = nil
	releaseMemory()
	pt.mark("text encoder", res.Embeds)
	var tr *models.QwenImageTransformer
	if err := store16(p.opts.Storage16, p.opts.Mixed16, func() (err error) {
		tr, err = models.LoadQwenImageTransformer(filepath.Join(p.dir, "transformer"), p.Dev,
			models.FluxTransformerLoadOptions{Stream: p.opts.Stream, Slots: p.opts.Slots})
		return
	}); err != nil {
		return nil, fmt.Errorf("twinflow transformer: %w", err)
	}
	if tr.Time2L1 == nil {
		return nil, fmt.Errorf("twinflow: the transformer has no time_text_embed_2 (not a TwinFlow checkpoint)")
	}
	pt.mark("load transformer", nil)
	C := p.VAE.Cfg.ZDim
	if tr.Cfg.InChannels != 4*C {
		return nil, fmt.Errorf("twinflow: transformer in_channels %d for a %d-channel VAE", tr.Cfg.InChannels, C)
	}
	h, w := o.Height/unit, o.Width/unit
	S := (h / 2) * (w / 2)
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	noise := func() (*tensor.Tensor, error) {
		v := make([]float32, C*h*w)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		z, err := tensor.New(v, []int{1, C, h, w}, p.Dev)
		if err != nil {
			return nil, err
		}
		return packLatents(z)
	}
	x := o.Latents
	if x == nil {
		if x, err = noise(); err != nil {
			return nil, err
		}
	}
	if x.Rank() != 3 || x.Dim(1) != S || x.Dim(2) != 4*C {
		return nil, fmt.Errorf("twinflow: latents %v, want (1, %d, %d)", x.Shape(), S, 4*C)
	}
	shapes := [][3]int{{1, h / 2, w / 2}}
	res.Times = TwinFlowTimes(o.Steps, o.Gap)
	for i := range len(res.Times) - 1 {
		t, tn := res.Times[i], res.Times[i+1]
		endProfile := stepProfile(i, p.Dev)
		F, err := tr.Forward(models.QwenImageInputs{Image: x, Shapes: shapes, Text: res.Embeds, Timestep: float32(t)})
		if err != nil {
			return nil, fmt.Errorf("twinflow step %d: %w", i, err)
		}
		xhat, err := twinFlowMix(x, 1, F, -float64(float32(t)))
		if err != nil {
			return nil, err
		}
		if o.OnStep != nil {
			o.OnStep(i, float32(t), xhat)
		}
		if tn == 0 {
			x = xhat
		} else {
			var eps *tensor.Tensor
			if o.Draws != nil {
				if eps, err = o.Draws(i); err == nil {
					eps, err = eps.To(p.Dev)
				}
			} else {
				eps, err = noise()
			}
			if err != nil {
				return nil, err
			}
			s := o.Stochastic
			next, err := twinFlowMix(xhat, 1-tn, eps, tn*math.Sqrt(s))
			if err != nil {
				return nil, err
			}
			if s < 1 {
				zhat, err := twinFlowMix(x, 1, F, 1-float64(float32(t)))
				if err != nil {
					return nil, err
				}
				if next, err = twinFlowMix(next, 1, zhat, tn*math.Sqrt(1-s)); err != nil {
					return nil, err
				}
			}
			x = next
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), x)
	}
	tr = nil
	releaseMemory()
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
