package diffusion

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// PixelGen is PixelGen (Zehong-Ma/PixelGen; weights Apache 2.0) as
// BiliSakura/PixelGen-diffusers ships it: pixel-space diffusion with no VAE,
// class to image (PixelGen-XL-16-256, ImageNet classes, 256 x 256) or text
// to image (PixelGen-XXL-16-512-t2i, Qwen3-1.7B text encoder, 512 x 512).
//
// The transformer predicts the clean image; the samplers turn that into
// the velocity (x̂ − x) / max(1 − t, t_eps) and integrate t from 0 (noise)
// to 1 with PixelGen's own solvers: Heun (exact, 50 steps) for class to
// image, Adams (Lagrange order 2, 25 steps) for text to image, Euler on
// request. The image is the result clamped to [-1, 1] and mapped to [0, 1].
type PixelGen struct {
	Transformer *models.PixelGen
	TextEncoder *models.Llama // Qwen3; nil for class to image
	Tok         tokenizer.Tokenizer
	// PadID is the text encoder's padding token (the tokenizer's
	// pad_token, <|endoftext|> for Qwen3).
	PadID int64
	// Labels are the ImageNet class names (model_index.json id2label).
	Labels    map[int]string
	Scheduler PixelGenScheduler
	Dev       device.Device
	encDev    device.Device
}

// PixelGenScheduler is the scheduler folder's PixelGenScheduler config.
type PixelGenScheduler struct {
	Solver    string  `json:"solver"` // heun, euler or adam_lm
	Timeshift float64 `json:"timeshift"`
	TEps      float64 `json:"t_eps"`
	Order     int     `json:"adam_lm_order"`
}

// PixelGenLoadOptions adjust LoadPixelGen.
type PixelGenLoadOptions struct {
	// Storage16 stores the transformer's linears and the text encoder at
	// BF16 (PixelGen runs bf16-mixed).
	Storage16 bool
	// EncoderDevice runs the text encoder elsewhere (nil: dev).
	EncoderDevice device.Device
}

// IsPixelGen reports whether repo names a PixelGen pipeline: a folder with
// a PixelGen model_index.json, or a Hub path such as
// BiliSakura/PixelGen-diffusers/PixelGen-XL-16-256.
func IsPixelGen(repo string) bool {
	if raw, err := os.ReadFile(filepath.Join(repo, "model_index.json")); err == nil {
		return strings.Contains(string(raw), "PixelGenC2IPipeline") || strings.Contains(string(raw), "PixelGenT2IPipeline")
	}
	return strings.Contains(strings.ToLower(filepath.ToSlash(repo)), "pixelgen-diffusers")
}

// pixelGenFiles returns the local pipeline folder: repo itself when it is
// a directory, else the files of the Hub repo's subfolder (org/repo/sub;
// with org/repo alone, the class-to-image PixelGen-XL-16-256), without
// the remote code and caches.
func pixelGenFiles(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	parts := strings.Split(strings.Trim(filepath.ToSlash(repo), "/"), "/")
	if len(parts) < 2 {
		return "", fmt.Errorf("pixelgen: %q is neither a folder nor a Hub repo", repo)
	}
	id, sub := parts[0]+"/"+parts[1], strings.Join(parts[2:], "/")
	if sub == "" {
		sub = "PixelGen-XL-16-256"
	}
	files, err := hub.ListFiles(id, "main")
	if err != nil {
		return "", err
	}
	var idx string
	for _, f := range files {
		rel, ok := strings.CutPrefix(f.Name, sub+"/")
		if !ok || strings.Contains(rel, "__pycache__") || strings.HasSuffix(rel, ".py") || strings.HasSuffix(rel, ".png") {
			continue
		}
		p, err := hub.Download(id, "main", f.Name)
		if err != nil {
			return "", err
		}
		if rel == "model_index.json" {
			idx = p
		}
	}
	if idx == "" {
		return "", fmt.Errorf("pixelgen: %s has no %s/model_index.json", id, sub)
	}
	return filepath.Dir(idx), nil
}

// LoadPixelGen loads a PixelGen pipeline folder or Hub path onto dev.
func LoadPixelGen(repo string, dev device.Device, o PixelGenLoadOptions) (*PixelGen, error) {
	dir, err := pixelGenFiles(repo)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class    []string          `json:"_class_name"`
		ID2Label map[string]string `json:"id2label"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("pixelgen model_index.json: %w", err)
	}
	cls := ""
	if len(idx.Class) > 0 {
		cls = idx.Class[len(idx.Class)-1]
	}
	if cls != "PixelGenC2IPipeline" && cls != "PixelGenT2IPipeline" {
		return nil, fmt.Errorf("pixelgen: %s is a %q, not a PixelGen pipeline", repo, cls)
	}
	p := &PixelGen{Dev: dev, encDev: dev, Labels: map[int]string{}}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	for k, v := range idx.ID2Label {
		if i, err := strconv.Atoi(k); err == nil {
			p.Labels[i] = v
		}
	}
	if p.Transformer, err = models.LoadPixelGen(filepath.Join(dir, "transformer"), dev); err != nil {
		return nil, err
	}
	if o.Storage16 {
		if err := p.Transformer.Use16(); err != nil {
			return nil, err
		}
	}
	if p.Transformer.Text != (cls == "PixelGenT2IPipeline") {
		return nil, fmt.Errorf("pixelgen: a %s with a transformer for the other task", cls)
	}
	p.Scheduler = PixelGenScheduler{Solver: "heun", Timeshift: 2, TEps: 0.05, Order: 2}
	if p.Transformer.Text {
		p.Scheduler = PixelGenScheduler{Solver: "adam_lm", Timeshift: 3, TEps: 0.05, Order: 2}
	}
	if raw, err := os.ReadFile(filepath.Join(dir, "scheduler", "scheduler_config.json")); err == nil {
		if err := json.Unmarshal(raw, &p.Scheduler); err != nil {
			return nil, fmt.Errorf("pixelgen scheduler: %w", err)
		}
	}
	if !p.Transformer.Text {
		return p, nil
	}
	load := func(f func() error) error {
		if o.Storage16 {
			return nn.WithWeightStorage16(dtype.BF16, f)
		}
		return f()
	}
	if err := load(func() (err error) {
		p.TextEncoder, err = models.LoadCausalLMFromHF(filepath.Join(dir, "text_encoder"), p.encDev, dtype.F32)
		return
	}); err != nil {
		return nil, fmt.Errorf("pixelgen text_encoder: %w", err)
	}
	tj := filepath.Join(dir, "tokenizer", "tokenizer.json")
	if _, err := os.Stat(tj); err == nil {
		if p.Tok, err = tokenizer.Load(tj); err != nil {
			return nil, fmt.Errorf("pixelgen tokenizer: %w", err)
		}
		pad := "<|endoftext|>"
		if raw, err := os.ReadFile(filepath.Join(dir, "tokenizer", "tokenizer_config.json")); err == nil {
			var tc struct {
				Pad any `json:"pad_token"`
			}
			if json.Unmarshal(raw, &tc) == nil {
				switch v := tc.Pad.(type) {
				case string:
					pad = v
				case map[string]any:
					if s, ok := v["content"].(string); ok {
						pad = s
					}
				}
			}
		}
		if id := p.Tok.TokenToID(pad); id >= 0 {
			p.PadID = int64(id)
		} else {
			return nil, fmt.Errorf("pixelgen tokenizer: no pad token %q", pad)
		}
	}
	return p, nil
}

// PixelGenOptions control one generation.
type PixelGenOptions struct {
	// Class is the ImageNet class (class to image); ClassName, when set,
	// picks it by name instead (an exact label, or the first label
	// containing it).
	Class     int
	ClassName string
	// Prompt and NegativePrompt (text to image); PromptIDs / NegativeIDs,
	// when set, are the token ids instead (no tokenizer needed).
	Prompt, NegativePrompt   string
	PromptIDs, NegativeIDs   []int64
	Steps                    int     // default 50 (class) / 25 (text)
	Guidance                 float64 // CFG scale; default 2.25 (class) / 4 (text); <= 1 off
	GuidanceMin, GuidanceMax float64 // guidance interval of t; default [0.1, 0.9] (class) / [0, 1] (text)
	Solver                   string  // heun, euler or adam_lm; default the scheduler's
	Timeshift                float64 // default the scheduler's
	NoiseScale               float64 // default 1
	Seed                     uint64
	// Noise, when set, is the initial unit noise (1, 3, S, S).
	Noise *tensor.Tensor
	// OnStep sees each step's state.
	OnStep func(step int, t float32, x *tensor.Tensor)
}

// ResolveClass returns the class id for a name: an id, an exact label
// (or one of its comma-separated synonyms), else the first label (by id)
// containing it, case ignored.
func (p *PixelGen) ResolveClass(name string) (int, error) {
	if i, err := strconv.Atoi(strings.TrimSpace(name)); err == nil {
		return i, nil
	}
	want := strings.ToLower(strings.TrimSpace(name))
	ids := make([]int, 0, len(p.Labels))
	for i := range p.Labels {
		ids = append(ids, i)
	}
	sort.Ints(ids)
	for _, i := range ids {
		for _, s := range strings.Split(p.Labels[i], ",") {
			if strings.ToLower(strings.TrimSpace(s)) == want {
				return i, nil
			}
		}
	}
	for _, i := range ids {
		if strings.Contains(strings.ToLower(p.Labels[i]), want) {
			return i, nil
		}
	}
	return 0, fmt.Errorf("pixelgen: no ImageNet class matches %q", name)
}

// EncodeIDs returns the text features (1, L, TextEmbedDim) for token ids:
// the Qwen3 last hidden states (final norm applied) of the ids padded with
// PadID to the model's TextMaxLen (truncated beyond), the padding masked
// as keys, as PixelGen's Qwen3TextEncoder does.
func (p *PixelGen) EncodeIDs(ids []int64) (*tensor.Tensor, error) {
	if p.TextEncoder == nil {
		return nil, fmt.Errorf("pixelgen: no text encoder")
	}
	L, E := p.Transformer.Cfg.TextMaxLen, p.Transformer.Cfg.TextEmbedDim
	if len(ids) > L {
		ids = ids[:L]
	}
	full := make([]int64, L)
	copy(full, ids)
	for i := len(ids); i < L; i++ {
		full[i] = p.PadID
	}
	x, err := tensor.New(full, []int{1, L}, p.encDev)
	if err != nil {
		return nil, err
	}
	var h *tensor.Tensor
	if len(ids) == 0 {
		h, err = p.TextEncoder.HiddenStatesNoKeys(x)
	} else {
		var hs []*tensor.Tensor
		hs, err = p.TextEncoder.HiddenStates(x, []int{p.TextEncoder.NumLayers()}, len(ids))
		if err == nil {
			h = hs[0]
		}
	}
	if err != nil {
		return nil, err
	}
	if h.DType() != dtype.F32 {
		if h, err = ops.Cast(h, dtype.F32); err != nil {
			return nil, err
		}
	}
	// Zero-pad or cut the features to the transformer's text width.
	if d := h.Dim(2); d > E {
		if h, err = h.Narrow(2, 0, E); err != nil {
			return nil, err
		}
	} else if d < E {
		if h, err = ops.Pad(h, 2, 0, E-d); err != nil {
			return nil, err
		}
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	return h.To(p.Dev)
}

func (p *PixelGen) tokenize(s string) ([]int64, error) {
	if p.Tok == nil {
		return nil, fmt.Errorf("pixelgen: no tokenizer")
	}
	raw := p.Tok.Encode(s)
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	return ids, nil
}

// pixelGenTimesteps is the samplers' grid: linspace(0, 1 − last, n) then
// 1, shifted by t / (t + (1 − t)·shift), in F32.
func pixelGenTimesteps(n int, shift float64) []float32 {
	ts := append(torchLinspace(0, float32(1-1/float64(n)), n), 1)
	s := float32(shift)
	for i, t := range ts {
		ts[i] = t / (t + (1-t)*s)
	}
	return ts
}

// torchLinspace is torch.linspace in F32: the first half counts up from
// start, the second down from end.
func torchLinspace(start, end float32, n int) []float32 {
	out := make([]float32, n)
	if n == 1 {
		out[0] = start
		return out
	}
	step := (end - start) / float32(n-1)
	for i := range n {
		if i < n/2 {
			out[i] = start + step*float32(i)
		} else {
			out[i] = end - step*float32(n-1-i)
		}
	}
	return out
}

// lagrangeCoeffs are AdamLMSampler's integration weights of the last
// order predictions for the step from ts[i] to ts[i+1].
func lagrangeCoeffs(ts []float32, i, order int) []float32 {
	order = min(order, i+1)
	s, e := ts[i], ts[i+1]
	switch order {
	case 1:
		return []float32{1}
	case 2:
		t1, t2 := ts[i-1], ts[i]
		i1 := float32(0.5) / (t1 - t2) * ((e-t2)*(e-t2) - (s-t2)*(s-t2))
		i2 := float32(0.5) / (t2 - t1) * ((e-t1)*(e-t1) - (s-t1)*(s-t1))
		sum := i1 + i2
		return []float32{i1 / sum, i2 / sum}
	default:
		t1, t2, t3 := ts[i-2], ts[i-1], ts[i]
		in := func(a, b, c float32) float32 {
			f := func(x float32) float32 {
				return float32(1.0/3)*x*x*x - float32(0.5)*(b+c)*x*x + (b*c)*x
			}
			return (f(e) - f(s)) / ((a - b) * (a - c))
		}
		i1, i2, i3 := in(t1, t2, t3), in(t2, t1, t3), in(t3, t1, t2)
		sum := i1 + i2 + i3
		return []float32{i1 / sum, i2 / sum, i3 / sum}
	}
}

// Generate runs the pipeline and returns the image (1, 3, S, S) in [0, 1]
// on the CPU.
func (p *PixelGen) Generate(o PixelGenOptions) (*tensor.Tensor, error) {
	m := p.Transformer
	text := m.Text
	if o.Steps <= 0 {
		o.Steps = 50
		if text {
			o.Steps = 25
		}
	}
	if o.Guidance == 0 {
		o.Guidance = 2.25
		if text {
			o.Guidance = 4
		}
	}
	if o.GuidanceMin == 0 && o.GuidanceMax == 0 {
		o.GuidanceMin, o.GuidanceMax = 0.1, 0.9
		if text {
			o.GuidanceMin, o.GuidanceMax = 0, 1
		}
	}
	if o.Solver == "" {
		o.Solver = p.Scheduler.Solver
	}
	if o.Timeshift == 0 {
		o.Timeshift = p.Scheduler.Timeshift
	}
	if o.NoiseScale == 0 {
		o.NoiseScale = 1
	}
	teps := p.Scheduler.TEps
	if teps == 0 {
		teps = 0.05
	}
	cfg := o.Guidance > 1
	// Conditioning.
	var forward func(x *tensor.Tensor, t float32, cond bool) (*tensor.Tensor, error)
	if text {
		ids, neg := o.PromptIDs, o.NegativeIDs
		var err error
		if ids == nil {
			if ids, err = p.tokenize(o.Prompt); err != nil {
				return nil, err
			}
		}
		if neg == nil && cfg {
			if neg, err = p.tokenize(o.NegativePrompt); err != nil {
				return nil, err
			}
		}
		yc, err := p.EncodeIDs(ids)
		if err != nil {
			return nil, err
		}
		var yu *tensor.Tensor
		if cfg {
			if yu, err = p.EncodeIDs(neg); err != nil {
				return nil, err
			}
		}
		forward = func(x *tensor.Tensor, t float32, cond bool) (*tensor.Tensor, error) {
			if cond {
				return m.ForwardText(x, []float32{t}, yc)
			}
			return m.ForwardText(x, []float32{t}, yu)
		}
	} else {
		c := o.Class
		if o.ClassName != "" {
			var err error
			if c, err = p.ResolveClass(o.ClassName); err != nil {
				return nil, err
			}
		}
		if c < 0 || c >= m.Cfg.NumClasses {
			return nil, fmt.Errorf("pixelgen: class %d out of range 0..%d", c, m.Cfg.NumClasses-1)
		}
		forward = func(x *tensor.Tensor, t float32, cond bool) (*tensor.Tensor, error) {
			if cond {
				return m.ForwardClass(x, []float32{t}, []int{c})
			}
			return m.ForwardClass(x, []float32{t}, []int{m.Cfg.NumClasses})
		}
	}
	scalar := func(v float32) (*tensor.Tensor, error) { return tensor.New([]float32{v}, []int{1}, p.Dev) }
	// velocity is the guided (x̂ − x) / max(1 − t, t_eps); guide picks the
	// scale for this step.
	velocity := func(x *tensor.Tensor, t float32, guide bool) (*tensor.Tensor, error) {
		den := 1 - t
		if den < float32(teps) {
			den = float32(teps)
		}
		v1 := func(cond bool) (*tensor.Tensor, error) {
			xh, err := forward(x, t, cond)
			if err != nil {
				return nil, err
			}
			if xh, err = ops.Sub(xh, x); err != nil {
				return nil, err
			}
			d, _ := scalar(den)
			return ops.Div(xh, d)
		}
		vc, err := v1(true)
		if err != nil || !(cfg && guide) {
			return vc, err
		}
		vu, err := v1(false)
		if err != nil {
			return nil, err
		}
		d, err := ops.Sub(vc, vu)
		if err != nil {
			return nil, err
		}
		g, _ := scalar(float32(o.Guidance))
		if d, err = ops.Mul(d, g); err != nil {
			return nil, err
		}
		return ops.Add(vu, d)
	}
	axpy := func(x, v *tensor.Tensor, dt float32) (*tensor.Tensor, error) {
		s, _ := scalar(dt)
		u, err := ops.Mul(v, s)
		if err != nil {
			return nil, err
		}
		return ops.Add(x, u)
	}
	// Noise.
	S := m.Cfg.SampleSize
	x := o.Noise
	var err error
	if x == nil {
		rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
		n := make([]float32, 3*S*S)
		for i := range n {
			n[i] = float32(rng.NormFloat64())
		}
		if x, err = tensor.New(n, []int{1, 3, S, S}, p.Dev); err != nil {
			return nil, err
		}
	} else if x, err = x.To(p.Dev); err != nil {
		return nil, err
	}
	if x.Rank() != 4 || x.Dim(0) != 1 || x.Dim(1) != 3 || x.Dim(2) != S || x.Dim(3) != S {
		return nil, fmt.Errorf("pixelgen: noise %v, want (1, 3, %d, %d)", x.Shape(), S, S)
	}
	if o.NoiseScale != 1 {
		if x, err = ops.Affine(x, o.NoiseScale, 0); err != nil {
			return nil, err
		}
	}
	ts := pixelGenTimesteps(o.Steps, o.Timeshift)
	N := o.Steps
	switch o.Solver {
	case "heun", "euler":
		for i := range N {
			tc, tn := ts[i], ts[i+1]
			dt := tn - tc
			guide := tc > float32(o.GuidanceMin) && tc <= float32(o.GuidanceMax)
			v, err := velocity(x, tc, guide)
			if err != nil {
				return nil, fmt.Errorf("pixelgen step %d: %w", i, err)
			}
			if o.Solver == "heun" && i < N-1 {
				xh, err := axpy(x, v, dt)
				if err != nil {
					return nil, err
				}
				vh, err := velocity(xh, tn, guide)
				if err != nil {
					return nil, fmt.Errorf("pixelgen step %d: %w", i, err)
				}
				if v, err = ops.Add(v, vh); err != nil {
					return nil, err
				}
				if v, err = ops.Affine(v, 0.5, 0); err != nil {
					return nil, err
				}
			}
			if x, err = axpy(x, v, dt); err != nil {
				return nil, err
			}
			if o.OnStep != nil {
				o.OnStep(i, tc, x)
			}
		}
	case "adam_lm":
		order := p.Scheduler.Order
		if order <= 0 {
			order = 2
		}
		if order > 3 {
			return nil, fmt.Errorf("pixelgen: Adams order %d (1 to 3 supported)", order)
		}
		var preds []*tensor.Tensor
		var t float32
		for i := range N {
			guide := t > float32(o.GuidanceMin) && t < float32(o.GuidanceMax)
			v, err := velocity(x, t, guide)
			if err != nil {
				return nil, fmt.Errorf("pixelgen step %d: %w", i, err)
			}
			preds = append(preds, v)
			c := lagrangeCoeffs(ts, i, order)
			if len(preds) > len(c) {
				preds = preds[len(preds)-len(c):]
			}
			var acc *tensor.Tensor
			for j, w := range c {
				s, _ := scalar(w)
				u, err := ops.Mul(preds[j], s)
				if err != nil {
					return nil, err
				}
				if acc == nil {
					acc = u
				} else if acc, err = ops.Add(acc, u); err != nil {
					return nil, err
				}
			}
			dt := ts[i+1] - ts[i]
			if x, err = axpy(x, acc, dt); err != nil {
				return nil, err
			}
			if o.OnStep != nil {
				o.OnStep(i, t, x)
			}
			t += dt
		}
	default:
		return nil, fmt.Errorf("pixelgen: unknown solver %q (heun, euler, adam_lm)", o.Solver)
	}
	// [-1, 1] to [0, 1].
	if x, err = ops.Clamp(x, -1, 1); err != nil {
		return nil, err
	}
	if x, err = ops.Affine(x, 0.5, 0.5); err != nil {
		return nil, err
	}
	return x.To(device.CPU())
}

// Sample is Generate without the final clamp and mapping: the sampler's
// last state, (1, 3, S, S) on the CPU, to compare with a reference.
func (p *PixelGen) Sample(o PixelGenOptions) (*tensor.Tensor, error) {
	var last *tensor.Tensor
	user := o.OnStep
	o.OnStep = func(i int, t float32, x *tensor.Tensor) {
		last = x
		if user != nil {
			user(i, t, x)
		}
	}
	if _, err := p.Generate(o); err != nil {
		return nil, err
	}
	return last.To(device.CPU())
}
