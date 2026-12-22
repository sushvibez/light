package diffusion

import (
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand"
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

// Kandinsky 6.0 Video (kandinskylab, MIT): text- or image-to-video with
// sound, diffusers' Kandinsky6TI2VAPipeline. The prompt goes through
// Qwen2.5-VL (last hidden state after a fixed system template, the template
// dropped) and CLIP-L (pooled); video latents (HunyuanVideo VAE, 16
// channels) and audio latents (MMAudio, 40 channels, 44.1 kHz) are denoised
// together by one transformer, the distilled checkpoints in 10 PiFlow
// steps. Image-to-video appends the image's latent as an extra frame
// (RoPE time 0, token type 1, condition mask 1).

const kandinsky6Template = "<|im_start|>system\nYou are a promt engineer. Describe the video in detail.\n" +
	"Describe how the camera moves or shakes, describe the zoom and view angle, whether it follows the objects.\n" +
	"Describe the location of the video, main characters or objects and their action.\n" +
	"Describe the dynamism of the video and presented actions.\n" +
	"Name the visual style of the video: whether it is a professional footage, user generated content, " +
	"some kind of animation, video game or scren content.\n" +
	"Describe the visual effects, postprocessing and transitions if they are presented in the video.\n" +
	"Pay attention to the order of key actions shown in the scene.<|im_end|>\n" +
	"<|im_start|>user\n%s<|im_end|>"

const (
	kandinsky6Crop   = 129 // template tokens in front of the prompt
	kandinsky6MaxLen = 1024
	// Kandinsky6Negative is the pipeline's default negative prompt (used
	// with guidance only).
	Kandinsky6Negative = "Static, 2D cartoon, cartoon, 2d animation, paintings, images, worst quality, low quality, ugly, deformed, walking backwards"
)

// Kandinsky6 is a loaded pipeline (the transformer and decoders are loaded
// in Generate, one stage at a time).
type Kandinsky6 struct {
	dir               string
	Dev               device.Device
	encDev            device.Device
	opts              Kandinsky6LoadOptions
	Tok               tokenizer.Tokenizer
	CLIPTok           *tokenizer.CLIPTokenizer
	Cfg               models.Kandinsky6Config
	Sched             *PiFlow
	depth             int
	VAETime, VAESpace int
	// AudioRate and AudioHop are the audio VAE's sample rate and samples per
	// latent frame.
	AudioRate, AudioHop int
}

// Kandinsky6LoadOptions are the load-time settings.
type Kandinsky6LoadOptions struct {
	// Storage16 keeps the transformer's (and text encoder's) large weights
	// in BF16 (F32 compute).
	Storage16 bool
	// EncoderDevice runs the text encoders elsewhere (nil: Dev).
	EncoderDevice device.Device
	// Components reads pipeline folders (component name → local folder)
	// from elsewhere; their weights are not downloaded.
	Components map[string]string
}

// Kandinsky6Options are one clip's settings.
type Kandinsky6Options struct {
	Prompt, Negative string
	Image            image.Image // first frame (nil: text-to-video)
	Width, Height    int         // multiples of 16 (default 768 x 512)
	Frames           int         // 4k+1 (default 121)
	FPS              float64     // default 24
	Steps            int         // default 10 (the distilled schedule)
	Guidance         float64     // default 1 (none)
	Seed             int64
	NoAudio          bool
	// Noise overrides the initial video (1, T, h, w, 16) and audio
	// (1, L, 40) latents (reference checks).
	Noise, AudioNoise []float32
	// OnStep sees each step's video latents (reference checks).
	OnStep func(i int, video, audio []float32)
	// Embeds, Pooled override the prompt encodings (reference checks).
	Embeds, Pooled *tensor.Tensor
}

// Kandinsky6Result is one clip.
type Kandinsky6Result struct {
	Video      *tensor.Tensor // (1, 3, F, H, W) in [0, 1], on the CPU
	Audio      []float32      // mono samples, nil without
	SampleRate int
	Embeds     *tensor.Tensor
	Pooled     *tensor.Tensor
}

// LoadKandinsky6 opens a Kandinsky 6 diffusers repo (distilled: PiFlow).
func LoadKandinsky6(repo string, dev device.Device, o Kandinsky6LoadOptions) (*Kandinsky6, error) {
	dir, err := snapshotExcept(repo, o.Components)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class     string    `json:"_class_name"`
		Scheduler [2]string `json:"scheduler"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if idx.Class != "Kandinsky6TI2VAPipeline" {
		return nil, fmt.Errorf("kandinsky6: %s is a %s, not a Kandinsky6TI2VAPipeline", repo, idx.Class)
	}
	if idx.Scheduler[1] != "PiflowScheduler" {
		return nil, fmt.Errorf("kandinsky6: only the distilled checkpoints (PiflowScheduler) are supported, %s uses %s", repo, idx.Scheduler[1])
	}
	p := &Kandinsky6{dir: dir, Dev: dev, encDev: dev, opts: o, VAETime: 4, VAESpace: 8}
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if p.Cfg, err = models.ReadKandinsky6Config(p.sub("transformer")); err != nil {
		return nil, err
	}
	if p.depth, err = models.HFNumLayers(p.sub("text_encoder")); err != nil {
		return nil, fmt.Errorf("kandinsky6 text_encoder: %w", err)
	}
	if p.Tok, err = tokenizer.Load(filepath.Join(p.sub("tokenizer"), "tokenizer.json")); err != nil {
		return nil, fmt.Errorf("kandinsky6 tokenizer: %w", err)
	}
	if p.CLIPTok, err = loadCLIPTokenizerDir(p.sub("tokenizer_2")); err != nil {
		return nil, fmt.Errorf("kandinsky6 tokenizer_2: %w", err)
	}
	var sc struct {
		Shift    float32 `json:"shift"`
		NGrid    int     `json:"n_grid"`
		Eps      float32 `json:"eps"`
		Final    float32 `json:"final_step_size_scale"`
		Substeps int     `json:"num_policy_substeps"`
	}
	sc.Shift, sc.NGrid, sc.Eps, sc.Final, sc.Substeps = 5, 10, 1e-6, 0.5, 128
	if raw, err := os.ReadFile(filepath.Join(p.sub("scheduler"), "scheduler_config.json")); err == nil {
		if err := json.Unmarshal(raw, &sc); err != nil {
			return nil, err
		}
	}
	if p.Cfg.OutVisualDim != sc.NGrid*p.Cfg.InVisualDim {
		return nil, fmt.Errorf("kandinsky6: out_visual_dim %d is not n_grid %d x %d", p.Cfg.OutVisualDim, sc.NGrid, p.Cfg.InVisualDim)
	}
	if p.Sched, err = NewPiFlowWith(10, sc.Shift, sc.NGrid, sc.Eps, sc.Final, sc.Substeps); err != nil {
		return nil, err
	}
	var ac struct {
		Rate int `json:"sample_rate"`
		Hop  int `json:"hop_length"`
		Down int `json:"downsample_factor"`
	}
	ac.Rate = 44100
	if raw, err := os.ReadFile(filepath.Join(p.sub("audio_vae"), "config.json")); err == nil {
		if err := json.Unmarshal(raw, &ac); err != nil {
			return nil, err
		}
	}
	p.AudioRate, p.AudioHop = ac.Rate, 2*ac.Hop
	if ac.Hop == 0 {
		p.AudioHop = 1024
		if ac.Down > 0 {
			p.AudioHop = ac.Down
		}
	}
	return p, nil
}

func (p *Kandinsky6) sub(s string) string {
	if d := p.opts.Components[s]; d != "" {
		return d
	}
	return filepath.Join(p.dir, s)
}

// loadCLIPTokenizerDir reads a CLIP tokenizer folder: vocab.json and
// merges.txt, or a tokenizer.json.
func loadCLIPTokenizerDir(dir string) (*tokenizer.CLIPTokenizer, error) {
	v, verr := os.Open(filepath.Join(dir, "vocab.json"))
	if verr != nil {
		return clipTokenizerFromJSON(filepath.Join(dir, "tokenizer.json"))
	}
	defer v.Close()
	m, err := os.Open(filepath.Join(dir, "merges.txt"))
	if err != nil {
		return nil, err
	}
	defer m.Close()
	return tokenizer.LoadCLIPTokenizer(v, m)
}

// clipTokenizerFromJSON builds a CLIP tokenizer from a tokenizer.json (BPE
// with the "</w>" suffix) by handing its vocab and merges to
// LoadCLIPTokenizer.
func clipTokenizerFromJSON(path string) (*tokenizer.CLIPTokenizer, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var tj struct {
		Model struct {
			Vocab  map[string]int32  `json:"vocab"`
			Merges []json.RawMessage `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &tj); err != nil {
		return nil, err
	}
	vocab, err := json.Marshal(tj.Model.Vocab)
	if err != nil {
		return nil, err
	}
	var merges strings.Builder
	for _, m := range tj.Model.Merges {
		var s string
		if json.Unmarshal(m, &s) == nil {
			merges.WriteString(s)
		} else {
			var pair []string
			if err := json.Unmarshal(m, &pair); err != nil || len(pair) != 2 {
				return nil, fmt.Errorf("clip tokenizer.json: merge %s", m)
			}
			merges.WriteString(pair[0] + " " + pair[1])
		}
		merges.WriteByte('\n')
	}
	return tokenizer.LoadCLIPTokenizer(bytes.NewReader(vocab), strings.NewReader(merges.String()))
}

// encode returns the prompt's Qwen2.5-VL states (1, N, 3584), the template
// dropped and only real tokens kept, and CLIP's pooled output (1, 768).
func (p *Kandinsky6) encode(enc *models.Llama, clip *models.CLIPText, prompt string) (*tensor.Tensor, *tensor.Tensor, error) {
	raw := p.Tok.Encode(fmt.Sprintf(kandinsky6Template, prompt))
	if len(raw) > kandinsky6MaxLen+kandinsky6Crop {
		raw = raw[:kandinsky6MaxLen+kandinsky6Crop]
	}
	if len(raw) <= kandinsky6Crop {
		return nil, nil, fmt.Errorf("kandinsky6: prompt shorter than the template")
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	pos, _, err := models.Qwen35RopeIndex(ids, -1, nil, 2)
	if err != nil {
		return nil, nil, err
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	h, err := enc.HiddenStatesQwen3VL(x, nil, nil, pos, p.depth)
	if err != nil {
		return nil, nil, err
	}
	if h, err = narrowContigD(h, 1, kandinsky6Crop, len(ids)-kandinsky6Crop); err != nil {
		return nil, nil, err
	}
	if h, err = toF32(h); err != nil {
		return nil, nil, err
	}
	if h, err = h.To(p.Dev); err != nil {
		return nil, nil, err
	}
	cids := p.CLIPTok.Encode(prompt, clip.Cfg.MaxPosition)
	c64 := make([]int64, len(cids))
	for i, v := range cids {
		c64[i] = int64(v)
	}
	ct, err := tensor.New(c64, []int{1, len(c64)}, p.encDev)
	if err != nil {
		return nil, nil, err
	}
	ch, err := clip.Forward(ct)
	if err != nil {
		return nil, nil, err
	}
	pooled, err := models.PooledCLIP(ch, [][]int32{cids})
	if err != nil {
		return nil, nil, err
	}
	if pooled, err = pooled.To(p.Dev); err != nil {
		return nil, nil, err
	}
	return h, pooled, nil
}

func narrowContigD(x *tensor.Tensor, dim, start, n int) (*tensor.Tensor, error) {
	y, err := x.Narrow(dim, start, n)
	if err != nil {
		return nil, err
	}
	return y.Contiguous()
}

func toF32(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.DType() == dtype.F32 {
		return x, nil
	}
	return ops.Cast(x, dtype.F32)
}

// imageLatent is the first frame's latent (h, w, 16), scaled: the image
// resized to cover W x H (Lanczos), centre-cropped, encoded. Light takes
// the latent distribution's mean; diffusers samples it (mean + std·noise,
// a small difference with the released VAE).
func (p *Kandinsky6) imageLatent(vae *models.HunyuanVideoVAE, img image.Image, W, H int) ([]float32, error) {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	rgb := make([]uint8, 0, 3*w*h)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			rgb = append(rgb, uint8(r>>8), uint8(g>>8), uint8(bl>>8))
		}
	}
	sw, sh := W, H
	if float64(W)/float64(H) > float64(w)/float64(h) {
		sh = h * W / w
	} else {
		sw = w * H / h
	}
	res := models.ResizeRGBLanczos(rgb, w, h, sw, sh)
	x0, y0 := sw/2-W/2, sh/2-H/2
	px := make([]float32, 3*H*W)
	for y := range H {
		for x := range W {
			sy, sx := y+y0, x+x0
			for c := range 3 {
				var v float32 = -1 // Image.new("RGB") is black outside
				if sy >= 0 && sy < sh && sx >= 0 && sx < sw {
					v = float32(res[3*(sy*sw+sx)+c])/127.5 - 1
				}
				px[(c*H+y)*W+x] = v
			}
		}
	}
	t, err := tensor.New(px, []int{1, 3, 1, H, W}, p.Dev)
	if err != nil {
		return nil, err
	}
	z, err := vae.EncodeMean(t) // (1, 16, 1, h, w)
	if err != nil {
		return nil, err
	}
	if z, err = z.To(device.CPU()); err != nil {
		return nil, err
	}
	zs := tensor.MustSlice[float32](z)
	C, hh, ww := z.Dim(1), z.Dim(3), z.Dim(4)
	out := make([]float32, hh*ww*C)
	s := float32(vae.Cfg.ScalingFactor)
	for c := range C {
		for i := range hh * ww {
			out[i*C+c] = zs[c*hh*ww+i] * s
		}
	}
	return out, nil
}

// Generate makes one clip.
func (p *Kandinsky6) Generate(o Kandinsky6Options) (*Kandinsky6Result, error) {
	if o.Width == 0 {
		o.Width = 768
	}
	if o.Height == 0 {
		o.Height = 512
	}
	if o.Frames == 0 {
		o.Frames = 121
	}
	if o.FPS == 0 {
		o.FPS = 24
	}
	if o.Steps == 0 {
		o.Steps = 10
	}
	if o.Guidance == 0 {
		o.Guidance = 1
	}
	if o.Width%16 != 0 || o.Height%16 != 0 || (o.Frames-1)%p.VAETime != 0 {
		return nil, fmt.Errorf("kandinsky6: size %dx%d (multiples of 16) and %d frames (4k+1)", o.Width, o.Height, o.Frames)
	}
	cfg := o.Guidance > 1
	if cfg && o.Negative == "" {
		o.Negative = Kandinsky6Negative
	}
	sched := p.Sched
	if o.Steps != len(sched.Raw) {
		var err error
		if sched, err = NewPiFlowWith(o.Steps, sched.Shift, sched.NGrid, sched.Eps, 0.5, sched.Substeps); err != nil {
			return nil, err
		}
	}
	res := &Kandinsky6Result{SampleRate: 44100}

	// 1. Prompts.
	var negE, negP *tensor.Tensor
	if o.Embeds != nil {
		res.Embeds, res.Pooled = o.Embeds, o.Pooled
	} else {
		var enc *models.Llama
		var clip *models.CLIPText
		if err := store16(p.opts.Storage16, false, func() (err error) {
			enc, err = models.LoadCausalLMFromHFOpts(p.sub("text_encoder"), p.encDev, dtype.F32, models.CausalLMOptions{Layers: p.depth})
			return
		}); err != nil {
			return nil, fmt.Errorf("kandinsky6 text_encoder: %w", err)
		}
		var err error
		if clip, err = models.LoadCLIPTextFromDir(p.sub("text_encoder_2"), p.encDev); err != nil {
			return nil, fmt.Errorf("kandinsky6 text_encoder_2: %w", err)
		}
		if res.Embeds, res.Pooled, err = p.encode(enc, clip, o.Prompt); err != nil {
			return nil, err
		}
		if cfg {
			if negE, negP, err = p.encode(enc, clip, o.Negative); err != nil {
				return nil, err
			}
		}
		enc, clip = nil, nil
		releaseMemory()
	}

	// 2. The image's latent (image-to-video).
	T := (o.Frames-1)/p.VAETime + 1
	h, w := o.Height/p.VAESpace, o.Width/p.VAESpace
	C := p.Cfg.InVisualDim
	var first []float32
	var vae *models.HunyuanVideoVAE
	if o.Image != nil {
		var err error
		if vae, err = models.LoadHunyuanVideoVAE(p.sub("vae"), p.Dev); err != nil {
			return nil, fmt.Errorf("kandinsky6 vae: %w", err)
		}
		if first, err = p.imageLatent(vae, o.Image, o.Width, o.Height); err != nil {
			return nil, err
		}
		vae = nil
		releaseMemory()
	}

	// 3. Noise.
	rng := rand.New(rand.NewSource(o.Seed))
	frame := h * w * C
	x := o.Noise
	if x == nil {
		x = randnF32(rng, T*frame)
	} else if len(x) != T*frame {
		return nil, fmt.Errorf("kandinsky6: noise of %d values, want %d", len(x), T*frame)
	}
	x = append([]float32(nil), x...)
	Ca := p.Cfg.InAudioDim
	var a []float32
	L := 0
	if !o.NoAudio {
		L = int(math.Ceil(float64((T-1)*p.VAETime+1) / o.FPS * float64(p.AudioRate) / float64(p.AudioHop)))
		a = o.AudioNoise
		if a == nil {
			a = randnF32(rng, L*Ca)
		} else if len(a) != L*Ca {
			return nil, fmt.Errorf("kandinsky6: audio noise of %d values, want %d", len(a), L*Ca)
		}
		a = append([]float32(nil), a...)
	}
	Tm := T
	var ropeT, types []int
	if first != nil {
		Tm = T + 1
		x = append(x, first...)
		for f := range T {
			ropeT, types = append(ropeT, f), append(types, 0)
		}
		ropeT, types = append(ropeT, 0), append(types, 1)
	}

	// 4. Sampling.
	var tr *models.Kandinsky6Transformer
	if err := store16(p.opts.Storage16, true, func() (err error) {
		tr, err = models.LoadKandinsky6Transformer(p.sub("transformer"), p.Dev)
		return
	}); err != nil {
		return nil, fmt.Errorf("kandinsky6 transformer: %w", err)
	}
	inC := C
	if p.Cfg.VisualCond {
		inC = 2*C + 1
	}
	G := sched.NGrid
	forward := func(emb, pooled *tensor.Tensor, t float32, vin []float32) ([]float32, []float32, error) {
		vt, err := tensor.New(vin, []int{1, Tm, h, w, inC}, p.Dev)
		if err != nil {
			return nil, nil, err
		}
		var at *tensor.Tensor
		if a != nil {
			if at, err = tensor.New(a, []int{1, L, Ca}, p.Dev); err != nil {
				return nil, nil, err
			}
		}
		vo, ao, err := tr.Forward(vt, at, &models.Kandinsky6Inputs{Text: emb, Pooled: pooled, T: t, RopeT: ropeT, TokenTypes: types})
		if err != nil {
			return nil, nil, err
		}
		vs, err := host(vo)
		if err != nil {
			return nil, nil, err
		}
		var as []float32
		if ao != nil {
			if as, err = host(ao); err != nil {
				return nil, nil, err
			}
		}
		return vs, as, nil
	}
	for i, t := range sched.Timesteps {
		if first != nil {
			copy(x[T*frame:], first)
		}
		vin := x
		if p.Cfg.VisualCond {
			vin = make([]float32, Tm*h*w*inC)
			for tok := range Tm * h * w {
				copy(vin[tok*inC:tok*inC+C], x[tok*C:(tok+1)*C])
				if first != nil && tok >= T*h*w {
					vin[tok*inC+2*C] = 1
				}
			}
		}
		vu, au, err := forward(res.Embeds, res.Pooled, t, vin)
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 step %d: %w", i, err)
		}
		if cfg {
			nvu, nau, err := forward(negE, negP, t, vin)
			if err != nil {
				return nil, err
			}
			g := float32(o.Guidance)
			for j := range vu {
				vu[j] = nvu[j] + g*(vu[j]-nvu[j])
			}
			for j := range au {
				au[j] = nau[j] + g*(au[j]-nau[j])
			}
		}
		if len(vu) != G*len(x) {
			return nil, fmt.Errorf("kandinsky6: transformer output %d values for %d latents", len(vu), len(x))
		}
		if err := sched.Step(vu, x, C, i); err != nil {
			return nil, err
		}
		if a != nil {
			if err := sched.Step(au, a, Ca, i); err != nil {
				return nil, err
			}
		}
		if o.OnStep != nil {
			o.OnStep(i, x[:T*frame], a)
		}
	}
	tr = nil
	releaseMemory()

	// 5. Decode.
	return p.decode(res, x[:T*frame], a, T, h, w, L)
}

// decode turns final video latents (1, T, h, w, C) and audio latents (L, Ca)
// into frames and a waveform.
func (p *Kandinsky6) decode(res *Kandinsky6Result, x, a []float32, T, h, w, L int) (*Kandinsky6Result, error) {
	C, Ca := p.Cfg.InVisualDim, p.Cfg.InAudioDim
	frame := h * w * C
	vae, err := models.LoadHunyuanVideoVAE(p.sub("vae"), p.Dev)
	if err != nil {
		return nil, fmt.Errorf("kandinsky6 vae: %w", err)
	}
	zl := make([]float32, T*frame)
	inv := float32(1 / vae.Cfg.ScalingFactor)
	for f := range T {
		for i := range h * w {
			for c := range C {
				zl[((c*T+f)*h*w)+i] = x[(f*h*w+i)*C+c] * inv
			}
		}
	}
	z, err := tensor.New(zl, []int{1, C, T, h, w}, p.Dev)
	if err != nil {
		return nil, err
	}
	v, err := vae.Decode(z)
	if err != nil {
		return nil, fmt.Errorf("kandinsky6 vae decode: %w", err)
	}
	if res.Video, err = toUnitRange(v); err != nil { // [0, 1], as SaveWanVideo and Image expect
		return nil, err
	}
	vae, v, z = nil, nil, nil
	releaseMemory()
	if a != nil {
		dec, err := models.LoadMMAudioDecoder(p.sub("audio_vae"), p.Dev)
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 audio_vae: %w", err)
		}
		voc, err := models.LoadMMAudioVocoder(p.sub("vocoder"), p.Dev)
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 vocoder: %w", err)
		}
		al := make([]float32, L*Ca)
		ai := float32(1 / dec.Scaling)
		for l := range L {
			for c := range Ca {
				al[c*L+l] = a[l*Ca+c] * ai
			}
		}
		zt, err := tensor.New(al, []int{1, Ca, L}, p.Dev)
		if err != nil {
			return nil, err
		}
		mel, err := dec.Decode(zt)
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 audio decode: %w", err)
		}
		wav, err := voc.Decode(mel)
		if err != nil {
			return nil, fmt.Errorf("kandinsky6 vocoder: %w", err)
		}
		if res.Audio, err = host(wav); err != nil {
			return nil, err
		}
		res.SampleRate = dec.SampleRate
	}
	return res, nil
}

// DecodeLatents decodes given final latents, skipping the denoising
// (reference checks: diffusers' latents through Light's decoders).
func (p *Kandinsky6) DecodeLatents(o Kandinsky6Options, video, audio []float32) (*Kandinsky6Result, error) {
	T := (o.Frames-1)/p.VAETime + 1
	h, w := o.Height/p.VAESpace, o.Width/p.VAESpace
	L := 0
	if audio != nil {
		L = len(audio) / p.Cfg.InAudioDim
	}
	return p.decode(&Kandinsky6Result{SampleRate: 44100}, video, audio, T, h, w, L)
}

func randnF32(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return v
}
