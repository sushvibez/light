package diffusion

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// MatrixGame is Matrix-Game 4.0 (Skywork/Matrix-Game-4.0, code
// github.com/SkyworkAI/Matrix-Game, Apache 2.0): a streaming neural
// renderer for executable low-poly games. The game engine owns gameplay,
// physics and the keyboard / mouse; each scene's causal Wan2.2-Fun-5B-Control
// DiT re-renders the engine's clean low-poly RGB stream as a realistic one,
// one latent frame (4 video frames, the first chunk 1) at a time.
//
// Per chunk (CastleStream.push): the low-poly frames go through the Wan2.2
// VAE's streaming encoder to a 48-channel control latent; Gaussian noise is
// denoised in two steps (1000, 500 on the shift-5 grid: σ 1, 0.833), the DiT
// seeing [noisy | control | 52 zeros] and predicting the flow velocity, x0
// = x − σ·v, re-noised between steps; the clean result is run once more at
// t = 0 without control to write the KV cache; the streaming VAE decoder
// turns it into 4 frames. Every frame attends to an identity sink (the
// scene's sink image, encoded and written at position 0 at t = 0) plus the
// last 20 latent frames, the sink's keys kept a fixed distance behind
// (shooters) or ahead (racing) once the window is full. Racing shows its
// sink image as output frame 0 instead.
type MatrixGame struct {
	Transformer *models.WanTransformer
	VAE         *models.WanVAE
	Text        *Wan // UMT5 encoder and tokenizer (nil: pass prompt states to Start)
	Scene       MatrixGameScene
	Cfg         MatrixGameConfig
	Dev         device.Device
	// Noise, when set, supplies the standard normal draws (shaped (1, 48,
	// 1, h, w)) in the stream's order: each chunk's initial noise, then the
	// re-noising between its steps. Else a PCG seeded with Seed.
	Noise func(shape []int) (*tensor.Tensor, error)
	Seed  uint64
}

// MatrixGameScene is one of the release's scene profiles
// (matrix_game/configs/<scene>.json, scenes.configure_scene).
type MatrixGameScene struct {
	Name   string // castle, ancient-egypt, racing
	Folder string // the Hub folder of its weights and sink image
	Prompt string
	// FirstFrameSink: racing's sink_mode first_frame, the sink image is
	// output frame 0 (else kv_only: the sink is identity context only).
	FirstFrameSink bool
	SinkRoPE       string // fixed (shooters) or future (racing)
}

// MatrixGameScenes are the release's three scenes.
var MatrixGameScenes = map[string]MatrixGameScene{
	"castle": {Name: "castle", Folder: "fps-castle", SinkRoPE: "fixed",
		Prompt: "a third-person shooter game in a medieval castle with stone walls, towers and courtyards, stylized cartoon characters firing glowing projectiles, trees and grass, snowy mountains in the distance, realistic AAA game rendering, physically based materials, natural daylight, detailed vegetation and terrain"},
	"ancient-egypt": {Name: "ancient-egypt", Folder: "fps-egypt", SinkRoPE: "fixed",
		Prompt: "a third-person shooter game in an ancient Egyptian desert city with a great pyramid, sandstone temples and colonnades, palm trees and sand, stylized cartoon characters firing glowing projectiles, dust and haze, realistic AAA game rendering, physically based materials, natural daylight, detailed sand and stone textures"},
	"racing": {Name: "racing", Folder: "driving_game", SinkRoPE: "future", FirstFrameSink: true,
		Prompt: "Daytime city, cloudy sky. Center: player-controlled modern four-door sedan with a curved roof and a separate rear trunk, seen from behind in the foreground. Around: urban streets and multi-story buildings."},
}

// MatrixGameConfig is the inference contract (fps-castle/inference.json and
// the quality preset).
type MatrixGameConfig struct {
	// Steps are the denoising steps on the 0..1000 scale before the shift-5
	// warp (warp_steps: 1000, 500 → t 1000, 833.3); FirstSteps those of
	// the first chunk (kv_only: the first two positions). The quality
	// preset uses 1000, 500 for both, the realtime one 1000.
	Steps, FirstSteps []int
	Shift             float64 // scheduler shift (5)
	Window, Sinks     int     // the attention cache: 21 latent frames, 1 sink
	TextLen           int     // 512
	Width, Height     int     // 864 x 480
}

// MatrixGameDefaults is the quality preset.
func MatrixGameDefaults() MatrixGameConfig {
	return MatrixGameConfig{Steps: []int{1000, 500}, FirstSteps: []int{1000, 500}, Shift: 5, Window: 21, Sinks: 1,
		TextLen: 512, Width: 864, Height: 480}
}

// MatrixGameWanConfig is the scenes' DiT: Wan2.2-Fun-5B-Control's (148 input
// channels: 48 noisy, 48 control, 48 inpaint and 4 mask, the last 52 zero).
func MatrixGameWanConfig() models.WanConfig {
	qk := "rms_norm_across_heads"
	return models.WanConfig{PatchSize: []int{1, 2, 2}, NumHeads: 24, HeadDim: 128, InChannels: 148, OutChannels: 48,
		TextDim: 4096, FreqDim: 256, FFNDim: 14336, NumLayers: 30, CrossAttnNorm: true, QKNorm: &qk, Eps: 1e-6}
}

// The release's Hub repos: the scenes, and the pinned base model holding
// UMT5, its tokenizer and the Wan2.2 VAE.
const (
	MatrixGameRepo     = "Skywork/Matrix-Game-4.0"
	MatrixGameBaseRepo = "alibaba-pai/Wan2.2-Fun-5B-Control"
	MatrixGameBaseRev  = "b8bc1a65ab71d054ba4636dc0dac104aa4df2686"
)

// MatrixGameLoadOptions choose the files; empty paths are downloaded.
type MatrixGameLoadOptions struct {
	Scene      string // castle (default), ancient-egypt or racing
	Checkpoint string // the scene's model.safetensors
	BaseDir    string // a folder with models_t5_umt5-xxl-enc-bf16.pth, Wan2.2_VAE.pth, google/umt5-xxl/tokenizer.json
	Storage16  bool   // BF16 weights for the DiT and UMT5 (BF16 compute on CUDA)
	// NoText skips UMT5 (prompt states passed to Start).
	NoText bool
}

// MatrixGameFile returns a base-model file from BaseDir or the pinned Hub
// revision.
func matrixGameBase(baseDir, file string) (string, error) {
	if baseDir != "" {
		p := filepath.Join(baseDir, file)
		if _, err := os.Stat(p); err != nil {
			return "", err
		}
		return p, nil
	}
	return hub.Download(MatrixGameBaseRepo, MatrixGameBaseRev, file)
}

// MatrixGameSinkImage returns the scene's sink image path (downloaded).
func MatrixGameSinkImage(scene string) (string, error) {
	sc, ok := MatrixGameScenes[scene]
	if !ok {
		return "", fmt.Errorf("matrix-game: scene %q (castle, ancient-egypt, racing)", scene)
	}
	return hub.Download(MatrixGameRepo, "main", sc.Folder+"/sink.png")
}

// LoadMatrixGame loads a scene's DiT with UMT5 and the Wan2.2 VAE.
func LoadMatrixGame(dev device.Device, o MatrixGameLoadOptions) (*MatrixGame, error) {
	if o.Scene == "" {
		o.Scene = "castle"
	}
	sc, ok := MatrixGameScenes[o.Scene]
	if !ok {
		return nil, fmt.Errorf("matrix-game: scene %q (castle, ancient-egypt, racing)", o.Scene)
	}
	ck := o.Checkpoint
	if ck == "" {
		var err error
		if ck, err = hub.Download(MatrixGameRepo, "main", sc.Folder+"/model.safetensors"); err != nil {
			return nil, err
		}
	}
	p := &MatrixGame{Scene: sc, Cfg: MatrixGameDefaults(), Dev: dev}
	load := func(f func() error) error {
		if o.Storage16 {
			return nn.WithWeightStorage16(dtype.BF16, f)
		}
		return f()
	}
	if !o.NoText {
		tp, err := matrixGameBase(o.BaseDir, "models_t5_umt5-xxl-enc-bf16.pth")
		if err != nil {
			return nil, err
		}
		tj, err := matrixGameBase(o.BaseDir, "google/umt5-xxl/tokenizer.json")
		if err != nil {
			return nil, err
		}
		w := &Wan{Dev: dev, encDev: dev}
		if w.Tok, err = tokenizer.Load(tj); err != nil {
			return nil, fmt.Errorf("matrix-game tokenizer: %w", err)
		}
		if err := load(func() (err error) {
			w.TextEncoder, err = models.LoadT5EncoderWan(tp, dev, dtype.F32)
			return err
		}); err != nil {
			return nil, fmt.Errorf("matrix-game umt5: %w", err)
		}
		p.Text = w
	}
	cfg := MatrixGameWanConfig()
	if err := load(func() (err error) {
		p.Transformer, err = models.LoadWanTransformerOpts(ck, dev, models.WanTransformerLoadOptions{Config: &cfg})
		return err
	}); err != nil {
		return nil, fmt.Errorf("matrix-game dit: %w", err)
	}
	vp, err := matrixGameBase(o.BaseDir, "Wan2.2_VAE.pth")
	if err != nil {
		return nil, err
	}
	if p.VAE, err = models.LoadViduS3VAE(vp, "", dev); err != nil {
		return nil, fmt.Errorf("matrix-game vae: %w", err)
	}
	return p, nil
}

// EncodePrompt is the prompt's UMT5 states (1, TextLen, 4096), zero past
// its tokens; "" is the scene's caption.
func (p *MatrixGame) EncodePrompt(prompt string) (*tensor.Tensor, error) {
	if p.Text == nil {
		return nil, fmt.Errorf("matrix-game: no text encoder loaded")
	}
	if prompt == "" {
		prompt = p.Scene.Prompt
	}
	ids, err := p.Text.tokenize(prompt, p.Cfg.TextLen)
	if err != nil {
		return nil, err
	}
	return p.Text.EncodeIDs(ids, p.Cfg.TextLen)
}

// FreeText drops the text encoder (the release frees it after the fixed
// prompt is encoded).
func (p *MatrixGame) FreeText() {
	p.Text = nil
	releaseMemory()
}

// MatrixGamePixels turns images into a clip (1, 3, F, H, W) in [-1, 1],
// each resized to cover W x H with Pillow's bilinear filter and center
// cropped (preprocessing.crop_and_resize), or with Lanczos (ImageOps.fit,
// racing's first-frame sink).
func MatrixGamePixels(frames []image.Image, w, h int, lanczos bool) (*tensor.Tensor, error) {
	F := len(frames)
	px := make([]float32, 3*F*h*w)
	for f, img := range frames {
		rgb := matrixGameCrop(img, w, h, lanczos)
		for c := range 3 {
			for i := range h * w {
				px[(c*F+f)*h*w+i] = float32(rgb[i*3+c])*(2.0/255.0) - 1
			}
		}
	}
	return tensor.New(px, []int{1, 3, F, h, w}, device.CPU())
}

func matrixGameCrop(img image.Image, w, h int, lanczos bool) []uint8 {
	rgb, iw, ih := models.ImageRGB(img)
	if iw == w && ih == h {
		return rgb
	}
	scale := math.Max(float64(w)/float64(iw), float64(h)/float64(ih))
	rw, rh := int(math.RoundToEven(float64(iw)*scale)), int(math.RoundToEven(float64(ih)*scale))
	if lanczos {
		rgb = models.ResizeRGBLanczos(rgb, iw, ih, rw, rh)
	} else {
		rgb = models.ResizeRGBBilinear(rgb, iw, ih, rw, rh)
	}
	left, top := int(math.RoundToEven(float64(rw-w)/2)), int(math.RoundToEven(float64(rh-h)/2))
	out := make([]uint8, 0, w*h*3)
	for y := range h {
		out = append(out, rgb[((top+y)*rw+left)*3:((top+y)*rw+left+w)*3]...)
	}
	return out
}

// EncodeSink is encode_sink_image: one image to its normalised latent (1,
// 48, 1, h, w), encoded on its own (no streaming cache).
func (p *MatrixGame) EncodeSink(img image.Image) (*tensor.Tensor, error) {
	x, err := MatrixGamePixels([]image.Image{img}, p.Cfg.Width, p.Cfg.Height, p.Scene.FirstFrameSink)
	if err != nil {
		return nil, err
	}
	if x, err = x.To(p.Dev); err != nil {
		return nil, err
	}
	z, err := p.VAE.EncodeMean(x)
	if err != nil {
		return nil, err
	}
	return p.VAE.NormalizeLatents(z)
}

// MatrixGameTimestep is warp_steps for one step s (0 < s ≤ 1000): the
// shift-warped timestep 1000·σ, σ = k·u / (1 + (k − 1)·u), u = s / 1000.
func MatrixGameTimestep(s int, shift float64) float32 {
	u := float64(s) / 1000
	return float32(1000 * shift * u / (1 + (shift-1)*u))
}

// MatrixGameTimings are a stream's accumulated host times.
type MatrixGameTimings struct {
	Encode, DiT, Decode time.Duration
	Chunks, Frames      int
}

// MatrixGameStream is one session: the KV, cross-attention and VAE caches.
type MatrixGameStream struct {
	p     *MatrixGame
	cross *models.WanCrossKV
	kv    *models.WanWindowCache
	enc   *models.WanEncodeSession
	dec   *models.WanDecodeSession
	sink  *tensor.Tensor // racing's first-frame latent
	rng   *rand.Rand
	index int // chunks pushed
	off   int // positions before the first chunk (1: the kv_only sink)

	// Latents is the last chunk's denoised latent (1, 48, 1, h, w); Control
	// its control latent. StepHook, when set, sees every denoising step's
	// DiT input x (1, 48, 1, h, w), timestep and x0 prediction.
	Latents, Control *tensor.Tensor
	StepHook         func(chunk, step int, t float32, x, x0 *tensor.Tensor)
	// TeacherForce, when set, replaces a chunk's denoised latent before its
	// clean cache write and decode, and StepInput a step's DiT input x
	// (reference checks: the history then follows the reference's; nil
	// keeps Light's own).
	TeacherForce func(chunk int) *tensor.Tensor
	StepInput    func(chunk, step int) *tensor.Tensor
	Times        MatrixGameTimings
}

// Start begins a stream with prompt states text (1, L, 4096) and the sink
// latent (1, 48, 1, h, w; EncodeSink). A kv_only scene writes the sink to
// the cache here; racing's becomes the first chunk's output.
func (p *MatrixGame) Start(text, sink *tensor.Tensor) (*MatrixGameStream, error) {
	cfg := p.Cfg
	if sink.Rank() != 5 || sink.Dim(0) != 1 || sink.Dim(2) != 1 {
		return nil, fmt.Errorf("matrix-game: sink latent %v, want (1, z, 1, h, w)", sink.Shape())
	}
	s := &MatrixGameStream{p: p, rng: rand.New(rand.NewPCG(p.Seed, p.Seed^0x4d47))}
	var err error
	if text.Dim(1) < cfg.TextLen {
		pad, err := tensor.Zeros(dtype.F32, []int{1, cfg.TextLen - text.Dim(1), text.Dim(2)}, text.Device())
		if err != nil {
			return nil, err
		}
		if text, err = ops.Concat([]*tensor.Tensor{text, pad}, 1); err != nil {
			return nil, err
		}
	}
	if text, err = text.To(p.Dev); err != nil {
		return nil, err
	}
	if s.cross, err = p.Transformer.NewCrossKV(text); err != nil {
		return nil, err
	}
	if sink, err = sink.To(p.Dev); err != nil {
		return nil, err
	}
	ph, pw := p.Transformer.Cfg.PatchSize[1], p.Transformer.Cfg.PatchSize[2]
	fsl := (sink.Dim(3) / ph) * (sink.Dim(4) / pw)
	if s.kv, err = p.Transformer.NewWindowCache(fsl, cfg.Window, cfg.Sinks, p.Scene.SinkRoPE, p.Dev); err != nil {
		return nil, err
	}
	s.enc, s.dec = p.VAE.NewEncodeSession(), p.VAE.NewDecodeSession()
	if p.Scene.FirstFrameSink {
		s.sink = sink
		return s, nil
	}
	s.off = 1
	if _, err := s.forward(sink, nil, 0, 0); err != nil {
		return nil, err
	}
	return s, nil
}

// forward runs the DiT on latent x at timestep t and position pos with
// the control latent (nil: zeros), returning x0 = x − σ(t)·v.
func (s *MatrixGameStream) forward(x, control *tensor.Tensor, t float32, pos int) (*tensor.Tensor, error) {
	in := s.p.Transformer.Cfg.InChannels
	z := x.Dim(1)
	parts := []*tensor.Tensor{x}
	rest := in - z
	if control != nil {
		parts = append(parts, control)
		rest -= control.Dim(1)
	}
	if rest > 0 {
		zs, err := tensor.Zeros(dtype.F32, []int{1, rest, x.Dim(2), x.Dim(3), x.Dim(4)}, x.Device())
		if err != nil {
			return nil, err
		}
		parts = append(parts, zs)
	}
	xin, err := ops.Concat(parts, 1)
	if err != nil {
		return nil, err
	}
	v, err := s.p.Transformer.ForwardWindow(xin, t, s.cross, s.kv, pos)
	if err != nil {
		return nil, err
	}
	if t == 0 {
		return x, nil // σ = 0 for the clean condition frame
	}
	return axpy(x, -t/1000, v)
}

// noise is a standard normal tensor of shape on the device.
func (s *MatrixGameStream) noise(shape []int) (*tensor.Tensor, error) {
	if s.p.Noise != nil {
		n, err := s.p.Noise(shape)
		if err != nil {
			return nil, err
		}
		return n.To(s.p.Dev)
	}
	k := 1
	for _, d := range shape {
		k *= d
	}
	v := make([]float32, k)
	for i := range v {
		v[i] = float32(s.rng.NormFloat64())
	}
	return tensor.New(v, shape, s.p.Dev)
}

// Push renders the next low-poly frames (1, 3, F, H, W) in [-1, 1] — 1 on
// the first call, then 4 — and returns as many rendered frames (1, 3, F,
// H, W) in [0, 1].
func (s *MatrixGameStream) Push(frames *tensor.Tensor) (*tensor.Tensor, error) {
	p := s.p
	want := 4
	if s.index == 0 {
		want = 1
	}
	if frames.Rank() != 5 || frames.Dim(0) != 1 || frames.Dim(1) != 3 || frames.Dim(2) != want {
		return nil, fmt.Errorf("matrix-game: chunk %v, want (1, 3, %d, H, W)", frames.Shape(), want)
	}
	t0 := time.Now()
	frames, err := frames.To(p.Dev)
	if err != nil {
		return nil, err
	}
	mu, err := s.enc.Encode(frames)
	if err != nil {
		return nil, err
	}
	control, err := p.VAE.NormalizeLatents(mu)
	if err != nil {
		return nil, err
	}
	t1 := time.Now()
	pred, err := s.Step(control)
	if err != nil {
		return nil, err
	}
	t2 := time.Now()
	z, err := p.VAE.DenormalizeLatents(pred)
	if err != nil {
		return nil, err
	}
	out, err := s.dec.Decode(z)
	if err != nil {
		return nil, err
	}
	if out, err = ops.Affine(out, 0.5, 0.5); err != nil {
		return nil, err
	}
	if out.Dim(2) != want {
		return nil, fmt.Errorf("matrix-game: decoded %d frames, want %d", out.Dim(2), want)
	}
	s.Times.Encode += t1.Sub(t0)
	s.Times.DiT += t2.Sub(t1)
	s.Times.Decode += time.Since(t2)
	s.Times.Chunks++
	s.Times.Frames += want
	return out, nil
}

// Step denoises the next chunk from its control latent (1, z, 1, h, w),
// writes it to the cache and returns its latent (1, z, 1, h, w).
func (s *MatrixGameStream) Step(control *tensor.Tensor) (*tensor.Tensor, error) {
	p := s.p
	control, err := control.To(p.Dev)
	if err != nil {
		return nil, err
	}
	s.Control = control
	pos := s.index + s.off
	steps := p.Cfg.Steps
	if (p.Scene.FirstFrameSink && s.index == 0) || (!p.Scene.FirstFrameSink && pos < 2) {
		steps = p.Cfg.FirstSteps
	}
	var pred *tensor.Tensor
	if p.Scene.FirstFrameSink && s.index == 0 {
		pred = s.sink
	} else {
		x, err := s.noise(control.Shape().Dims())
		if err != nil {
			return nil, err
		}
		for k, st := range steps {
			t := MatrixGameTimestep(st, p.Cfg.Shift)
			if s.StepInput != nil {
				if r := s.StepInput(s.index, k); r != nil {
					if x, err = r.To(p.Dev); err != nil {
						return nil, err
					}
				}
			}
			if pred, err = s.forward(x, control, t, pos); err != nil {
				return nil, err
			}
			if s.StepHook != nil {
				s.StepHook(s.index, k, t, x, pred)
			}
			if k+1 < len(steps) {
				n, err := s.noise(control.Shape().Dims())
				if err != nil {
					return nil, err
				}
				sig := MatrixGameTimestep(steps[k+1], p.Cfg.Shift) / 1000
				a, err := ops.Affine(pred, float64(1-sig), 0)
				if err != nil {
					return nil, err
				}
				if x, err = axpy(a, sig, n); err != nil {
					return nil, err
				}
			}
		}
	}
	if s.TeacherForce != nil {
		if r := s.TeacherForce(s.index); r != nil {
			if pred, err = r.To(p.Dev); err != nil {
				return nil, err
			}
		}
	}
	// The clean re-run writes the frame's keys and values without control.
	if _, err := s.forward(pred, nil, 0, pos); err != nil {
		return nil, err
	}
	s.Latents = pred
	s.index++
	return pred, nil
}
