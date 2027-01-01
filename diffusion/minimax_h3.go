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
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// MiniMax-H3's fixed generation facts (diffusers' MiniMaxH3ModularPipeline).
const (
	MiniMaxH3FPS = 24
	// MiniMaxH3MaxFrames is the longest clip: the last 17n + 5 within 15 s.
	MiniMaxH3MaxFrames   = 345
	MiniMaxH3SampleRate  = 32000 // the audio VAE's; read from its config when loaded
	minimaxH3AudioRate   = 40    // audio latents a second
	minimaxH3NoiseAug    = 0.999 // the t a conditioning keyframe is held at
	minimaxH3EncodeSeed  = 42    // the keyframe posterior's own seed
	minimaxH3RopeFrame   = 5.0 / 3.0
	minimaxH3RopeSpatial = 32
	minimaxH3Short       = 768
	minimaxH3MaxPixels   = 768 * 1344
)

var (
	minimaxH3FramesPerLatent = [5]float64{1, 4, 4, 4, 4}
	minimaxH3PixelMean       = [3]float32{0.485, 0.456, 0.406}
	minimaxH3PixelStd        = [3]float32{0.229, 0.224, 0.225}
)

// MiniMaxH3 is MiniMax-H3's base text / first-last-frame → video + audio
// pipeline (t2va and fl2va: diffusers' MiniMaxH3ModularPipeline with the
// transformer/ partition): a Qwen3-VL-32B conditioner read at hidden
// layer 50 (keyframes enter it as vision blocks), one packed sequence of
// [text | keyframe latents | stereo audio latents | video latents]
// denoised by the guidance-distilled Omni DiT with one forward a step on
// two rectified-flow schedules (video shift 12, audio 3), the ViT video
// VAE and the BigVGAN audio decoder. The reference (ref2va) partition and
// the hosted H3-Context-IR / Regenerate-2K stages are not covered.
type MiniMaxH3 struct {
	Dev         device.Device
	Tok         tokenizer.Tokenizer
	TextEncoder *models.Llama
	Vision      *models.Qwen35Vision // loaded on the first keyframe
	Transformer *models.MiniMaxH3Transformer
	VAE         *models.MiniMaxH3VAE
	AudioVAE    *models.MiniMaxH3AudioVAE
	// AudioEncoder encodes ref2va audio references (loaded on the first).
	AudioEncoder *models.MiniMaxH3AudioEncoder
	// VideoShift / AudioShift are the schedulers' sigma shifts (12, 3).
	VideoShift, AudioShift float64
	// Sampling is the schedule of the few-step adapter loaded (nil: none).
	Sampling *MiniMaxH3Sampling
	// TextLayer is the conditioner hidden state read (50).
	TextLayer int
	dir       string
	encDir    string // the conditioner's folder
	encDev    device.Device
	opts      MiniMaxH3LoadOptions
	// The stages' configs and loaders; under Sequential a stage is nil
	// outside its phase.
	tcfg                        models.MiniMaxH3Config
	vcfg                        *models.MiniMaxH3VAE // Cfg only
	acfg                        models.MiniMaxH3AudioConfig
	loadEnc, loadVAE, loadAudio func() error
	loadDiT                     func(S int) error // S: rows of the sequence (0: not known)
	tdir                        string
}

// MiniMaxH3LoadOptions adjust LoadMiniMaxH3.
type MiniMaxH3LoadOptions struct {
	// Storage16 keeps the linears at BF16 (Mixed16: BF16 compute on CUDA).
	Storage16, Mixed16 bool
	// EncoderDevice runs the conditioner (default: the pipeline's device).
	EncoderDevice device.Device
	// StreamEncoder streams the conditioner's layers (CausalLMOptions.Stream).
	StreamEncoder bool
	// TokenizerJSON overrides <repo>/tokenizer/tokenizer.json.
	TokenizerJSON string
	// Transformer replaces the pipeline's transformer/ folder (e.g. a
	// weight-only FP8 copy; its weights are then not downloaded).
	Transformer string
	// TextEncoder replaces the pipeline's text_encoder/ folder the same way
	// (`light convert -component text-encoder`: FP8 linears, kept at 8 bits
	// whatever Storage16 says, and only the layers the model reads).
	TextEncoder string
	// DiT placement for smaller devices (models.MiniMaxH3TransformerLoadOptions):
	// FP8 weights kept at 8 bits, blocks streamed (StreamBlocks, the first
	// Resident kept, Slots in flight), the AdaLN projections left on the
	// host with their rows precomputed per schedule (HostAdaLN).
	KeepFP8, StreamBlocks, HostAdaLN bool
	Resident, Slots                  int
	// FitDevice, on CUDA with Sequential, sets StreamBlocks and Resident from
	// the memory free when the DiT loads (unless StreamBlocks is already set),
	// HostAdaLN when the whole DiT does not fit, and StreamEncoder when the
	// conditioner does not.
	FitDevice bool
	// AdaLNCache is a folder for HostAdaLN's rows, reused by later runs of
	// the same DiT, adapters and schedule (H3AdaLNCacheDir; empty: none).
	AdaLNCache string
	// Notes, when set, hears how the models were placed.
	Notes func(string)
	// FFRows is how many rows the DiT's feed-forward runs at a time
	// (models.MiniMaxH3Transformer.FFRows; 0 picks it, negative: all).
	FFRows int
	// Loras are adapters for the DiT (models.LoadMiniMaxH3LoRA), applied as
	// side paths; a few-step one sets the pipeline's Sampling. PiBase is the
	// file of pi-H3's base weights (empty: downloaded, 19 MB; see
	// models.LoadMiniMaxH3PiBase). A pi-H3 adapter replaces the AdaLN
	// projections, so it implies HostAdaLN.
	Loras  []FluxLoRA
	PiBase string
	// Sequential loads each stage when it runs and frees it after: the
	// conditioner, the DiT, then the VAEs (5.4 GB that would otherwise sit on
	// the device through the denoising, as the DiT would through the
	// decoding). A second Generate loads them again.
	Sequential bool
	// KeepTextEncoder, with Sequential, keeps the conditioner's language
	// model loaded between Generate calls (a session or a batch of clips);
	// the vision tower and the audio encoder are still freed. Streamed, it
	// holds little on the device: its layers stay in the mapped files.
	KeepTextEncoder bool
	// Ref loads transformer_ref (ref2va: generation from references)
	// instead of transformer (or Transformer when set).
	Ref bool
}

// LoadMiniMaxH3 loads a MiniMax-H3 pipeline in the diffusers layout
// (MiniMaxAI/MiniMax-H3's root folders, or a local copy): tokenizer,
// text_encoder (its first TextLayer layers), transformer, vae, audio_vae
// and the two schedulers. The Hub download skips transformer_ref (ref2va).
func LoadMiniMaxH3(repo string, dev device.Device, o MiniMaxH3LoadOptions) (*MiniMaxH3, error) {
	skip := map[string]string{"transformer_ref": "t2va / fl2va use transformer/"}
	if o.Ref {
		skip = map[string]string{"transformer": "ref2va uses transformer_ref/"}
	}
	if o.Transformer != "" {
		skip["transformer"], skip["transformer_ref"] = o.Transformer, o.Transformer
	}
	if o.TextEncoder != "" {
		if err := checkH3TextEncoder(o.TextEncoder); err != nil {
			return nil, err
		}
		skip["text_encoder"] = o.TextEncoder
	}
	ads, err := loadH3Adapters(o) // first: a wrong file should not cost the model load
	if err != nil {
		return nil, err
	}
	dir, err := snapshotExcept(repo, skip)
	if err != nil {
		return nil, err
	}
	sub := func(s string) string { return filepath.Join(dir, s) }
	p := &MiniMaxH3{Dev: dev, encDev: dev, dir: dir, encDir: sub("text_encoder"), opts: o, VideoShift: 12, AudioShift: 3, TextLayer: 50}
	p.Sampling = ads.sampling
	if o.EncoderDevice != nil {
		p.encDev = o.EncoderDevice
	}
	if o.TextEncoder != "" {
		p.encDir = o.TextEncoder
	}
	var idx struct {
		Layer int `json:"light_text_encoder_layer"`
	}
	if raw, err := os.ReadFile(sub("model_index.json")); err == nil {
		if json.Unmarshal(raw, &idx) == nil && idx.Layer > 0 {
			p.TextLayer = idx.Layer
		}
	}
	for _, s := range []struct {
		dir string
		dst *float64
	}{{"scheduler", &p.VideoShift}, {"audio_scheduler", &p.AudioShift}} {
		var c struct {
			Shift float64 `json:"shift"`
		}
		if raw, err := os.ReadFile(filepath.Join(sub(s.dir), "scheduler_config.json")); err == nil {
			if json.Unmarshal(raw, &c) == nil && c.Shift > 0 {
				*s.dst = c.Shift
			}
		}
	}
	tj := o.TokenizerJSON
	if tj == "" {
		tj = sub("tokenizer/tokenizer.json")
	}
	if p.Tok, err = tokenizer.Load(tj); err != nil {
		return nil, fmt.Errorf("minimax-h3 tokenizer: %w", err)
	}
	load16 := func(f func() error) error {
		switch {
		case o.Storage16 && o.Mixed16:
			return nn.WithWeightStorage16Mixed(dtype.BF16, f)
		case o.Storage16:
			return nn.WithWeightStorage16(dtype.BF16, f)
		}
		return f()
	}
	tdir := sub("transformer")
	if o.Ref {
		tdir = sub("transformer_ref")
	}
	if o.Transformer != "" {
		tdir = o.Transformer
	}
	if p.tcfg, err = models.ReadMiniMaxH3Config(tdir); err != nil {
		return nil, fmt.Errorf("minimax-h3 transformer: %w", err)
	}
	vcfg, err := models.ReadMiniMaxH3VAEConfig(sub("vae"))
	if err != nil {
		return nil, fmt.Errorf("minimax-h3 vae: %w", err)
	}
	p.vcfg = &models.MiniMaxH3VAE{Cfg: vcfg}
	acfg, err := models.ReadMiniMaxH3AudioConfig(sub("audio_vae"))
	if err != nil {
		return nil, fmt.Errorf("minimax-h3 audio_vae: %w", err)
	}
	p.acfg = acfg
	enc16 := load16
	if !o.Storage16 && h3FP8Folder(p.encDir) {
		enc16 = func(f func() error) error { return nn.WithWeightStorage16(dtype.BF16, f) } // keeps the 8-bit linears
	}
	p.tdir = tdir
	fit := o.FitDevice && o.Sequential
	note := func(format string, args ...any) {
		if o.Notes != nil {
			o.Notes(fmt.Sprintf(format, args...))
		}
	}
	p.loadEnc = func() error {
		stream := o.StreamEncoder
		if fit && !stream && device.IsCUDA(p.encDev) {
			sz, err := pipelineSizes(p.encDir, p.TextLayer, tdir, o.Storage16 || h3FP8Folder(p.encDir), true)
			if err != nil {
				return err
			}
			if stream = sz.Encoder+h3EncoderWork > deviceFree(); stream {
				note("text encoder: %.1f GB do not fit the device, its layers are streamed", float64(sz.Encoder)/1e9)
			}
		}
		return enc16(func() (err error) {
			if p.TextEncoder, err = models.LoadCausalLMFromHFOpts(p.encDir, p.encDev, dtype.F32,
				models.CausalLMOptions{Layers: p.TextLayer, Stream: stream}); err != nil {
				return fmt.Errorf("minimax-h3 text_encoder: %w", err)
			}
			return nil
		})
	}
	p.loadDiT = func(S int) error {
		pl, host := h3Placement{stream: o.StreamBlocks, resident: o.Resident}, o.HostAdaLN || ads.pi()
		if fit && S > 0 && !pl.stream && device.IsCUDA(dev) {
			extra := int64(h3VideoSpare)
			for _, l := range o.Loras {
				if st, err := os.Stat(l.Path); err == nil {
					extra += st.Size()
				}
			}
			var err error
			if !host { // the AdaLN projections too, if all of it fits
				if pl, err = fitH3Folder(tdir, p.tcfg, S, o.Slots, o.Storage16, o.KeepFP8, true, extra, nil); err != nil {
					return err
				}
				host = pl.stream
			}
			if host {
				if pl, err = fitH3Folder(tdir, p.tcfg, S, o.Slots, o.Storage16, o.KeepFP8, false, extra, note); err != nil {
					return err
				}
			}
		}
		return load16(func() (err error) {
			if p.Transformer, err = models.LoadMiniMaxH3TransformerOpts(tdir, dev, models.MiniMaxH3TransformerLoadOptions{
				KeepFP8: o.KeepFP8, Stream: pl.stream, Resident: pl.resident, Slots: o.Slots, HostAdaLN: host}); err != nil {
				return fmt.Errorf("minimax-h3 transformer: %w", err)
			}
			p.Transformer.FFRows = o.FFRows
			return ads.apply(p.Transformer, o.Loras)
		})
	}
	p.loadVAE = func() error {
		return load16(func() (err error) {
			if p.VAE, err = models.LoadMiniMaxH3VAE(sub("vae"), dev); err != nil {
				return fmt.Errorf("minimax-h3 vae: %w", err)
			}
			return nil
		})
	}
	p.loadAudio = func() (err error) {
		if p.AudioVAE, err = models.LoadMiniMaxH3AudioVAE(sub("audio_vae"), dev); err != nil {
			return fmt.Errorf("minimax-h3 audio_vae: %w", err)
		}
		return nil
	}
	if !o.Sequential {
		for _, load := range []func() error{p.loadEnc, func() error { return p.loadDiT(0) }, p.loadVAE, p.loadAudio} {
			if err := load(); err != nil {
				return nil, err
			}
		}
	}
	return p, nil
}

// checkH3TextEncoder checks a folder given as the conditioner before
// anything is downloaded or loaded.
func checkH3TextEncoder(dir string) error {
	if models.IsGGUF(dir) {
		return fmt.Errorf("minimax-h3 text_encoder: %s: a GGUF is not supported here (no vision tower); use an FP8 folder (light convert -component text-encoder)", dir)
	}
	mt, err := models.HFModelType(dir)
	if err != nil {
		return fmt.Errorf("minimax-h3 text_encoder: %w", err)
	}
	if mt != "qwen3_vl" {
		return fmt.Errorf("minimax-h3 text_encoder: %s is a %s model, want qwen3_vl", dir, mt)
	}
	return nil
}

// h3FP8Folder reports a folder with FP8 weights.
func h3FP8Folder(dir string) bool {
	found := false
	_ = eachTensor(dir, func(_, dt string, _ int64, _ int) { found = found || strings.HasPrefix(dt, "F8") })
	return found
}

// MiniMaxH3Options control one generation.
type MiniMaxH3Options struct {
	Prompt string
	// Image / LastImage are the optional first / last keyframes (fl2va).
	// The first (or only) one sets the canvas aspect and is stretched onto
	// it; a last one after a first is cover-cropped (both Pillow Lanczos).
	Image, LastImage image.Image
	// Width, Height: pixels, multiples of 32 (default: the 768-short-edge,
	// ≤ 768·1344-pixel canvas of the first keyframe's aspect, else 16:9).
	Width, Height int
	// Frames at 24 fps, rounded up to 17n + 5 (default 124, 5.2 s).
	Frames int
	// Steps is the number of sigma grid points, the terminal 0 included:
	// Steps − 1 transformer forwards (default: a few-step adapter's, else 50).
	Steps int
	// Sampling replaces the schedule (nil: the pipeline's Sampling, else the
	// base model's); Steps, when set, still gives the count.
	Sampling *MiniMaxH3Sampling
	Seed     uint64
	// Explicit noise, to match a reference run: CondNoise[i] per keyframe
	// (its latent shape), PostNoise[i] the keyframe posterior's draw,
	// VideoNoise (1, 24, f, h, w), AudioNoise (2·n, 32) rows.
	// With References, CondNoise / PostNoise are per image reference.
	CondNoise, PostNoise   []*tensor.Tensor
	VideoNoise, AudioNoise *tensor.Tensor
	// References run ref2va (transformer_ref; MiniMaxH3LoadOptions.Ref):
	// images and audio clips in the order the model reads them (labels
	// and the rotary clock follow it); not with keyframes.
	References []MiniMaxH3Reference
	// RefShortEdge is the short edge image references are resized to
	// (rounded to multiples of 32; default: the few-step adapter's size, else
	// MiniMaxH3RefShortEdge; see
	// MiniMaxH3RefRows for what a size costs).
	RefShortEdge int
	// OnStep, when set, sees each step's index.
	OnStep func(step, steps int)
	// Upscaler, when set, upscales the latents before decoding
	// (Steppe-H3-Video) with the Upscale settings; frame-rate upscaling
	// doubles FPS, the duration staying the same.
	Upscaler *models.SteppeH3
	Upscale  models.SteppeH3Options
}

// MiniMaxH3Result is a generated clip with its soundtrack.
type MiniMaxH3Result struct {
	Video        *tensor.Tensor // (1, 3, F, H, W) in [0, 1] on the CPU
	Audio        *tensor.Tensor // (2, samples) in [−1, 1] on the CPU (left, right)
	SampleRate   int
	FPS          float64
	Embeds       *tensor.Tensor // the conditioner state (1, T, 5120)
	IDs          []int64
	Tags         []int
	Latents      *tensor.Tensor // (1, 24, f, h, w) normalised video latents
	AudioLatents *tensor.Tensor // (2, 32, n) normalised audio latents
	Sigmas       []float32
}

// MiniMaxH3Canvas is resolve_canvas_size: the short edge 768, the area
// capped at 768·1344, both sides rounded to multiples of 32.
func MiniMaxH3Canvas(aw, ah float64) (w, h int, err error) {
	if aw <= 0 || ah <= 0 {
		return 0, 0, fmt.Errorf("minimax-h3: aspect %g:%g", aw, ah)
	}
	r := aw / ah
	if r < 0.25 || r > 4 {
		return 0, 0, fmt.Errorf("minimax-h3: aspect ratio %g is outside 1:4 .. 4:1", r)
	}
	fw, fh := float64(minimaxH3Short)*r, float64(minimaxH3Short)
	if r < 1 {
		fw, fh = minimaxH3Short, minimaxH3Short/r
	}
	if a := fw * fh; a > minimaxH3MaxPixels {
		s := math.Sqrt(minimaxH3MaxPixels / a)
		fw, fh = fw*s, fh*s
	}
	rnd := func(v float64) int { return max(32, int(math.RoundToEven(v/32))*32) }
	return rnd(fw), rnd(fh), nil
}

// MiniMaxH3AlignFrames rounds a frame count up to 17n + 5.
func MiniMaxH3AlignFrames(n int) int {
	n = max(n, 1)
	for n%17 != 5 {
		n++
	}
	return n
}

// minimaxPairwiseSum is numpy's pairwise float64 summation.
func minimaxPairwiseSum(a []float64) float64 {
	n := len(a)
	switch {
	case n < 8:
		s := 0.0
		for _, v := range a {
			s += v
		}
		return s
	case n <= 128:
		var r [8]float64
		copy(r[:], a[:8])
		i := 8
		for ; i < n-n%8; i += 8 {
			for j := range 8 {
				r[j] += a[i+j]
			}
		}
		s := ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
		for ; i < n; i++ {
			s += a[i]
		}
		return s
	}
	n2 := n / 2
	n2 -= n2 % 8
	return minimaxPairwiseSum(a[:n2]) + minimaxPairwiseSum(a[n2:])
}

// minimaxSpatialGrid is _spatial_position_grid: dim/patch coordinates
// centred on the unit interval (np.linspace, endpoint excluded) · 32.
func minimaxSpatialGrid(dim, patch int, sqrtArea float64) []float64 {
	ratio := float64(dim) / sqrtArea
	left := (1 - ratio) / 2
	n := dim / patch
	step := ((left + ratio) - left) / float64(n)
	g := make([]float64, n)
	for i := range g {
		g[i] = (float64(i)*step + left) * minimaxH3RopeSpatial
	}
	return g
}

// MiniMaxH3PackLayout is MiniMaxH3PrepareLayoutStep.build_packed_sequence:
// [text | keyframe rows | audio rows (channel-major) | video rows], the
// (t, h, w) rotary grid and the tags; anchors "first" / "last" per
// keyframe. Timesteps are filled per step (MiniMaxH3RowTimesteps).
func MiniMaxH3PackLayout(textTags []int, nlat, lh, lw, naud, ph, pw int, anchors []string) (*models.MiniMaxH3Layout, int, error) {
	rows := (lh / ph) * (lw / pw)
	nt := len(textTags)
	ncond := len(anchors) * rows
	na := 2 * naud
	nv := nlat * rows
	S := nt + ncond + na + nv
	l := &models.MiniMaxH3Layout{Pos: make([][3]float64, S), Tags: make([]int, S)}
	for i := range nt {
		l.Pos[i][0] = float64(i)
		l.Tags[i] = textTags[i]
		l.TextIdx = append(l.TextIdx, i)
	}
	sq := math.Sqrt(float64(lh * lw))
	hg, wg := minimaxSpatialGrid(lh, ph, sq), minimaxSpatialGrid(lw, pw, sq)
	frame := func(base int, t float64) {
		k := 0
		for _, y := range hg {
			for _, x := range wg {
				l.Pos[base+k] = [3]float64{t, y, x}
				k++
			}
		}
	}
	spans := make([]float64, nlat)
	for i := range spans {
		spans[i] = minimaxH3RopeFrame * minimaxH3FramesPerLatent[i%5]
	}
	for i, a := range anchors {
		var t float64
		switch a {
		case "first":
			t = float64(nt)
		case "last":
			t = float64(nt) + minimaxPairwiseSum(spans) - minimaxH3RopeFrame
		default:
			return nil, 0, fmt.Errorf("minimax-h3: keyframe anchor %q (first / last)", a)
		}
		frame(nt+i*rows, t)
	}
	as := nt + ncond
	for c := range 2 {
		for i := range naud {
			r := as + c*naud + i
			l.Pos[r][0] = float64(nt) + float64(i)
			l.Pos[r][2] = wg[0]
			if c == 1 {
				l.Pos[r][2] = wg[len(wg)-1]
			}
		}
	}
	vs := as + na
	t, cum := float64(nt), 0.0
	for f := range nlat {
		frame(vs+f*rows, t+cum)
		cum += spans[f]
	}
	for i := nt; i < as; i++ {
		l.VideoIdx = append(l.VideoIdx, i)
	}
	for i := vs; i < S; i++ {
		l.VideoIdx = append(l.VideoIdx, i)
	}
	for i := as; i < vs; i++ {
		l.AudioIdx = append(l.AudioIdx, i)
		l.Tags[i] = models.MiniMaxH3TagAudio
	}
	for _, i := range l.VideoIdx {
		l.Tags[i] = models.MiniMaxH3TagVideo
	}
	return l, ncond, nil
}

// MiniMaxH3RowTimesteps fills l's distinct timesteps (sorted) and per-row
// indices for one step (build_row_timesteps): generated video rows (and
// text) at tv, audio at ta, the first ncond video rows at tc.
func MiniMaxH3RowTimesteps(l *models.MiniMaxH3Layout, ncond int, tv, ta, tc float32) {
	minimaxRowTimesteps(l, ncond, 0, tv, ta, tc)
}

// minimaxRowTimesteps is build_row_timesteps with ncondA leading audio
// reference rows, held at 1 (clean).
func minimaxRowTimesteps(l *models.MiniMaxH3Layout, ncond, ncondA int, tv, ta, tc float32) {
	row := make([]float32, l.S())
	for i := range row {
		row[i] = tv
	}
	for _, i := range l.VideoIdx[:ncond] {
		row[i] = tc
	}
	for k, i := range l.AudioIdx {
		row[i] = ta
		if k < ncondA {
			row[i] = 1
		}
	}
	var uniq []float32
	for _, v := range row {
		found := false
		for _, u := range uniq {
			found = found || u == v
		}
		if !found {
			uniq = append(uniq, v)
		}
	}
	for i := 1; i < len(uniq); i++ { // sort (≤ 3 values)
		for j := i; j > 0 && uniq[j] < uniq[j-1]; j-- {
			uniq[j], uniq[j-1] = uniq[j-1], uniq[j]
		}
	}
	l.Timesteps = uniq
	l.TimestepIdx = make([]int, len(row))
	for i, v := range row {
		for k, u := range uniq {
			if u == v {
				l.TimestepIdx[i] = k
			}
		}
	}
}

// MiniMaxH3Sigmas is MiniMaxH3Scheduler.set_timesteps: linspace(1, 0, n)
// (F32, as torch) through the shift s·σ / (1 + (s − 1)·σ), consecutive
// duplicates dropped.
func MiniMaxH3Sigmas(n int, shift float64) []float32 {
	if n < 2 {
		n = 2
	}
	step := float32(0-1) / float32(n-1)
	var out []float32
	for i := range n {
		var b float32
		if i < n/2 {
			b = 1 + step*float32(i)
		} else {
			b = 0 - step*float32(n-1-i)
		}
		s := float32(shift) * b / (1 + float32(shift-1)*b)
		if len(out) == 0 || out[len(out)-1] != s {
			out = append(out, s)
		}
	}
	return out
}

// minimaxPatchify packs (1, C, F, H, W) latents into rows (F·h·w, C·4)
// (frame, row, column order; features (c, ph, pw)).
func minimaxPatchify(x *tensor.Tensor) (*tensor.Tensor, error) {
	C, F, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	xc, err := x.Contiguous()
	if err != nil {
		return nil, err
	}
	if xc, err = xc.Reshape(C, F, H/2, 2, W/2, 2); err != nil {
		return nil, err
	}
	if xc, err = permuteContigD(xc, 1, 2, 4, 0, 3, 5); err != nil {
		return nil, err
	}
	return xc.Reshape(F*(H/2)*(W/2), C*4)
}

// minimaxUnpatchify inverts minimaxPatchify.
func minimaxUnpatchify(rows *tensor.Tensor, C, F, H, W int) (*tensor.Tensor, error) {
	x, err := rows.Contiguous()
	if err != nil {
		return nil, err
	}
	if x, err = x.Reshape(F, H/2, W/2, C, 2, 2); err != nil {
		return nil, err
	}
	if x, err = permuteContigD(x, 3, 0, 1, 4, 2, 5); err != nil {
		return nil, err
	}
	return x.Reshape(1, C, F, H, W)
}

func permuteContigD(x *tensor.Tensor, perm ...int) (*tensor.Tensor, error) {
	p, err := x.Permute(perm...)
	if err != nil {
		return nil, err
	}
	return p.Contiguous()
}

// channelAffine is x · scale[c] + shift[c] over axis 1 of x.
func channelAffine(x *tensor.Tensor, scale, shift []float32) (*tensor.Tensor, error) {
	shape := make([]int, x.Rank())
	for i := range shape {
		shape[i] = 1
	}
	shape[1] = len(scale)
	s, err := tensor.New(append([]float32(nil), scale...), shape, x.Device())
	if err != nil {
		return nil, err
	}
	b, err := tensor.New(append([]float32(nil), shift...), shape, x.Device())
	if err != nil {
		return nil, err
	}
	y, err := ops.Mul(x, s)
	if err != nil {
		return nil, err
	}
	return ops.Add(y, b)
}

func randnTensor(rng *rand.Rand, shape []int, dev device.Device) (*tensor.Tensor, error) {
	n := 1
	for _, d := range shape {
		n *= d
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return tensor.New(v, shape, dev)
}

// minimaxKeyframe is MiniMaxH3ResizeStep: the first keyframe stretched
// onto the canvas, a later one cover-cropped (round, centred by (src −
// dst) / 2), both with Pillow's Lanczos.
func minimaxKeyframe(img image.Image, w, h int, stretch bool) image.Image {
	rgb, iw, ih := models.ImageRGB(img)
	if iw == w && ih == h {
		return rgbImage(rgb, w, h)
	}
	if stretch {
		return rgbImage(models.ResizeRGBLanczos(rgb, iw, ih, w, h), w, h)
	}
	s := math.Max(float64(w)/float64(iw), float64(h)/float64(ih))
	rw := max(w, int(math.RoundToEven(float64(iw)*s)))
	rh := max(h, int(math.RoundToEven(float64(ih)*s)))
	r := models.ResizeRGBLanczos(rgb, iw, ih, rw, rh)
	left, top := max(0, (rw-w)/2), max(0, (rh-h)/2)
	out := make([]uint8, 3*w*h)
	for y := range h {
		copy(out[3*y*w:3*(y+1)*w], r[3*((top+y)*rw+left):3*((top+y)*rw+left+w)])
	}
	return rgbImage(out, w, h)
}

func rgbImage(rgb []uint8, w, h int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := range w * h {
		img.Pix[4*i], img.Pix[4*i+1], img.Pix[4*i+2], img.Pix[4*i+3] = rgb[3*i], rgb[3*i+1], rgb[3*i+2], 255
	}
	return img
}

// h3Item is one presentation entry: a label, and the image of its vision
// block (nil: the label alone, as an audio reference's).
type h3Item struct {
	label string
	img   image.Image
}

// keyframeItems labels keyframes "<Picture i>: ".
func keyframeItems(keyframes []image.Image) []h3Item {
	out := make([]h3Item, len(keyframes))
	for i, kf := range keyframes {
		out[i] = h3Item{fmt.Sprintf("<Picture %d>: ", i+1), kf}
	}
	return out
}

// h3TextEncoder runs the conditioner of MiniMax-H3 and MiniMax-H3-Image.
type h3TextEncoder struct {
	tok       tokenizer.Tokenizer
	llm       *models.Llama
	vision    *models.Qwen35Vision // loaded from visionDir on the first image
	visionDir string
	encDev    device.Device
	dev       device.Device // of the result
	layer     int
	maxLen    int // tokens kept of the prompt and of each label (0: all)
}

// encodeText builds and encodes the presentation (h3TextEncoder.encode).
func (p *MiniMaxH3) encodeText(prompt string, items []h3Item) (*tensor.Tensor, []int64, []int, error) {
	e := h3TextEncoder{tok: p.Tok, llm: p.TextEncoder, vision: p.Vision, visionDir: p.encDir,
		encDev: p.encDev, dev: p.Dev, layer: p.TextLayer}
	h, ids, tags, err := e.encode(prompt, items)
	p.Vision = e.vision
	return h, ids, tags, err
}

// encode builds and encodes the presentation: per item its label and (for
// an image) a vision block (tagged video), then the prompt verbatim (no
// chat template, no special tokens).
func (p *h3TextEncoder) encode(prompt string, items []h3Item) (*tensor.Tensor, []int64, []int, error) {
	var ids []int64
	var tags []int
	enc := func(s string) []int64 {
		r := p.tok.Encode(s)
		if p.maxLen > 0 && len(r) > p.maxLen {
			r = r[:p.maxLen]
		}
		out := make([]int64, len(r))
		for i, v := range r {
			out[i] = int64(v)
		}
		return out
	}
	special := func(s string) (int64, error) {
		id := p.tok.TokenToID(s)
		if id < 0 {
			return 0, fmt.Errorf("minimax-h3 tokenizer: no %s", s)
		}
		return int64(id), nil
	}
	var img *tensor.Tensor
	var grids [][3]int
	var deep []*tensor.Tensor
	nimg := 0
	for _, it := range items {
		if it.img != nil {
			nimg++
		}
	}
	if len(items) > 0 {
		if p.vision == nil && nimg > 0 {
			v, err := models.LoadQwen35VisionFromHF(p.visionDir, p.encDev)
			if err != nil {
				return nil, nil, nil, fmt.Errorf("minimax-h3 vision tower: %w", err)
			}
			p.vision = v
		}
		vs, err := special("<|vision_start|>")
		if err != nil {
			return nil, nil, nil, err
		}
		ve, err := special("<|vision_end|>")
		if err != nil {
			return nil, nil, nil, err
		}
		pad := p.llm.Cfg.ImageTokenID
		var cfg models.Qwen35ImageConfig
		if nimg > 0 {
			cfg = p.vision.ImageConfig()
		}
		var feats []*tensor.Tensor
		var deeps [][]*tensor.Tensor
		for _, it := range items {
			if it.img == nil {
				label := enc(it.label)
				ids = append(ids, label...)
				for range label {
					tags = append(tags, models.MiniMaxH3TagText)
				}
				continue
			}
			px, grid, err := models.Qwen35ImagePatches(it.img, cfg)
			if err != nil {
				return nil, nil, nil, err
			}
			pt, err := tensor.New(px, []int{grid[1] * grid[2], len(px) / (grid[1] * grid[2])}, p.encDev)
			if err != nil {
				return nil, nil, nil, err
			}
			f, d, err := p.vision.ForwardDeepstack(pt, [][3]int{grid})
			if err != nil {
				return nil, nil, nil, fmt.Errorf("minimax-h3 vision tower: %w", err)
			}
			feats, deeps, grids = append(feats, f), append(deeps, d), append(grids, grid)
			label := enc(it.label)
			n := grid[0] * grid[1] * grid[2] / (cfg.MergeSize * cfg.MergeSize)
			ids = append(ids, label...)
			for range label {
				tags = append(tags, models.MiniMaxH3TagText)
			}
			ids = append(ids, vs)
			for range n {
				ids = append(ids, pad)
			}
			ids = append(ids, ve)
			for range n + 2 {
				tags = append(tags, models.MiniMaxH3TagVideo)
			}
		}
		if nimg > 0 {
			if img, err = ops.Concat(feats, 0); err != nil {
				return nil, nil, nil, err
			}
			for j := range deeps[0] {
				parts := make([]*tensor.Tensor, len(deeps))
				for i := range deeps {
					parts[i] = deeps[i][j]
				}
				d, err := ops.Concat(parts, 0)
				if err != nil {
					return nil, nil, nil, err
				}
				deep = append(deep, d)
			}
		}
	}
	pid := enc(prompt)
	if len(pid) == 0 && len(ids) == 0 {
		return nil, nil, nil, fmt.Errorf("minimax-h3: empty prompt")
	}
	ids = append(ids, pid...)
	for range pid {
		tags = append(tags, models.MiniMaxH3TagText)
	}
	pos, _, err := models.Qwen35RopeIndex(ids, p.llm.Cfg.ImageTokenID, grids, 2)
	if err != nil {
		return nil, nil, nil, err
	}
	x, err := tensor.New(ids, []int{1, len(ids)}, p.encDev)
	if err != nil {
		return nil, nil, nil, err
	}
	h, err := p.llm.HiddenStatesQwen3VL(x, img, deep, pos, p.layer)
	if err != nil {
		return nil, nil, nil, err
	}
	if h.DType() != dtype.F32 {
		if h, err = ops.Cast(h, dtype.F32); err != nil {
			return nil, nil, nil, err
		}
	}
	h, err = h.To(p.dev)
	return h, ids, tags, err
}

// conditionLatent is encode_vae_condition for one keyframe at the canvas
// size: ImageNet-normalised pixels, the posterior sampled with postNoise,
// rounded to F16, normalised with the VAE's latent statistics.
func (p *MiniMaxH3) conditionLatent(img image.Image, postNoise *tensor.Tensor, rng *rand.Rand) (*tensor.Tensor, error) {
	return h3ConditionLatent(p.VAE, p.Dev, img, postNoise, rng)
}

func h3ConditionLatent(vae *models.MiniMaxH3VAE, dev device.Device, img image.Image, postNoise *tensor.Tensor, rng *rand.Rand) (*tensor.Tensor, error) {
	rgb, w, h := models.ImageRGB(img)
	px := make([]float32, 3*h*w)
	for c := range 3 {
		for i := range h * w {
			px[c*h*w+i] = (float32(rgb[3*i+c])/255 - minimaxH3PixelMean[c]) / minimaxH3PixelStd[c]
		}
	}
	x, err := tensor.New(px, []int{1, 3, 1, h, w}, dev)
	if err != nil {
		return nil, err
	}
	m, err := vae.EncodeMoments(x)
	if err != nil {
		return nil, err
	}
	C := m.Dim(1) / 2
	mean, err := m.Narrow(1, 0, C)
	if err != nil {
		return nil, err
	}
	lv, err := m.Narrow(1, C, C)
	if err != nil {
		return nil, err
	}
	if lv, err = ops.Clamp(lv, -30, 20); err != nil {
		return nil, err
	}
	std, err := ops.Affine(lv, 0.5, 0)
	if err != nil {
		return nil, err
	}
	if std, err = ops.Exp(std); err != nil {
		return nil, err
	}
	shape := mean.Shape().Dims()
	if postNoise == nil {
		if postNoise, err = randnTensor(rng, shape, dev); err != nil {
			return nil, err
		}
	} else if postNoise, err = postNoise.To(dev); err != nil {
		return nil, err
	}
	if std, err = ops.Mul(std, postNoise); err != nil {
		return nil, err
	}
	z, err := ops.Add(mean, std)
	if err != nil {
		return nil, err
	}
	if z, err = ops.Cast(z, dtype.F16); err != nil {
		return nil, err
	}
	if z, err = ops.Cast(z, dtype.F32); err != nil {
		return nil, err
	}
	return minimaxNormalize(z, vae.Cfg.LatentsMean, vae.Cfg.LatentsStd)
}

// minimaxNormalize is (z − mean[c]) / std[c].
func minimaxNormalize(z *tensor.Tensor, mean, std []float32) (*tensor.Tensor, error) {
	neg, one := make([]float32, len(mean)), make([]float32, len(mean))
	for i := range mean {
		neg[i], one[i] = -mean[i], 1
	}
	y, err := channelAffine(z, one, neg)
	if err != nil {
		return nil, err
	}
	shape := make([]int, z.Rank())
	for i := range shape {
		shape[i] = 1
	}
	shape[1] = len(std)
	s, err := tensor.New(append([]float32(nil), std...), shape, z.Device())
	if err != nil {
		return nil, err
	}
	return ops.Div(y, s)
}

// eulerStep is MiniMaxH3Scheduler.step on rows x with velocity v at
// timestep t = 1 − sigma: x0 = x + (1 − t)·v, then r·x + (1 − r)·x0.
func minimaxEulerStep(x, v *tensor.Tensor, t, sigma, next float32) (*tensor.Tensor, error) {
	st := 1 - t
	d, err := ops.Affine(v, float64(st), 0)
	if err != nil {
		return nil, err
	}
	if d, err = ops.Add(x, d); err != nil {
		return nil, err
	}
	r := next / sigma
	a, err := ops.Affine(x, float64(r), 0)
	if err != nil {
		return nil, err
	}
	if d, err = ops.Affine(d, float64(1-r), 0); err != nil {
		return nil, err
	}
	return ops.Add(a, d)
}

// sampling is o's schedule with the defaults filled in.
func (p *MiniMaxH3) sampling(o MiniMaxH3Options) MiniMaxH3Sampling {
	s := MiniMaxH3Sampling{Forwards: 49}
	if o.Sampling != nil {
		s = *o.Sampling
	} else if p.Sampling != nil {
		s = *p.Sampling
	}
	if o.Steps > 0 {
		s.Forwards = max(o.Steps-1, 1)
	}
	if s.VideoShift == 0 {
		s.VideoShift = p.VideoShift
	}
	if s.AudioShift == 0 {
		s.AudioShift = p.AudioShift
	}
	return s
}

// Generate runs t2va (no keyframes) or fl2va.
func (p *MiniMaxH3) Generate(o MiniMaxH3Options) (*MiniMaxH3Result, error) {
	if o.Frames == 0 {
		o.Frames = 124
	}
	o.Frames = MiniMaxH3AlignFrames(o.Frames)
	var keyframes []image.Image
	var anchors []string
	if o.Image != nil {
		keyframes, anchors = append(keyframes, o.Image), append(anchors, "first")
	}
	if o.LastImage != nil {
		keyframes, anchors = append(keyframes, o.LastImage), append(anchors, "last")
	}
	if (o.Width == 0) != (o.Height == 0) {
		return nil, fmt.Errorf("minimax-h3: width and height go together")
	}
	var err error
	if o.Width == 0 {
		aw, ah := 16.0, 9.0
		if len(keyframes) > 0 {
			b := keyframes[0].Bounds()
			aw, ah = float64(b.Dx()), float64(b.Dy())
		}
		if o.Width, o.Height, err = MiniMaxH3Canvas(aw, ah); err != nil {
			return nil, err
		}
	}
	unit := p.vcfg.SpatialRatio() * p.tcfg.PatchSize[2]
	if o.Width%unit != 0 || o.Height%unit != 0 {
		return nil, fmt.Errorf("minimax-h3: width and height must be multiples of %d", unit)
	}
	for i := range keyframes {
		keyframes[i] = minimaxKeyframe(keyframes[i], o.Width, o.Height, i == 0)
	}
	if len(o.References) > 0 && len(keyframes) > 0 {
		return nil, fmt.Errorf("minimax-h3: references (ref2va) and keyframes (fl2va) do not mix")
	}
	if len(o.References) > 0 && !p.opts.Ref {
		return nil, fmt.Errorf("minimax-h3: references need the transformer_ref checkpoint (MiniMaxH3LoadOptions.Ref)")
	}
	tpc := p.vcfg.TokensPerChunk()
	nlat := (o.Frames-5)/p.vcfg.Cfg.ClipLength*tpc + 2
	naud := int(math.RoundToEven(float64(o.Frames) / MiniMaxH3FPS * minimaxH3AudioRate))
	lh, lw := o.Height/p.vcfg.SpatialRatio(), o.Width/p.vcfg.SpatialRatio()
	C, Ca := p.tcfg.InChannels, p.tcfg.AudioChannels

	pt := newPhaseTimer() // LIGHT_TIMINGS=1: time and device memory per phase
	items, conds := keyframeItems(keyframes), keyframes
	var refs *h3Refs
	if len(o.References) > 0 {
		short := o.RefShortEdge
		if short == 0 {
			short = p.sampling(o).RefShortEdge
		}
		if refs, err = p.prepareReferences(o.References, o.Frames, short); err != nil {
			return nil, err
		}
		items, conds = refs.items, refs.images
	}
	if p.TextEncoder == nil {
		if err := p.loadEnc(); err != nil {
			return nil, err
		}
		pt.mark("load text encoder", nil)
	}
	endTrace := spanProfile("encode", p.encDev)
	embeds, ids, tags, err := p.encodeText(o.Prompt, items)
	if err != nil {
		return nil, err
	}
	if p.opts.Sequential {
		if !p.opts.KeepTextEncoder {
			p.TextEncoder = nil
		}
		p.Vision, p.AudioEncoder = nil, nil
		releaseMemory()
	}
	endTrace()
	pt.mark("encode", embeds)
	var l *models.MiniMaxH3Layout
	var ncond, ncondA int
	ph, pw := p.tcfg.PatchSize[1], p.tcfg.PatchSize[2]
	if refs == nil {
		l, ncond, err = MiniMaxH3PackLayout(tags, nlat, lh, lw, naud, ph, pw, anchors)
	} else {
		l, ncond, ncondA, err = MiniMaxH3PackRef2VA(tags, refs.blocks(p.vcfg.SpatialRatio()), nlat, lh, lw, naud, ph, pw)
	}
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	postRng := rand.New(rand.NewPCG(minimaxH3EncodeSeed, minimaxH3EncodeSeed^0x9e3779b97f4a7c15))
	given := func(t *tensor.Tensor, shape []int, r *rand.Rand) (*tensor.Tensor, error) {
		if t == nil {
			return randnTensor(r, shape, p.Dev)
		}
		return t.To(p.Dev)
	}
	var rows []*tensor.Tensor
	if len(conds) > 0 && p.VAE == nil {
		if err := p.loadVAE(); err != nil {
			return nil, err
		}
	}
	for i, kf := range conds {
		var pn, cn *tensor.Tensor
		if i < len(o.PostNoise) {
			pn = o.PostNoise[i]
		}
		z, err := p.conditionLatent(kf, pn, postRng)
		if err != nil {
			return nil, err
		}
		if i < len(o.CondNoise) {
			cn = o.CondNoise[i]
		}
		if cn, err = given(cn, z.Shape().Dims(), rng); err != nil {
			return nil, err
		}
		// scale_noise at t = 0.999: t·x + (1 − t)·noise.
		a, err := ops.Affine(z, float64(float32(minimaxH3NoiseAug)), 0)
		if err != nil {
			return nil, err
		}
		b, err := ops.Affine(cn, float64(1-float32(minimaxH3NoiseAug)), 0)
		if err != nil {
			return nil, err
		}
		if a, err = ops.Add(a, b); err != nil {
			return nil, err
		}
		r, err := minimaxPatchify(a)
		if err != nil {
			return nil, err
		}
		rows = append(rows, r)
	}
	noise, err := given(o.VideoNoise, []int{1, C, nlat, lh, lw}, rng)
	if err != nil {
		return nil, err
	}
	gen, err := minimaxPatchify(noise)
	if err != nil {
		return nil, err
	}
	xa, err := given(o.AudioNoise, []int{2 * naud, Ca}, rng)
	if err != nil {
		return nil, err
	}
	var cond *tensor.Tensor
	if len(rows) > 0 {
		if cond, err = ops.Concat(rows, 0); err != nil {
			return nil, err
		}
	}
	smp := p.sampling(o)
	sig, err := smp.Sigmas(smp.VideoShift)
	if err != nil {
		return nil, err
	}
	asig, err := smp.Sigmas(smp.AudioShift)
	if err != nil {
		return nil, err
	}
	if len(sig) != len(asig) {
		return nil, fmt.Errorf("minimax-h3: %d video and %d audio sigmas", len(sig), len(asig))
	}
	stepTimes := func(i int) (tv, ta, tc float32) {
		tv, ta = 1-sig[i], 1-asig[i]
		return tv, ta, float32(math.Max(float64(tv), minimaxH3NoiseAug))
	}
	if p.opts.Sequential && p.VAE != nil {
		p.VAE = nil
		releaseMemory()
	}
	if p.Transformer == nil {
		if err := p.loadDiT(l.S()); err != nil {
			return nil, err
		}
		pt.mark("load transformer", nil)
	}
	if p.Transformer.HostAdaLN() {
		// The AdaLN rows of the whole schedule, once, on the host.
		var sets [][]float32
		tmp := *l
		for i := 0; i+1 < len(sig); i++ {
			tv, ta, tc := stepTimes(i)
			minimaxRowTimesteps(&tmp, ncond, ncondA, tv, ta, tc)
			sets = append(sets, tmp.Timesteps)
		}
		storage := fmt.Sprintf("%v %v %v %v", p.Dev.Kind(), p.opts.Storage16, p.opts.Mixed16, p.opts.KeepFP8)
		if err := h3AdaLNRows(p.Transformer, p.opts.AdaLNCache, p.tdir, p.opts.Loras, storage, sets); err != nil {
			return nil, err
		}
		pt.mark("host adaln", nil)
	}
	if p.Transformer.AnyFlow() != smp.AnyFlow {
		return nil, fmt.Errorf("minimax-h3: an AnyFlow adapter samples with its own schedule only (adapter %v, schedule %q)", p.Transformer.AnyFlow(), smp.Name)
	}
	for i := 0; i+1 < len(sig); i++ {
		tv, ta, tc := stepTimes(i)
		minimaxRowTimesteps(l, ncond, ncondA, tv, ta, tc)
		if smp.AnyFlow {
			if err := p.Transformer.SetAnyFlowStep(tv, 1-sig[i+1], ta, 1-asig[i+1]); err != nil {
				return nil, err
			}
		}
		endProfile := stepProfile(i, p.Dev)
		xv := gen
		if cond != nil {
			if xv, err = ops.Concat([]*tensor.Tensor{cond, gen}, 0); err != nil {
				return nil, err
			}
		}
		xin := xa
		if refs != nil && refs.audio != nil {
			if xin, err = ops.Concat([]*tensor.Tensor{refs.audio, xa}, 0); err != nil {
				return nil, err
			}
		}
		vv, va, err := p.Transformer.Forward(xv, xin, embeds, l)
		if err != nil {
			return nil, err
		}
		if vv, err = vv.Reshape(vv.Dim(1), vv.Dim(2)); err != nil {
			return nil, err
		}
		if va, err = va.Reshape(va.Dim(1), va.Dim(2)); err != nil {
			return nil, err
		}
		if ncond > 0 {
			if vv, err = vv.Narrow(0, ncond, vv.Dim(0)-ncond); err != nil {
				return nil, err
			}
		}
		if ncondA > 0 {
			if va, err = va.Narrow(0, ncondA, va.Dim(0)-ncondA); err != nil {
				return nil, err
			}
		}
		if gen, err = minimaxEulerStep(gen, vv, tv, sig[i], sig[i+1]); err != nil {
			return nil, err
		}
		if xa, err = minimaxEulerStep(xa, va, ta, asig[i], asig[i+1]); err != nil {
			return nil, err
		}
		endProfile()
		pt.mark(fmt.Sprintf("step %d", i), gen)
		if o.OnStep != nil {
			o.OnStep(i, len(sig)-1)
		}
	}
	res := &MiniMaxH3Result{Embeds: embeds, IDs: ids, Tags: tags, Sigmas: sig, FPS: MiniMaxH3FPS,
		SampleRate: p.acfg.SamplingRate}
	if res.Latents, err = minimaxUnpatchify(gen, C, nlat, lh, lw); err != nil {
		return nil, err
	}
	p.Transformer.DropBuffers()
	if p.opts.Sequential {
		p.Transformer = nil
		releaseMemory()
	}
	if o.Upscaler != nil {
		if res.Latents, err = o.Upscaler.Upscale(res.Latents, o.Upscale); err != nil {
			return nil, fmt.Errorf("steppe upscale: %w", err)
		}
		if o.Upscale.Temporal {
			res.FPS *= 2
		}
		pt.mark("upscale latents", nil)
	}
	if p.VAE == nil {
		if err := p.loadVAE(); err != nil {
			return nil, err
		}
		pt.mark("load vae", nil)
	}
	z, err := channelAffine(res.Latents, p.VAE.Cfg.LatentsStd, p.VAE.Cfg.LatentsMean)
	if err != nil {
		return nil, err
	}
	endTrace = spanProfile("decode video", p.Dev) // LIGHT_PROFILE_GPU=1: its kernels
	vid, err := p.VAE.Decode(z)
	if err != nil {
		return nil, err
	}
	if vid, err = channelAffine(vid, minimaxH3PixelStd[:], minimaxH3PixelMean[:]); err != nil {
		return nil, err
	}
	if vid, err = ops.Clamp(vid, 0, 1); err != nil {
		return nil, err
	}
	if res.Video, err = vid.To(device.CPU()); err != nil {
		return nil, err
	}
	endTrace()
	pt.mark("decode video", nil)
	if p.opts.Sequential {
		p.VAE = nil
		releaseMemory()
	}
	if p.AudioVAE == nil {
		if err := p.loadAudio(); err != nil {
			return nil, err
		}
	}
	al, err := xa.Reshape(2, naud, Ca)
	if err != nil {
		return nil, err
	}
	if al, err = permuteContigD(al, 0, 2, 1); err != nil {
		return nil, err
	}
	res.AudioLatents = al
	az, err := channelAffine(al, p.AudioVAE.Cfg.LatentsStd, p.AudioVAE.Cfg.LatentsMean)
	if err != nil {
		return nil, err
	}
	wav, err := p.AudioVAE.Decode(az)
	if err != nil {
		return nil, err
	}
	if wav, err = wav.Reshape(2, wav.Dim(2)); err != nil {
		return nil, err
	}
	if res.Audio, err = wav.To(device.CPU()); err != nil {
		return nil, err
	}
	if p.opts.Sequential {
		p.AudioVAE = nil
	}
	pt.mark("decode audio", nil)
	return res, nil
}
