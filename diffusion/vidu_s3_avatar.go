package diffusion

import (
	"fmt"
	"image"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Vidu S3 Avatar Mini's fixed facts (engine/apps/media.py,
// validate_transformers.py, configs/engine/avatar_mini_infer.yaml).
const (
	ViduS3AvatarSampleRate = 48000 // the audio VAE's rate and the muxed track's
	viduS3AvatarChunkSec   = 0.5   // one backbone chunk: 3 latent frames, 12 video frames
	viduS3AvatarChunkSamp  = 24000
	viduS3AvatarHeadSamp   = 8000 // 1/6 s of silence in front (8 audio tokens)
	viduS3AvatarOverlap    = 5    // audio tokens of context each side of a DAC chunk
	viduS3AvatarW2VRate    = 16000
	viduS3AvatarTokenRate  = 50
	// ViduS3Wav2Vec is the speech encoder Avatar uses (Apache-2.0).
	ViduS3Wav2Vec = "facebook/wav2vec2-base-960h"
)

// ViduS3Avatar is Vidu S3 Avatar Mini (GensPI/Vidu-S3, Vidu S3 Community
// License): a portrait, a voice track and a caption in, a talking video at
// twice the backbone resolution and 24 fps out (its first frame is the
// portrait). The voice is encoded twice, by the 48 kHz DAC audio VAE and
// by wav2vec2-base-960h (both 50 tokens/s, aligned); the backbone makes
// three latent frames per 0.5 s of audio after a prefill with the
// portrait's latent; the refiner upscales them three at a time with the
// last decoded frame fed back; LightVAE decodes as it goes.
type ViduS3Avatar struct {
	Dev      device.Device
	Backbone *models.ViduS3AvatarBackbone
	Refiner  *models.ViduS3Refiner
	VAE      *models.WanVAE
	AudioVAE *models.ViduS3AudioVAE
	Wav2Vec  *models.Wav2Vec2
	// Sequential frees the backbone before the refiner is loaded; set by
	// LoadViduS3Avatar.
	Sequential bool

	backboneDir, refinerDir string
	storage16               bool
	text                    *ViduS3 // T5Gemma (EncodePrompt)
}

// ViduS3AvatarLoadOptions adjust LoadViduS3Avatar.
type ViduS3AvatarLoadOptions struct {
	// Storage16, Quantized, WanVAE, KeepLoaded, TextEncoder and
	// EncoderDevice are as for Editing (ViduS3LoadOptions).
	Storage16     bool
	Quantized     bool
	WanVAE        string
	KeepLoaded    bool
	TextEncoder   string
	EncoderDevice device.Device
	// Wav2Vec is the speech encoder's folder or repo (default ViduS3Wav2Vec).
	Wav2Vec string
}

// LoadViduS3Avatar loads Avatar Mini from repo (GensPI/Vidu-S3 or a local
// copy of its layout): avatar-mini/backbone/{bf16,quantized},
// refiner/avatar/quantized, audio_vae/ and lightvae/, plus the Wan2.2 VAE's
// encoder and wav2vec2. The backbone and the refiner load when needed.
func LoadViduS3Avatar(repo string, dev device.Device, o ViduS3AvatarLoadOptions) (*ViduS3Avatar, error) {
	p := &ViduS3Avatar{Dev: dev, Sequential: !o.KeepLoaded, storage16: o.Storage16}
	p.text = &ViduS3{Dev: dev, Sequential: !o.KeepLoaded, storage16: o.Storage16,
		textRepo: o.TextEncoder, encDev: o.EncoderDevice}
	if p.text.textRepo == "" {
		p.text.textRepo = ViduS3TextEncoder
	}
	if p.text.encDev == nil {
		p.text.encDev = dev
	}
	sub := "avatar-mini/backbone/bf16"
	if o.Quantized {
		sub = "avatar-mini/backbone/quantized"
	}
	var err error
	if p.backboneDir, err = viduS3Fetch(repo, sub); err != nil {
		return nil, err
	}
	if p.refinerDir, err = viduS3Fetch(repo, "refiner/avatar/quantized"); err != nil {
		return nil, err
	}
	light, err := viduS3Fetch(repo, "lightvae")
	if err != nil {
		return nil, err
	}
	avae, err := viduS3Fetch(repo, "audio_vae")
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
		p.VAE.SetConv16(dtype.BF16)
	}
	if p.AudioVAE, err = models.LoadViduS3AudioVAE(avae, dev); err != nil {
		return nil, err
	}
	w2v := o.Wav2Vec
	if w2v == "" {
		w2v = ViduS3Wav2Vec
	}
	if w2v, err = viduS3FetchWav2Vec(w2v); err != nil {
		return nil, err
	}
	if p.Wav2Vec, err = models.LoadWav2Vec2(w2v, dev); err != nil {
		return nil, err
	}
	runtime.GC() // the audio VAE's decoder half was read and dropped
	return p, nil
}

// viduS3FetchWav2Vec returns a local wav2vec2 folder: repo itself or its
// Hub snapshot (config, feature extractor, safetensors).
func viduS3FetchWav2Vec(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	cfg, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return "", err
	}
	if _, err := hub.Download(repo, "main", "preprocessor_config.json"); err != nil {
		return "", err
	}
	if _, err := hub.Download(repo, "main", "model.safetensors"); err != nil {
		return "", err
	}
	return filepath.Dir(cfg), nil
}

// EncodePrompt runs T5Gemma's encoder on a caption (ViduS3.EncodePrompt).
func (p *ViduS3Avatar) EncodePrompt(prompt string) (*tensor.Tensor, error) {
	return p.text.EncodePrompt(prompt)
}

// --- audio ----------------------------------------------------------------------

// ViduS3AvatarDuration is the longest whole number of 0.5 s chunks that n
// samples at 48 kHz start (Vidu pads the last chunk with silence).
func ViduS3AvatarDuration(n int) float64 {
	return math.Ceil(float64(n)/viduS3AvatarChunkSamp) * viduS3AvatarChunkSec
}

// ViduS3AvatarLoadAudio is Vidu's load_audio: channels of any rate to
// stereo 48 kHz (mono is duplicated, more than two channels keep the first
// two), resampled linearly as F.interpolate(mode="linear").
func ViduS3AvatarLoadAudio(chans [][]float32, rate int) ([][]float32, error) {
	if len(chans) == 0 || len(chans[0]) == 0 {
		return nil, fmt.Errorf("vidu s3 avatar: empty audio")
	}
	if rate <= 0 {
		return nil, fmt.Errorf("vidu s3 avatar: sample rate %d", rate)
	}
	st := [][]float32{chans[0], chans[0]}
	if len(chans) > 1 {
		st[1] = chans[1]
	}
	out := make([][]float32, 2)
	for c := range st {
		out[c] = ViduS3LinearResample(st[c], rate, ViduS3AvatarSampleRate)
	}
	return out, nil
}

// ViduS3LinearResample is F.interpolate(x, size=round(n·to/from),
// mode="linear", align_corners=False) on one channel.
func ViduS3LinearResample(x []float32, from, to int) []float32 {
	if from == to {
		return append([]float32(nil), x...)
	}
	n := len(x)
	m := int(math.RoundToEven(float64(n) * float64(to) / float64(from)))
	scale := float32(n) / float32(m)
	out := make([]float32, m)
	for i := range m {
		src := (float32(i)+0.5)*scale - 0.5
		if src < 0 {
			src = 0
		}
		i0 := int(src)
		i1 := min(i0+1, n-1)
		l1 := src - float32(i0)
		out[i] = (1-l1)*x[min(i0, n-1)] + l1*x[i1]
	}
	return out
}

// viduS3SincResample is Vidu's windowed-sinc resampler (wav2vec/encoder.py
// sinc_resample, torchaudio's sinc_interp_hann with width 6, rolloff 0.99).
func viduS3SincResample(x []float32, from, to int) []float32 {
	if from == to {
		return append([]float32(nil), x...)
	}
	g := gcd(from, to)
	of, nf := from/g, to/g
	base := float64(min(of, nf)) * 0.99
	width := int(math.Ceil(6 * float64(of) / base))
	taps := 2*width + of
	kern := make([][]float64, nf)
	for j := range nf {
		kern[j] = make([]float64, taps)
		for k := range taps {
			t := (-float64(j)/float64(nf) + float64(k-width)/float64(of)) * base
			t = math.Max(-6, math.Min(6, t))
			w := math.Cos(t * math.Pi / 6 / 2)
			w *= w
			t *= math.Pi
			s := 1.0
			if t != 0 {
				s = math.Sin(t) / t
			}
			kern[j][k] = s * w * base / float64(of)
		}
	}
	L := len(x)
	padded := make([]float64, width+L+width+of)
	for i, v := range x {
		padded[width+i] = float64(v)
	}
	frames := (len(padded)-taps)/of + 1
	target := (nf*L + of - 1) / of
	out := make([]float32, 0, frames*nf)
	for f := range frames {
		for j := range nf {
			var acc float64
			for k, w := range kern[j] {
				acc += w * padded[f*of+k]
			}
			out = append(out, float32(acc))
		}
	}
	if len(out) > target {
		out = out[:target]
	}
	return out
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// viduS3FitAudio is _fit_audio: the stereo 48 kHz track clamped to [-1, 1]
// and cut or padded with silence to whole 0.5 s chunks covering duration.
func viduS3FitAudio(st [][]float32, duration float64) [][]float32 {
	target := max(1, int(duration*ViduS3AvatarSampleRate))
	target = (target + viduS3AvatarChunkSamp - 1) / viduS3AvatarChunkSamp * viduS3AvatarChunkSamp
	out := make([][]float32, 2)
	for c := range 2 {
		out[c] = make([]float32, target)
		for i := range min(target, len(st[c])) {
			out[c][i] = max(-1, min(1, st[c][i]))
		}
	}
	return out
}

func viduS3Stereo(st [][]float32, from, to int, dev device.Device) (*tensor.Tensor, error) {
	n := to - from
	v := make([]float32, 0, 2*n)
	v = append(v, st[0][from:to]...)
	v = append(v, st[1][from:to]...)
	return tensor.New(v, []int{1, 2, n}, dev)
}

// AudioFeatures is _build_avatar_audio: the stereo 48 kHz track st (see
// ViduS3AvatarLoadAudio) fitted to duration (a multiple of 0.5 s), with
// 1/6 s of silence in front, as DAC latents (1, 64, N) and wav2vec2
// features (1, 768, N), N = 8 + 50·duration. The DAC encodes each 0.5 s
// with 5 tokens of context each side; wav2vec2 sees the whole track.
func (p *ViduS3Avatar) AudioFeatures(st [][]float32, duration float64) (dac, speech *tensor.Tensor, err error) {
	if len(st) != 2 {
		return nil, nil, fmt.Errorf("vidu s3 avatar: audio must be stereo (ViduS3AvatarLoadAudio)")
	}
	if math.Abs(duration*2-math.Round(duration*2)) > 1e-6 || duration <= 0 {
		return nil, nil, fmt.Errorf("vidu s3 avatar: duration %g is not a positive multiple of 0.5 s", duration)
	}
	vc := p.AudioVAE.Cfg
	if vc.SampleRate != ViduS3AvatarSampleRate || vc.DownsamplingRatio != 960 {
		return nil, nil, fmt.Errorf("vidu s3 avatar: the audio VAE must be 48 kHz / 960")
	}
	body := viduS3FitAudio(st, duration)
	full := [][]float32{
		append(make([]float32, viduS3AvatarHeadSamp), body[0]...),
		append(make([]float32, viduS3AvatarHeadSamp), body[1]...),
	}
	// DAC: the head alone, then 25-token chunks with context.
	enc := func(src [][]float32, from, to int) (*tensor.Tensor, error) {
		x, err := viduS3Stereo(src, from, to, device.CPU())
		if err != nil {
			return nil, err
		}
		return p.AudioVAE.Encode(x)
	}
	head, err := enc(full, 0, viduS3AvatarHeadSamp)
	if err != nil {
		return nil, nil, err
	}
	parts := []*tensor.Tensor{head}
	stride := vc.DownsamplingRatio
	L := len(body[0])
	tokens := L / stride
	for start := 0; start < tokens; start += models.ViduS3AvatarChunkAudio {
		stop := min(start+models.ViduS3AvatarChunkAudio, tokens)
		left := max(0, (start-viduS3AvatarOverlap)*stride)
		right := min(L, (stop+viduS3AvatarOverlap)*stride)
		z, err := enc(body, left, right)
		if err != nil {
			return nil, nil, err
		}
		drop := start - left/stride
		if z, err = z.Narrow(2, drop, stop-start); err != nil {
			return nil, nil, err
		}
		parts = append(parts, z)
	}
	if dac, err = ops.Concat(parts, 2); err != nil {
		return nil, nil, err
	}
	if dac, err = dac.Contiguous(); err != nil {
		return nil, nil, err
	}
	h, err := p.speechFeatures(full)
	if err != nil {
		return nil, nil, err
	}
	target := h.Dim(0)
	if h, err = h.Permute(1, 0); err != nil {
		return nil, nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, nil, err
	}
	if speech, err = h.Reshape(1, h.Dim(0), target); err != nil {
		return nil, nil, err
	}
	if dac.Dim(2) != target {
		return nil, nil, fmt.Errorf("vidu s3 avatar: %d DAC tokens and %d wav2vec frames", dac.Dim(2), target)
	}
	return dac, speech, nil
}

// speechFeatures is Wav2Vec2Encoder.encode: wav2vec2 on the mono mix of
// the 48 kHz stereo track at 16 kHz, padded until the conv stack makes the
// 50/s token count, (round(50·seconds), hidden).
func (p *ViduS3Avatar) speechFeatures(st [][]float32) (*tensor.Tensor, error) {
	n := len(st[0])
	target := max(1, int(math.RoundToEven(float64(n)/float64(ViduS3AvatarSampleRate)*viduS3AvatarTokenRate)))
	mono := make([]float32, n)
	for i := range n {
		mono[i] = (st[0][i] + st[1][i]) / 2
	}
	a16 := viduS3SincResample(mono, ViduS3AvatarSampleRate, viduS3AvatarW2VRate)
	a16 = viduS3PadToFeatures(a16, target, p.Wav2Vec.Cfg)
	h, err := p.Wav2Vec.Encode(a16)
	if err != nil {
		return nil, err
	}
	if h.Dim(0) < target {
		return nil, fmt.Errorf("vidu s3 avatar: wav2vec made %d frames < %d", h.Dim(0), target)
	}
	if h, err = h.Narrow(0, 0, target); err != nil {
		return nil, err
	}
	return h.Contiguous()
}

// viduS3PadToFeatures is _pad_audio_to_feature_len: the fewest zeros at
// the end for the conv stack to make target frames.
func viduS3PadToFeatures(a []float32, target int, cfg models.Wav2Vec2Config) []float32 {
	if cfg.FeatureLength(len(a)) >= target {
		return a
	}
	lo := len(a)
	cur := cfg.FeatureLength(lo)
	s0 := cfg.ConvStride[0]
	hi := lo + (target-cur)*s0
	for cfg.FeatureLength(hi) < target {
		hi += s0
	}
	for lo+1 < hi {
		mid := (lo + hi) / 2
		if cfg.FeatureLength(mid) >= target {
			hi = mid
		} else {
			lo = mid
		}
	}
	return append(a, make([]float32, hi-len(a))...)
}

// ViduS3AvatarSoundtrack is the track muxed under the video: the stereo
// 48 kHz audio one video frame late (2000 samples of silence in front, as
// the first frame is the portrait), cut or padded to frames video frames.
func ViduS3AvatarSoundtrack(st [][]float32, frames int) [][]float32 {
	n := frames * ViduS3AvatarSampleRate / ViduS3FPS
	lead := ViduS3AvatarSampleRate / ViduS3FPS
	out := make([][]float32, len(st))
	for c := range st {
		out[c] = make([]float32, n)
		if n > lead {
			copy(out[c][lead:], st[c])
		}
	}
	return out
}

// --- generation -----------------------------------------------------------------

// ViduS3AvatarOptions is one avatar video.
type ViduS3AvatarOptions struct {
	// Portrait is the first frame (1, 3, 1, H, W) in [-1, 1] at the
	// backbone size (ViduS3AvatarSize) and PortraitHR the same image at
	// (2H, 2W), the refiner's first reference.
	Portrait, PortraitHR *tensor.Tensor
	// Audio is the stereo 48 kHz voice (ViduS3AvatarLoadAudio) and
	// Duration the seconds to make (a multiple of 0.5; 0: the whole track,
	// rounded up). DAC and Speech, when set, replace the features computed
	// from Audio (AudioFeatures).
	Audio       [][]float32
	Duration    float64
	DAC, Speech *tensor.Tensor
	// Prompt is T5Gemma 9B's encoder output (1, L, 3584) for the caption
	// (EncodePrompt) and Mask its attention mask (nil: all rows).
	Prompt *tensor.Tensor
	Mask   []float32
	Seed   int64
	// BackboneNoise(i) is chunk i's unit noise (1, C, 3, h, w) for i ≥ 1
	// and RefinerNoise(f) frame f's (1, C, 1, 2h, 2w) (defaults: seeded Go
	// generators; Vidu's torch generators are not reproduced).
	BackboneNoise func(i int) *tensor.Tensor
	RefinerNoise  func(frame int) *tensor.Tensor
	// Trace, when set, sees "source", "hr_reference", "low<i>",
	// "refined<i>" and "feedback<i>".
	Trace    func(name string, t *tensor.Tensor)
	Progress func(stage string, i, n int)
}

// ViduS3AvatarSize is Vidu's resolve_resolution: (height, width), multiples
// of 16, about side² pixels with the aspect of w x h.
func ViduS3AvatarSize(side, w, h int) (int, int) {
	r := float64(w) / float64(h)
	hh := math.Sqrt(float64(side*side) / r)
	ww := hh * r
	return max(16, int(math.RoundToEven(hh/16))*16), max(16, int(math.RoundToEven(ww/16))*16)
}

// ViduS3AvatarPixels is load_image: the image resized to w x h with
// Pillow's bicubic filter, as (1, 3, 1, h, w) in [-1, 1].
func ViduS3AvatarPixels(im image.Image, w, h int) (*tensor.Tensor, error) {
	b := im.Bounds()
	src := make([]uint8, 3*b.Dx()*b.Dy())
	i := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bb, _ := im.At(x, y).RGBA()
			src[i], src[i+1], src[i+2] = uint8(r>>8), uint8(g>>8), uint8(bb>>8)
			i += 3
		}
	}
	dst := src
	if b.Dx() != w || b.Dy() != h {
		dst = models.PILBicubicRGB(src, b.Dx(), b.Dy(), w, h)
	}
	px := make([]float32, 3*h*w)
	for j := range w * h {
		for c := range 3 {
			px[c*h*w+j] = float32(dst[3*j+c])/127.5 - 1
		}
	}
	return tensor.New(px, []int{1, 3, 1, h, w}, device.CPU())
}

// Animate makes one avatar video, (1, 3, 1 + 24·duration, 2H, 2W) in
// [-1, 1]; its first frame is the portrait.
func (p *ViduS3Avatar) Animate(o ViduS3AvatarOptions) (*tensor.Tensor, error) {
	por, hr := o.Portrait, o.PortraitHR
	if por == nil || por.Rank() != 5 || por.Dim(1) != 3 || por.Dim(2) != 1 || por.Dim(3)%16 != 0 || por.Dim(4)%16 != 0 {
		return nil, fmt.Errorf("vidu s3 avatar: portrait must be (1, 3, 1, H, W) with H, W multiples of 16")
	}
	if hr == nil || hr.Rank() != 5 || hr.Dim(3) != 2*por.Dim(3) || hr.Dim(4) != 2*por.Dim(4) {
		return nil, fmt.Errorf("vidu s3 avatar: the HR portrait must be (1, 3, 1, 2H, 2W)")
	}
	if o.Prompt == nil {
		return nil, fmt.Errorf("vidu s3 avatar: no prompt hidden states")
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
	dur := o.Duration
	if dur == 0 && len(o.Audio) > 0 {
		dur = ViduS3AvatarDuration(len(o.Audio[0]))
	}
	dac, speech := o.DAC, o.Speech
	if dac == nil || speech == nil {
		var err error
		if dac, speech, err = p.AudioFeatures(o.Audio, dur); err != nil {
			return nil, err
		}
	}
	chunks := 1 + int(math.Round(dur*2))
	need := models.ViduS3AvatarHeadAudio + (chunks-1)*models.ViduS3AvatarChunkAudio
	if dac.Dim(2) < need || speech.Dim(2) < need {
		return nil, fmt.Errorf("vidu s3 avatar: %d audio tokens for %g s (need %d)", dac.Dim(2), dur, need)
	}
	enc := &ViduS3{Dev: p.Dev, VAE: p.VAE}
	source, err := enc.encode(por)
	if err != nil {
		return nil, err
	}
	trace("source", source)
	hrRef, err := enc.encode(hr)
	if err != nil {
		return nil, err
	}
	trace("hr_reference", hrRef)
	C, h, w := source.Dim(1), source.Dim(3), source.Dim(4)
	slice := func(t *tensor.Tensor, from, n int) (*tensor.Tensor, error) {
		s, err := t.Narrow(2, from, n)
		if err != nil {
			return nil, err
		}
		return s.Contiguous()
	}
	audioAt := func(i int) (models.ViduS3AvatarInput, error) {
		from, n := 0, models.ViduS3AvatarHeadAudio
		if i > 0 {
			from, n = models.ViduS3AvatarHeadAudio+(i-1)*models.ViduS3AvatarChunkAudio, models.ViduS3AvatarChunkAudio
		}
		var in models.ViduS3AvatarInput
		var err error
		if in.DAC, err = slice(dac, from, n); err != nil {
			return in, err
		}
		in.Speech, err = slice(speech, from, n)
		return in, err
	}

	// Backbone: the head, then 3 latent frames per 0.5 s.
	if p.Backbone == nil {
		if p.Backbone, err = models.LoadViduS3AvatarBackbone(p.backboneDir, p.Dev, p.storage16); err != nil {
			return nil, err
		}
	}
	in, err := audioAt(0)
	if err != nil {
		return nil, err
	}
	in.Prompt, in.Mask = o.Prompt, o.Mask
	progress("backbone", 0, chunks)
	st, err := p.Backbone.Prefill(source, in)
	if err != nil {
		return nil, err
	}
	low := []*tensor.Tensor{source}
	trace("low0", source)
	rng := rand.New(rand.NewSource(o.Seed))
	for i := 1; i < chunks; i++ {
		progress("backbone", i, chunks)
		var noise *tensor.Tensor
		if o.BackboneNoise != nil {
			noise = o.BackboneNoise(i)
		} else if noise, err = viduS3Normal(rng, 1, C, models.ViduS3AvatarChunkFrames, h, w); err != nil {
			return nil, err
		}
		if in, err = audioAt(i); err != nil {
			return nil, err
		}
		x, err := p.Backbone.Chunk(st, noise, in)
		if err != nil {
			return nil, fmt.Errorf("vidu s3 avatar backbone chunk %d: %w", i, err)
		}
		low = append(low, x)
		trace(fmt.Sprintf("low%d", i), x)
	}
	if p.Sequential && p.backboneDir != "" {
		p.Backbone = nil
		runtime.GC()
	}

	// Refiner + LightVAE: windows [head + chunk 1], chunk 2, ...
	if p.Refiner == nil {
		if p.Refiner, err = models.LoadViduS3RefinerOpts(p.refinerDir, p.Dev, p.storage16); err != nil {
			return nil, err
		}
	}
	p.Refiner.Reset()
	windows := []*tensor.Tensor{low[0]}
	if len(low) > 1 {
		if windows[0], err = ops.Concat(low[:2], 2); err != nil {
			return nil, err
		}
		windows = append(windows, low[2:]...)
	}
	noiseAt := func(f int) (*tensor.Tensor, error) {
		if o.RefinerNoise != nil {
			return o.RefinerNoise(f), nil
		}
		return models.ViduS3RefinerNoise(o.Seed, f, C, 2*h, 2*w)
	}
	dec := p.VAE.NewDecodeSession()
	reference := hrRef
	var frames []*tensor.Tensor
	for i, win := range windows {
		progress("refiner", i, len(windows))
		a, err := slice(dac, models.ViduS3AvatarHeadAudio+i*models.ViduS3AvatarChunkAudio, models.ViduS3AvatarChunkAudio)
		if err != nil {
			return nil, err
		}
		refined, err := p.Refiner.RefineAvatar(win, reference, a, noiseAt)
		if err != nil {
			return nil, fmt.Errorf("vidu s3 avatar refiner window %d: %w", i, err)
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
		if i+1 < len(windows) {
			last, err := viduS3Frame(out, out.Dim(2)-1)
			if err != nil {
				return nil, err
			}
			if reference, err = enc.encode(last); err != nil {
				return nil, err
			}
			trace(fmt.Sprintf("feedback%d", i), reference)
		}
	}
	if p.Sequential && p.refinerDir != "" {
		p.Refiner = nil
		runtime.GC()
	}
	return ops.Concat(frames, 2)
}
