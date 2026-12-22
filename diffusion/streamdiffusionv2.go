package diffusion

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// StreamDiffusionV2 is StreamDiffusionV2's streaming video-to-video
// restyle (github.com/chenfengxu714/StreamDiffusionV2, code and weights
// Apache 2.0): a causal Wan2.1 DiT distilled with DMD to a few steps (CausVid
// style), run one latent frame (4 video frames) at a time against a rolling
// key / value cache of earlier frames with sink frames, the Wan2.1 VAE
// encoding and decoding with its causal cache carried between chunks.
// Each input chunk's latents are mixed with noise at a motion-aware level
// (more motion, less noise; the starting timestep follows), and in stream
// batch mode the steps of consecutive chunks run as one batch: chunk n at
// its first step alongside chunk n − 1 at its second, so every DiT call
// finishes a chunk (StreamDiffusionV2Pipeline, mode "single"; NoBatch is
// "single-wo", all steps of a chunk in turn).
//
// The video is 16 fps at 480 x 832 by default; chunks are 4 frames, the
// first 5.
type StreamDiffusionV2 struct {
	Transformer *models.WanTransformer
	VAE         *models.WanVAE
	Wan         *Wan // text encoder and tokenizer (nil: pass prompt states to Start)
	Cfg         StreamDiffusionV2Config
	Dev         device.Device
	// Noise, when set, supplies the standard normal draws (shaped (1, z, f,
	// h, w)) in the pipeline's order, to match a reference run; else they
	// come from a PCG seeded with Seed.
	Noise func(shape []int) (*tensor.Tensor, error)
	Seed  uint64
}

// StreamDiffusionV2Config is the release's configs/wan_causal_dmd_v2v.yaml
// with run_v2v.sh's choices.
type StreamDiffusionV2Config struct {
	// Steps are the timesteps of a chunk's denoising (the first replaced by
	// the motion-aware one): the first --step entries of 700, 500, 400, 200
	// (1.3B: 2 steps, 14B: 1).
	Steps []int
	// CacheFrames is num_kv_cache, SinkFrames num_sink_tokens (latent frames)
	// and AdaptSink adapt_sink_threshold (≤ -1: no sink refresh).
	CacheFrames, SinkFrames int
	AdaptSink               float64
	// NoiseScale is the noise mixed into the first chunk's latents (0.8);
	// later chunks move from it with the input's motion.
	NoiseScale float64
	// Refresh is t_refresh: when the stream reaches this latent frame, its
	// RoPE position goes back to CacheFrames − 1 and the cached keys are
	// re-rotated to follow (0: never, as the offline run_inference).
	Refresh int
	// NoBatch denoises each chunk with all steps in turn (mode "single-wo"):
	// every chunk comes out at once, at len(Steps) DiT calls a chunk instead
	// of one.
	NoBatch bool
	// NormalizeLatents normalises the encoded latents with the VAE's
	// statistics (--normalize_latents; the release does not by default).
	NormalizeLatents bool
	// TextLen is the transformer's text length (512): prompt states are
	// zero-padded to it.
	TextLen int
}

// StreamDiffusionV2Defaults is the 1.3B model's default run.
func StreamDiffusionV2Defaults() StreamDiffusionV2Config {
	return StreamDiffusionV2Config{Steps: []int{700, 500}, CacheFrames: 6, SinkFrames: 3, AdaptSink: 0.2,
		NoiseScale: 0.8, Refresh: 50, TextLen: 512}
}

// StreamDiffusionV2Repo is the release's Hub repo; its 1.3B and 14B
// generators are wan_causal_dmd_v2v/model.pt and wan_causal_dmd_v2v_14b/model.pt.
const StreamDiffusionV2Repo = "jerryfeng/StreamDiffusionV2"

// StreamDiffusionV2LoadOptions choose the checkpoints.
type StreamDiffusionV2LoadOptions struct {
	// Generator is the causal DiT: a model.pt path, or "" for the release's
	// 1.3B (downloaded, 5.7 GB F32); "14b" picks the 14B one (28.6 GB).
	Generator string
	// WanRepo holds the text encoder, tokenizer, VAE and the transformer's
	// config (default Wan-AI/Wan2.1-T2V-1.3B-Diffusers, or the 14B one).
	WanRepo string
	Wan     WanLoadOptions // precision, streaming and so on (Transformer is set here)
}

// LoadStreamDiffusionV2 loads the generator with Wan2.1's UMT5, tokenizer and
// VAE.
func LoadStreamDiffusionV2(dev device.Device, o StreamDiffusionV2LoadOptions) (*StreamDiffusionV2, error) {
	cfg := StreamDiffusionV2Defaults()
	gen := o.Generator
	big := strings.EqualFold(gen, "14b")
	if gen == "" || big {
		file := "wan_causal_dmd_v2v/model.pt"
		if big {
			file = "wan_causal_dmd_v2v_14b/model.pt"
		}
		p, err := hub.Download(StreamDiffusionV2Repo, "main", file)
		if err != nil {
			return nil, err
		}
		gen = p
	}
	if big {
		cfg.Steps = []int{700}
	}
	repo := o.WanRepo
	if repo == "" {
		repo = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
		if big {
			repo = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
		}
	}
	wo := o.Wan
	wo.Transformer = gen
	w, err := LoadWan(repo, dev, wo)
	if err != nil {
		return nil, err
	}
	if w.ExpandTimesteps || w.Boundary > 0 || w.ImageConcat || w.DMD != nil {
		return nil, fmt.Errorf("streamdiffusionv2: %s is not a Wan2.1 text-to-video pipeline", repo)
	}
	if w.Transformer == nil {
		if err := w.loadTransformer(); err != nil {
			return nil, err
		}
	}
	if w.TextEncoder == nil {
		if err := w.loadEncoder(); err != nil {
			return nil, err
		}
	}
	return &StreamDiffusionV2{Transformer: w.Transformer, VAE: w.VAE, Wan: w, Cfg: cfg, Dev: dev}, nil
}

// EncodePrompt is the prompt's UMT5 states (1, TextLen, 4096), zero past its
// tokens.
func (p *StreamDiffusionV2) EncodePrompt(prompt string) (*tensor.Tensor, error) {
	if p.Wan == nil {
		return nil, fmt.Errorf("streamdiffusionv2: no text encoder loaded")
	}
	ids, err := p.Wan.tokenize(prompt, p.Cfg.TextLen)
	if err != nil {
		return nil, err
	}
	return p.Wan.EncodeIDs(ids, p.Cfg.TextLen)
}

// SDV2Timings are a stream's accumulated host times (device work finishes
// inside the next read-back, so with an asynchronous GPU the split between
// stages is approximate; the total is not).
type SDV2Timings struct {
	Encode, DiT, Decode time.Duration
	Chunks, Frames      int
}

// SDV2Stream is one streaming session: the KV and VAE caches, the stream
// batch and the motion-aware noise state.
type SDV2Stream struct {
	p      *StreamDiffusionV2
	cross  *models.WanCrossKV
	kv     *models.WanKVCache
	enc    *models.WanEncodeSession
	dec    *models.WanDecodeSession
	rng    *rand.Rand
	steps  []int
	hidden *tensor.Tensor // stream batch (B, z, 1, h, w)
	starts []int          // each stream-batch slot's token position
	next   int            // the next chunk's token position
	ns0    float64
	last   []float32 // the previous chunk's last input frame (3·H·W, [-1, 1])
	busy   int       // chunks pushed (stream batch: outputs start at len(Steps))
	fsl    int
	H, W   int

	// NoiseScale and CurrentStep are the last chunk's motion-aware noise
	// level and starting timestep; Latents the last output's denoised
	// latents (1, z, f, h, w) before decoding.
	NoiseScale  float64
	CurrentStep int
	Latents     *tensor.Tensor
	Times       SDV2Timings
}

// Start begins a stream with prompt states text (1, L, text_dim; from
// EncodePrompt) and the first 5 frames (1, 3, 5, H, W) in [-1, 1] (H and W
// multiples of 16), returning their restyled frames (1, 3, 5, H, W) in [0, 1].
func (p *StreamDiffusionV2) Start(text, first *tensor.Tensor) (*SDV2Stream, *tensor.Tensor, error) {
	cfg := p.Cfg
	if len(cfg.Steps) == 0 {
		return nil, nil, fmt.Errorf("streamdiffusionv2: no steps")
	}
	if first.Rank() != 5 || first.Dim(0) != 1 || first.Dim(1) != 3 || first.Dim(2) != 5 {
		return nil, nil, fmt.Errorf("streamdiffusionv2: first chunk %v, want (1, 3, 5, H, W)", first.Shape())
	}
	H, W := first.Dim(3), first.Dim(4)
	if H%16 != 0 || W%16 != 0 {
		return nil, nil, fmt.Errorf("streamdiffusionv2: %d x %d is not a multiple of 16", W, H)
	}
	s := &SDV2Stream{p: p, steps: append([]int(nil), cfg.Steps...), ns0: cfg.NoiseScale, NoiseScale: cfg.NoiseScale,
		CurrentStep: -1, H: H, W: W, rng: rand.New(rand.NewPCG(p.Seed, p.Seed^0x5d2))}
	if text.Dim(1) < cfg.TextLen {
		pad, err := tensor.Zeros(dtype.F32, []int{1, cfg.TextLen - text.Dim(1), text.Dim(2)}, text.Device())
		if err != nil {
			return nil, nil, err
		}
		if text, err = ops.Concat([]*tensor.Tensor{text, pad}, 1); err != nil {
			return nil, nil, err
		}
	}
	var err error
	if text, err = text.To(p.Dev); err != nil {
		return nil, nil, err
	}
	if s.cross, err = p.Transformer.NewCrossKV(text); err != nil {
		return nil, nil, err
	}
	s.enc, s.dec = p.VAE.NewEncodeSession(), p.VAE.NewDecodeSession()
	t0 := time.Now()
	if first, err = first.To(p.Dev); err != nil {
		return nil, nil, err
	}
	if s.last, err = lastFrame(first); err != nil {
		return nil, nil, err
	}
	noisy, err := s.encode(first, cfg.NoiseScale)
	if err != nil {
		return nil, nil, err
	}
	t1 := time.Now()
	lh, lw := noisy.Dim(3), noisy.Dim(4)
	s.fsl = (lh / 2) * (lw / 2)
	if s.kv, err = p.Transformer.NewKVCache(1, s.fsl, cfg.CacheFrames, cfg.SinkFrames, cfg.AdaptSink, len(s.steps), p.Dev); err != nil {
		return nil, nil, err
	}
	x0, err := s.denoiseAll(noisy, 0)
	if err != nil {
		return nil, nil, err
	}
	s.next = noisy.Dim(2) * s.fsl
	if B := len(s.steps); !cfg.NoBatch && B > 1 {
		if err := s.kv.Expand(B); err != nil {
			return nil, nil, err
		}
		if s.hidden, err = tensor.Zeros(dtype.F32, []int{B, noisy.Dim(1), 1, lh, lw}, p.Dev); err != nil {
			return nil, nil, err
		}
		s.starts = make([]int, B)
		for i := range s.starts {
			s.starts[i] = s.next
		}
	}
	t2 := time.Now()
	out, err := s.decode(x0)
	if err != nil {
		return nil, nil, err
	}
	s.Times.Encode += t1.Sub(t0)
	s.Times.DiT += t2.Sub(t1)
	s.Times.Decode += time.Since(t2)
	s.Times.Chunks++
	s.Times.Frames += out.Dim(2)
	return s, out, nil
}

// Push restyles the next 4 frames (1, 3, 4, H, W) in [-1, 1]. In stream
// batch mode the result lags: the first len(Steps) − 1 pushes return nil,
// then each returns the 4 frames of the chunk pushed len(Steps) − 1 earlier
// (Flush drains the rest).
func (s *SDV2Stream) Push(chunk *tensor.Tensor) (*tensor.Tensor, error) {
	if chunk.Rank() != 5 || chunk.Dim(0) != 1 || chunk.Dim(1) != 3 || chunk.Dim(2) != 4 || chunk.Dim(3) != s.H || chunk.Dim(4) != s.W {
		return nil, fmt.Errorf("streamdiffusionv2: chunk %v, want (1, 3, 4, %d, %d)", chunk.Shape(), s.H, s.W)
	}
	t0 := time.Now()
	chunk, err := chunk.To(s.p.Dev)
	if err != nil {
		return nil, err
	}
	ns, step, err := s.motion(chunk)
	if err != nil {
		return nil, err
	}
	s.NoiseScale, s.CurrentStep = ns, step
	noisy, err := s.encode(chunk, ns)
	if err != nil {
		return nil, err
	}
	s.Times.Encode += time.Since(t0)
	return s.step(noisy, &step)
}

// Flush runs len(Steps) − 1 noise-only chunks through the stream batch and
// returns the frames of the chunks still in it (none with NoBatch).
func (s *SDV2Stream) Flush() ([]*tensor.Tensor, error) {
	if s.hidden == nil {
		return nil, nil
	}
	var outs []*tensor.Tensor
	sh := s.hidden.Shape().Dims()
	for range s.hidden.Dim(0) - 1 {
		n, err := s.noise([]int{1, sh[1], 1, sh[3], sh[4]})
		if err != nil {
			return nil, err
		}
		o, err := s.step(n, nil)
		if err != nil {
			return nil, err
		}
		if o != nil {
			outs = append(outs, o)
		}
	}
	return outs, nil
}

// step denoises one latent frame (1, z, 1, h, w) of noisy input
// (denoise_chunk after the first chunk), current_step replacing the first
// timestep when set.
func (s *SDV2Stream) step(noisy *tensor.Tensor, current *int) (*tensor.Tensor, error) {
	cfg := s.p.Cfg
	t0 := time.Now()
	if cfg.Refresh > 0 && s.next/s.fsl >= cfg.Refresh {
		s.next = cfg.CacheFrames*s.fsl - s.fsl
	}
	c0 := s.next
	s.next += s.fsl
	if current != nil {
		s.steps[0] = *current
	}
	var out *tensor.Tensor
	if s.hidden == nil {
		x0, err := s.denoiseAll(noisy, c0)
		if err != nil {
			return nil, err
		}
		out = x0
	} else {
		B := s.hidden.Dim(0)
		prev, err := narrowRows(s.hidden, 0, B-1)
		if err != nil {
			return nil, err
		}
		x, err := ops.Concat([]*tensor.Tensor{noisy, prev}, 0)
		if err != nil {
			return nil, err
		}
		copy(s.starts[1:], s.starts[:B-1])
		s.starts[0] = c0
		x0, err := s.predict(x, s.steps, s.starts)
		if err != nil {
			return nil, err
		}
		rows := make([]*tensor.Tensor, B)
		for i := range B {
			if rows[i], err = narrowRows(x0, i, 1); err != nil {
				return nil, err
			}
			if i < B-1 {
				if rows[i], err = s.renoise(rows[i], s.steps[i+1]); err != nil {
					return nil, err
				}
			}
		}
		if s.hidden, err = ops.Concat(rows, 0); err != nil {
			return nil, err
		}
		s.busy++
		if s.busy < B {
			s.Times.DiT += time.Since(t0)
			return nil, nil
		}
		out = rows[B-1]
	}
	t1 := time.Now()
	frames, err := s.decode(out)
	if err != nil {
		return nil, err
	}
	s.Times.DiT += t1.Sub(t0)
	s.Times.Decode += time.Since(t1)
	s.Times.Chunks++
	s.Times.Frames += frames.Dim(2)
	return frames, nil
}

// denoiseAll runs every step on x (1, z, f, h, w) at token position start
// (prepare, and inference_wo_batch): x0, re-noised to each next timestep.
func (s *SDV2Stream) denoiseAll(x *tensor.Tensor, start int) (*tensor.Tensor, error) {
	var x0 *tensor.Tensor
	var err error
	for i, t := range s.steps {
		if x0, err = s.predict(x, []int{t}, []int{start}); err != nil {
			return nil, err
		}
		if i < len(s.steps)-1 {
			if x, err = s.renoise(x0, s.steps[i+1]); err != nil {
				return nil, err
			}
		}
	}
	return x0, nil
}

// predict is the generator's clean-latent prediction x0 = x − σ(t)·v for
// each batch element of x (B, z, f, h, w) at its timestep and position.
func (s *SDV2Stream) predict(x *tensor.Tensor, ts, starts []int) (*tensor.Tensor, error) {
	B := x.Dim(0)
	tf := make([]float32, B)
	for i := range B {
		tf[i] = float32(ts[i])
	}
	v, err := s.p.Transformer.ForwardCached(x, tf, s.cross, s.kv, starts[:B])
	if err != nil {
		return nil, err
	}
	rows := make([]*tensor.Tensor, B)
	for i := range B {
		xi, vi := x, v
		if B > 1 {
			if xi, err = narrowRows(x, i, 1); err != nil {
				return nil, err
			}
			if vi, err = narrowRows(v, i, 1); err != nil {
				return nil, err
			}
		}
		if rows[i], err = axpy(xi, float32(-wanDMDSigma(int64(ts[i]))), vi); err != nil {
			return nil, err
		}
	}
	if B == 1 {
		return rows[0], nil
	}
	return ops.Concat(rows, 0)
}

// renoise is FlowMatchScheduler.add_noise: (1 − σ(t))·x0 + σ(t)·noise.
func (s *SDV2Stream) renoise(x0 *tensor.Tensor, t int) (*tensor.Tensor, error) {
	n, err := s.noise(x0.Shape().Dims())
	if err != nil {
		return nil, err
	}
	sig := float32(wanDMDSigma(int64(t)))
	a, err := ops.Affine(x0, float64(1-sig), 0)
	if err != nil {
		return nil, err
	}
	return axpy(a, sig, n)
}

// noise is a standard normal tensor of shape on the device.
func (s *SDV2Stream) noise(shape []int) (*tensor.Tensor, error) {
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

// encode is the VAE's streaming encode of frames, mixed with noise at scale
// ns: noise·ns + latents·(1 − ns).
func (s *SDV2Stream) encode(frames *tensor.Tensor, ns float64) (*tensor.Tensor, error) {
	lat, err := s.enc.Encode(frames)
	if err != nil {
		return nil, err
	}
	if s.p.Cfg.NormalizeLatents {
		if lat, err = s.p.VAE.NormalizeLatents(lat); err != nil {
			return nil, err
		}
	}
	n, err := s.noise(lat.Shape().Dims())
	if err != nil {
		return nil, err
	}
	if n, err = ops.Affine(n, ns, 0); err != nil {
		return nil, err
	}
	return axpy(n, float32(1-ns), lat)
}

// decode is stream_decode_to_pixel: the latents rounded to BF16 (as the
// release hands them to its BF16 VAE), de-normalised, decoded with the
// cache, mapped to [0, 1].
func (s *SDV2Stream) decode(x0 *tensor.Tensor) (*tensor.Tensor, error) {
	s.Latents = x0
	h, err := x0.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	src := tensor.MustSlice[float32](h)
	r := make([]float32, len(src))
	for i, f := range src {
		r[i] = roundBF16(f)
	}
	z, err := tensor.New(r, h.Shape().Dims(), s.p.Dev)
	if err != nil {
		return nil, err
	}
	if z, err = s.p.VAE.DenormalizeLatents(z); err != nil {
		return nil, err
	}
	v, err := s.dec.Decode(z)
	if err != nil {
		return nil, err
	}
	if v, err = ops.Affine(v, 0.5, 0.5); err != nil {
		return nil, err
	}
	return ops.Clamp(v, 0, 1)
}

// roundBF16 rounds f to the nearest BF16 value (ties to even).
func roundBF16(f float32) float32 {
	b := math.Float32bits(f)
	if b&0x7f800000 == 0x7f800000 {
		return f
	}
	b += 0x7fff + (b>>16)&1
	return math.Float32frombits(b & 0xffff0000)
}

// motion is compute_noise_scale_and_step: the largest RMS change between
// consecutive frames of [previous chunk's last frame, chunk] (frames in
// [-1, 1]), over 0.2 and clipped to 1, lowers the noise scale from its first
// value: ns' = (ns0 − 0.1·d)·0.9 + ns·0.1; the starting timestep is
// int(1000·ns') − 100.
func (s *SDV2Stream) motion(chunk *tensor.Tensor) (float64, int, error) {
	c, err := chunk.To(device.CPU())
	if err != nil {
		return 0, 0, err
	}
	if c, err = c.Contiguous(); err != nil {
		return 0, 0, err
	}
	px := tensor.MustSlice[float32](c) // (1, 3, 4, H, W)
	F, HW := c.Dim(2), s.H*s.W
	frame := func(f int) []float32 {
		out := make([]float32, 3*HW)
		for ch := range 3 {
			copy(out[ch*HW:(ch+1)*HW], px[(ch*F+f)*HW:(ch*F+f+1)*HW])
		}
		return out
	}
	prev := s.last
	var top float32
	for f := range F {
		cur := frame(f)
		var sum float64
		for i := range cur {
			d := cur[i] - prev[i]
			sum += float64(d * d)
		}
		top = max(top, float32(math.Sqrt(float64(float32(sum/float64(len(cur)))))))
		prev = cur
	}
	s.last = prev
	d := float64(min(max(top/0.2, 0), 1))
	ns := (s.ns0-0.1*d)*0.9 + s.NoiseScale*0.1
	return ns, int(1000*ns) - 100, nil
}

// lastFrame is the last frame of a clip (1, 3, F, H, W) as 3·H·W values.
func lastFrame(clip *tensor.Tensor) ([]float32, error) {
	l, err := clip.Narrow(2, clip.Dim(2)-1, 1)
	if err != nil {
		return nil, err
	}
	if l, err = l.To(device.CPU()); err != nil {
		return nil, err
	}
	if l, err = l.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](l)...), nil
}

// narrowRows is x[start : start+n] along dim 0, contiguous.
func narrowRows(x *tensor.Tensor, start, n int) (*tensor.Tensor, error) {
	r, err := x.Narrow(0, start, n)
	if err != nil {
		return nil, err
	}
	return r.Contiguous()
}

// StreamDiffusionV2Clip is frames resized to w x h (Lanczos) as a clip (1,
// 3, F, h, w) in [-1, 1] on the CPU.
func StreamDiffusionV2Clip(frames []image.Image, w, h int) (*tensor.Tensor, error) {
	F := len(frames)
	px := make([]float32, 3*F*h*w)
	for f, img := range frames {
		rgb, iw, ih := models.ImageRGB(img)
		if iw != w || ih != h {
			rgb = models.ResizeRGBLanczos(rgb, iw, ih, w, h)
		}
		for c := range 3 {
			for i := range h * w {
				px[(c*F+f)*h*w+i] = float32(rgb[i*3+c])/255*2 - 1
			}
		}
	}
	return tensor.New(px, []int{1, 3, F, h, w}, device.CPU())
}

// Cache is the stream's KV cache (its counters say how often the sink was
// refreshed and the cache realigned).
func (s *SDV2Stream) Cache() *models.WanKVCache { return s.kv }
