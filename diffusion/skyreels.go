package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// SkyReels-V2's pipeline classes (diffusers' skyreels_v2).
const (
	SkyReelsDFClass  = "SkyReelsV2DiffusionForcingPipeline"
	SkyReelsDFI2V    = "SkyReelsV2DiffusionForcingImageToVideoPipeline"
	SkyReelsDFV2V    = "SkyReelsV2DiffusionForcingVideoToVideoPipeline"
	SkyReelsT2VClass = "SkyReelsV2Pipeline"
)

// IsSkyReelsClass reports whether a model_index class is a SkyReels-V2
// pipeline Light runs.
func IsSkyReelsClass(c string) bool {
	return c == SkyReelsDFClass || c == SkyReelsDFI2V || c == SkyReelsDFV2V || c == SkyReelsT2VClass
}

// SkyReels is SkyReels-V2 (Skywork): Wan2.1's text encoder, VAE and DiT
// (models.SkyReelsTransformerClass: an fps embedding and block-causal
// attention) with, for the diffusion-forcing (DF) checkpoints, diffusers'
// SkyReelsV2DiffusionForcingPipeline: one timestep per latent frame, the
// frames denoised in a staggered wave (ar_step) in causal blocks, each with
// its own flow UniPC, and long videos as overlapping windows, each
// continuing from the last frames of the one before. The DF folders also
// run image-to-video (the image's latent as a clean first frame, as
// SkyReelsV2DiffusionForcingImageToVideoPipeline). The plain T2V
// checkpoints (SkyReelsV2Pipeline) sample as Wan2.1 does.
type SkyReels struct {
	*Wan
	DF        bool // a diffusion-forcing pipeline
	cfgBlocks int  // the transformer config's num_frame_per_block
}

// LoadSkyReels loads a SkyReels-V2 Diffusers folder or Hub repo such as
// Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers.
func LoadSkyReels(repo string, dev device.Device, o WanLoadOptions) (*SkyReels, error) {
	w, err := loadWan(repo, dev, o, SkyReelsDFClass, SkyReelsDFI2V, SkyReelsDFV2V, SkyReelsT2VClass)
	if err != nil {
		return nil, err
	}
	if w.inC != w.VAE.Cfg.ZDim {
		return nil, fmt.Errorf("skyreels: transformer in_channels %d (the image-to-video checkpoints with a CLIP image encoder are not supported)", w.inC)
	}
	cfg, err := models.ReadWanConfig(w.ExpertConfigDir(1))
	if err != nil {
		return nil, err
	}
	if cfg.Class != models.SkyReelsTransformerClass {
		return nil, fmt.Errorf("skyreels: transformer is a %q, not a %s", cfg.Class, models.SkyReelsTransformerClass)
	}
	p := &SkyReels{Wan: w, cfgBlocks: max(1, cfg.NumFramePerBlock)}
	raw, err := os.ReadFile(filepath.Join(w.dir, "model_index.json"))
	if err != nil {
		return nil, err
	}
	var idx struct {
		Class string `json:"_class_name"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	p.DF = idx.Class != SkyReelsT2VClass
	return p, nil
}

// SkyReelsOptions control one SkyReels-V2 generation (diffusers'
// SkyReelsV2DiffusionForcingPipeline arguments where named alike).
type SkyReelsOptions struct {
	Prompt, NegativePrompt string
	PromptIDs, NegativeIDs []int64 // replace the tokenized prompts
	// Image, with a DF pipeline, is the first frame (resized to Width x
	// Height): its latent is the first latent frame, clean.
	Image         image.Image
	Width, Height int // default 960 x 544 (multiples of 16)
	// Frames is the clip length, 1 + 4k (others round down as diffusers
	// does); default 97. Longer than BaseFrames needs OverlapHistory.
	Frames int
	// BaseFrames is the window the DiT denoises at once (DF): default 97
	// (540P; 121 above 960 x 544 pixels).
	BaseFrames int
	// OverlapHistory (DF, frames) extends past BaseFrames: each later window
	// starts from the last OverlapHistory frames of the clip so far (17 or
	// 37 recommended). 0: one window.
	OverlapHistory int
	// AddNoiseCondition (DF) noises those history frames to this timestep
	// at every step (x·(1 − a/1000) + noise·a/1000; 20 recommended, up to 50).
	AddNoiseCondition float64
	// PixelHistory extends as the Skywork release does instead of as
	// diffusers: each window is decoded, the last OverlapHistory frames of
	// the clip so far are encoded again by the VAE as the next window's
	// history, and the clip is the windows' decoded frames. Diffusers hands
	// the next window the history's latents as they are; with the
	// 1.3B DF model such clips break up into noise after the first window
	// (the history then starts on a latent the VAE made for four frames,
	// where the model expects one made for a single frame). The result then
	// holds no latents.
	PixelHistory bool
	// ARStep (DF) is the lag in steps between causal blocks (0: all frames
	// together; 5 with CausalBlockSize 5 for the asynchronous mode).
	ARStep int
	// CausalBlockSize (DF) is the latent frames per causal block (0: the
	// transformer config's, 1 for the released checkpoints).
	CausalBlockSize   int
	FPS               int     // the frame rate the clip is conditioned on; default 24
	Steps             int     // default 30
	Guidance          float32 // classifier-free guidance; default 6 (5 image-to-video)
	Shift             float64 // flow shift; default 8 (5 image-to-video)
	MaxSequenceLength int     // default 512
	Seed              uint64
	// Draw, when set, replaces Light's normal draws in the order diffusers
	// makes them (each window's latents, then the history noise of each
	// step), to match a reference run.
	Draw        func(shape []int) (*tensor.Tensor, error)
	SeparateCFG bool
	// Velocity, when set, replaces the guided DiT (tests: a reference's
	// predictions through Light's scheduling).
	Velocity func(window, step int, in *tensor.Tensor, ts []float32) (*tensor.Tensor, error)
	OnStep   func(s SkyReelsStep)
	OnFrames func(frames *tensor.Tensor) error // as WanOptions.OnFrames
}

// SkyReelsStep reports progress: step Step of Steps in window Window of
// Windows.
type SkyReelsStep struct{ Window, Windows, Step, Steps int }

func (o *SkyReelsOptions) defaults(df bool) {
	if o.Width == 0 {
		o.Width = 960
	}
	if o.Height == 0 {
		o.Height = 544
	}
	if o.Frames == 0 {
		o.Frames = 97
	}
	if o.BaseFrames == 0 {
		o.BaseFrames = 97
		if o.Width*o.Height > 960*544 {
			o.BaseFrames = 121
		}
	}
	if o.FPS == 0 {
		o.FPS = 24
	}
	if o.Steps == 0 {
		o.Steps = 30
		if !df {
			o.Steps = 50
		}
	}
	i2v := o.Image != nil
	if o.Guidance == 0 {
		o.Guidance = 6
		if i2v {
			o.Guidance = 5
		}
	}
	if o.Shift == 0 {
		o.Shift = 8
		if i2v {
			o.Shift = 5
		}
	}
	if o.MaxSequenceLength == 0 {
		o.MaxSequenceLength = 512
	}
}

// SkyReelsTimestepMatrix is the pipeline's generate_timestep_matrix for
// windows that fit the model (the window's start is always frame 0): per
// row (a DiT pass) every latent frame's timestep and whether its scheduler
// steps. steps is the scheduler's timesteps; the first preReady frames
// (rounded down to blocks) are clean; frames go in blocks of block, each
// lagging the one before by arStep steps.
func SkyReelsTimestepMatrix(frames int, steps []int64, arStep, preReady, block int) (rows [][]int64, update [][]bool) {
	n := len(steps)
	iters := n + 1
	nb := frames / block
	tmpl := append(append([]int64{999}, steps...), 0)
	pre := make([]int, nb)
	for i := range min(preReady/block, nb) {
		pre[i] = iters
	}
	done := func() bool {
		for _, v := range pre {
			if v < iters-1 {
				return false
			}
		}
		return true
	}
	for !done() {
		row := make([]int, nb)
		for i := range nb {
			if i == 0 || pre[i-1] >= iters-1 {
				row[i] = pre[i] + 1
			} else {
				row[i] = row[i-1] - arStep
			}
		}
		ts := make([]int64, 0, nb*block)
		up := make([]bool, 0, nb*block)
		for i := range nb {
			row[i] = min(max(row[i], 0), iters)
			for range block {
				ts = append(ts, tmpl[row[i]])
				up = append(up, row[i] != pre[i] && row[i] != iters)
			}
		}
		rows, update = append(rows, ts), append(update, up)
		pre = row
	}
	return rows, update
}

// Generate runs text-to-video (image-to-video with Image).
func (p *SkyReels) Generate(o SkyReelsOptions) (*WanResult, error) {
	o.defaults(p.DF)
	if !p.DF {
		if o.Image != nil || o.OverlapHistory > 0 || o.ARStep > 0 {
			return nil, fmt.Errorf("skyreels: images, extension and ar_step need a diffusion-forcing (DF) checkpoint")
		}
		tr, err := p.expert(1)
		if err != nil {
			return nil, err
		}
		tr.SampleFPS = o.FPS
		p.Scheduler.FlowShift = o.Shift
		return p.Wan.Generate(WanOptions{Prompt: o.Prompt, NegativePrompt: o.NegativePrompt, PromptIDs: o.PromptIDs,
			NegativeIDs: o.NegativeIDs, Width: o.Width, Height: o.Height, Frames: o.Frames, Steps: o.Steps,
			Guidance: o.Guidance, MaxSequenceLength: o.MaxSequenceLength, Seed: o.Seed, SeparateCFG: o.SeparateCFG,
			OnFrames: o.OnFrames})
	}
	ss, tsc := p.VAE.SpatialScale(), p.VAE.TemporalScale()
	if o.Width%(2*ss) != 0 || o.Height%(2*ss) != 0 {
		return nil, fmt.Errorf("skyreels: width and height must be multiples of %d", 2*ss)
	}
	if o.Frames%tsc != 1 {
		o.Frames = o.Frames/tsc*tsc + 1
	}
	long := o.OverlapHistory > 0 && o.Frames > o.BaseFrames
	if o.Frames > o.BaseFrames && !long {
		return nil, fmt.Errorf("skyreels: %d frames exceed the %d-frame window: set an overlap (17 or 37) to extend", o.Frames, o.BaseFrames)
	}
	block := o.CausalBlockSize
	if block <= 0 {
		block = p.cfgBlocks
	}
	cfg := o.Guidance > 1
	pt := newPhaseTimer()
	var embeds, negEmbeds *tensor.Tensor
	var ids []int64
	var err error
	if o.Velocity == nil {
		if embeds, negEmbeds, ids, err = p.promptStates(o.Prompt, o.NegativePrompt, o.PromptIDs, o.NegativeIDs, o.MaxSequenceLength, cfg, pt); err != nil {
			return nil, err
		}
	}
	var tr *models.WanTransformer
	if o.Velocity == nil {
		if tr, err = p.expert(1); err != nil {
			return nil, err
		}
		tr.SampleFPS = o.FPS
		tr.Cfg.NumFramePerBlock = block // diffusers' _set_ar_attention
	}
	var both *tensor.Tensor
	if cfg && !o.SeparateCFG && o.Velocity == nil {
		if both, err = ops.Concat([]*tensor.Tensor{embeds, negEmbeds}, 0); err != nil {
			return nil, err
		}
	}
	C, h, w := p.VAE.Cfg.ZDim, o.Height/ss, o.Width/ss
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	draw := o.Draw
	if draw == nil {
		draw = func(shape []int) (*tensor.Tensor, error) {
			n := 1
			for _, d := range shape {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			return tensor.New(v, shape, p.Dev)
		}
	}
	var cond *tensor.Tensor
	if o.Image != nil {
		if cond, err = p.imageLatent(o.Image, o.Width, o.Height); err != nil {
			return nil, err
		}
		pt.mark("encode image", cond)
	}
	total := (o.Frames-1)/tsc + 1
	base, overlap, windows := total, 0, 1
	if long {
		base = (o.BaseFrames-1)/tsc + 1
		overlap = (o.OverlapHistory-1)/tsc + 1
		if overlap >= base {
			return nil, fmt.Errorf("skyreels: an overlap of %d frames leaves nothing new in a %d-frame window", o.OverlapHistory, o.BaseFrames)
		}
		windows = 1 + (total-base-1)/(base-overlap) + 1
	}
	sched := *p.Scheduler
	sched.FlowShift = o.Shift
	sched.AliasLast = true // as the pipeline steps views of its latents
	sched.SetTimesteps(o.Steps)
	var acc []*tensor.Tensor    // the clip's latent frames (1, C, 1, h, w)
	var pixels []*tensor.Tensor // PixelHistory: the windows' new frames (1, 3, f, H, W) in [-1, 1] on the CPU
	for win := range windows {
		cur := base
		var prefix []*tensor.Tensor
		if win > 0 {
			if o.PixelHistory {
				if prefix, err = p.skyReelsHistory(pixels, o.OverlapHistory); err != nil {
					return nil, err
				}
			} else {
				prefix = acc[len(acc)-overlap:]
			}
			prefix = prefix[:len(prefix)-len(prefix)%block]
			finished := win*(base-overlap) + overlap
			cur = min(total-finished+overlap, base)
		}
		noise, err := draw([]int{1, C, cur, h, w})
		if err != nil {
			return nil, err
		}
		x, err := splitFrames(noise)
		if err != nil {
			return nil, err
		}
		copy(x, prefix)
		ready := len(prefix)
		if win == 0 && cond != nil {
			x[0], ready = cond, 1
		}
		scheds := make([]*FlowUniPC, cur)
		for f := range scheds {
			s := sched
			s.SetTimesteps(o.Steps)
			scheds[f] = &s
		}
		rows, update := SkyReelsTimestepMatrix(cur, sched.Timesteps, o.ARStep, ready, block)
		for i, row := range rows {
			ts := make([]float32, cur)
			for f, t := range row {
				ts[f] = float32(t)
			}
			in, err := ops.Concat(x, 2)
			if err != nil {
				return nil, err
			}
			if o.AddNoiseCondition > 0 && ready > 0 {
				if in, err = skyReelsNoiseHistory(in, ready, o.AddNoiseCondition, draw); err != nil {
					return nil, err
				}
				for f := range ready {
					ts[f] = float32(o.AddNoiseCondition)
				}
			}
			var v *tensor.Tensor
			if o.Velocity != nil {
				v, err = o.Velocity(win, i, in, ts)
			} else {
				uncond, pair := negEmbeds, both
				if !cfg {
					uncond, pair = nil, nil
				}
				v, err = guidedWan(tr, in, ts, embeds, uncond, pair, o.Guidance)
			}
			if err != nil {
				return nil, fmt.Errorf("skyreels window %d step %d: %w", win, i, err)
			}
			for f := range cur {
				if !update[i][f] {
					continue
				}
				vf, err := v.Narrow(2, f, 1)
				if err == nil {
					vf, err = vf.Contiguous()
				}
				if err == nil {
					x[f], err = scheds[f].Step(vf, x[f])
				}
				if err != nil {
					return nil, fmt.Errorf("skyreels window %d step %d frame %d: %w", win, i, f, err)
				}
			}
			pt.mark(fmt.Sprintf("window %d step %d", win, i), x[cur-1])
			if o.OnStep != nil {
				o.OnStep(SkyReelsStep{Window: win, Windows: windows, Step: i, Steps: len(rows)})
			}
		}
		if o.PixelHistory && long {
			px, err := p.skyReelsDecode(x)
			if err != nil {
				return nil, err
			}
			if win > 0 {
				if px, err = px.Narrow(2, o.OverlapHistory, px.Dim(2)-o.OverlapHistory); err != nil {
					return nil, err
				}
			}
			pixels = append(pixels, px)
			continue
		}
		if win == 0 {
			acc = x
		} else {
			acc = append(acc, x[overlap:]...)
		}
	}
	if p.opts.Sequential && o.Velocity == nil {
		p.Transformer = nil
		releaseMemory()
	}
	if len(pixels) > 0 {
		return p.skyReelsPixelResult(pixels, ids, o.OnFrames)
	}
	lat, err := ops.Concat(acc, 2)
	if err != nil {
		return nil, err
	}
	res := &WanResult{Latents: lat, IDs: ids}
	z, err := p.VAE.DenormalizeLatents(lat)
	if err != nil {
		return nil, err
	}
	if o.OnFrames != nil {
		err = p.VAE.DecodeStream(z, 1, func(f *tensor.Tensor) error {
			u, err := toUnitRange(f)
			if err != nil {
				return err
			}
			return o.OnFrames(u)
		})
		pt.mark("decode", nil)
		return res, err
	}
	vid, err := p.VAE.Decode(z)
	if err != nil {
		return nil, err
	}
	if res.Video, err = toUnitRange(vid); err != nil {
		return nil, err
	}
	pt.mark("decode", res.Video)
	return res, nil
}

// splitFrames splits (1, C, F, h, w) into F contiguous (1, C, 1, h, w).
func splitFrames(x *tensor.Tensor) ([]*tensor.Tensor, error) {
	out := make([]*tensor.Tensor, x.Dim(2))
	for f := range out {
		v, err := x.Narrow(2, f, 1)
		if err != nil {
			return nil, err
		}
		if out[f], err = v.Contiguous(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// skyReelsNoiseHistory is addnoise_condition on the DiT input's first n
// (history) frames: x·(1 − a/1000) + noise·a/1000, one draw over them.
func skyReelsNoiseHistory(in *tensor.Tensor, n int, a float64, draw func([]int) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	nf := 0.001 * a
	hist, err := in.Narrow(2, 0, n)
	if err != nil {
		return nil, err
	}
	if hist, err = hist.Contiguous(); err != nil {
		return nil, err
	}
	noise, err := draw(slices.Clone(hist.Shape().Dims()))
	if err != nil {
		return nil, err
	}
	if hist, err = ops.Affine(hist, 1-nf, 0); err != nil {
		return nil, err
	}
	if hist, err = axpy(hist, float32(nf), noise); err != nil {
		return nil, err
	}
	if n == in.Dim(2) {
		return hist, nil
	}
	rest, err := in.Narrow(2, n, in.Dim(2)-n)
	if err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{hist, rest}, 2)
}

// skyReelsDecode decodes a window's latent frames to (1, 3, f, H, W) in
// [-1, 1] on the CPU.
func (p *SkyReels) skyReelsDecode(x []*tensor.Tensor) (*tensor.Tensor, error) {
	lat, err := ops.Concat(x, 2)
	if err != nil {
		return nil, err
	}
	z, err := p.VAE.DenormalizeLatents(lat)
	if err != nil {
		return nil, err
	}
	px, err := p.VAE.Decode(z)
	if err != nil {
		return nil, err
	}
	return px.To(device.CPU())
}

// skyReelsHistory is the release's history for the next window: the last n
// pixel frames of the clip so far through the VAE encoder's mean,
// normalised, as latent frames.
func (p *SkyReels) skyReelsHistory(pixels []*tensor.Tensor, n int) ([]*tensor.Tensor, error) {
	clip, err := ops.Concat(pixels, 2)
	if err != nil {
		return nil, err
	}
	if n > clip.Dim(2) {
		n = clip.Dim(2)
	}
	if clip, err = clip.Narrow(2, clip.Dim(2)-n, n); err != nil {
		return nil, err
	}
	if clip, err = clip.Contiguous(); err != nil {
		return nil, err
	}
	if clip, err = clip.To(p.Dev); err != nil {
		return nil, err
	}
	z, err := p.VAE.EncodeMean(clip)
	if err != nil {
		return nil, err
	}
	if z, err = p.VAE.NormalizeLatents(z); err != nil {
		return nil, err
	}
	return splitFrames(z)
}

// skyReelsPixelResult joins PixelHistory's decoded windows into the result
// (or hands them to onFrames).
func (p *SkyReels) skyReelsPixelResult(pixels []*tensor.Tensor, ids []int64, onFrames func(*tensor.Tensor) error) (*WanResult, error) {
	res := &WanResult{IDs: ids}
	if onFrames != nil {
		for _, px := range pixels {
			u, err := toUnitRange(px)
			if err != nil {
				return nil, err
			}
			if err := onFrames(u); err != nil {
				return nil, err
			}
		}
		return res, nil
	}
	clip, err := ops.Concat(pixels, 2)
	if err != nil {
		return nil, err
	}
	res.Video, err = toUnitRange(clip)
	return res, err
}
