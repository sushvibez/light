package diffusion

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// LTX-2.5's Diffusion Fidelity Rendering (diffusers' LTX2DFRPipeline and
// LTX2DFRTemporalRefinePipeline): denoise passes that also generate
// single-pixel-frame keyframe slots (tokens marked with the transformer's
// keyframes_abs_pos_embedding), on a canvas padded to whole keyframe
// segments, composed into stages: a pass at half size, the 2x latent
// upsampler, a pass at full size seeded from the upsampled slots (with an
// optional reference latent), temporal refine rounds (the temporal
// upsampler, tiles cut on keyframe seams, ancestral Euler) and an optional
// spatial epilogue in tiles.

// LTX2TemporalRoundSigmas is the temporal refine rounds' schedule
// (diffusers' TEMPORAL_ROUND_DISTILLED_SIGMA_VALUES: the distilled one
// from its fifth sigma).
var LTX2TemporalRoundSigmas = []float32{0.975, 0.909375, 0.725, 0.421875}

// ltx2AnchorStrength holds the seam keyframes carried between temporal
// rounds just short of clean (ANCHOR_KEYFRAME_STRENGTH).
const ltx2AnchorStrength = 0.95

// ltx2DFRConditioningFPS is the frame rate the transformer sees: 60 above
// 30 fps (MAX_CONDITIONING_FPS, SNAP_CONDITIONING_FPS_ABOVE).
func ltx2DFRConditioningFPS(fps float64) float64 {
	if fps > 30 {
		return 60
	}
	return fps
}

// LTX2DFROptions are one DFR denoise pass (LTX2DFRPipeline.__call__ with
// output_type="latent"). Latents in and out are de-normalised.
type LTX2DFROptions struct {
	Prompt            string
	PromptIDs         []int64
	MaxSequenceLength int // default 1024
	// Width, Height are this pass's (multiples of 32); Frames 1 + 8k before
	// the canvas is padded to whole segments (0: the duration head picks
	// it, within MinSeconds..MaxSeconds); FPS the playback rate (default
	// 24; the positions use 60 above 30).
	Width, Height, Frames  int
	FPS                    float64
	MinSeconds, MaxSeconds float64
	// Conditions are images or videos at latent frames of this pass's
	// canvas (LTX2Keyframe; index 0 replaces the first frames).
	Conditions []LTX2Keyframe
	// Latents (1, C, F, h, w) on the padded canvas are re-denoised (later
	// stages); AudioLatents (1, C, L, M) are the audio to re-noise, or with
	// FreezeAudio hold clean.
	Latents, AudioLatents *tensor.Tensor
	// SlotLatents (1, C, K, h, w) seed the generated keyframe slots at
	// SlotPositions (pixel frames; default the canvas' segment grid).
	SlotLatents   *tensor.Tensor
	SlotPositions []int
	NoSlots       bool // generate_slots=False (the epilogue)
	// Reference (1, C, F', h', w') is held clean as appended tokens, its
	// spatial positions scaled by ReferenceScale (default 2): the IC-LoRA
	// reference.
	Reference      *tensor.Tensor
	ReferenceScale int
	// Guidance (1, C, K, h, w) are pinned keyframes at GuidancePositions
	// (pixel frames), strength GuidanceStrength (0: 1).
	Guidance          *tensor.Tensor
	GuidancePositions []int
	GuidanceStrength  float32
	// Sigmas without the terminal 0 (default the distilled schedule);
	// NoiseScale 0 takes Sigmas[0].
	Sigmas      []float32
	NoiseScale  float32
	FreezeAudio bool
	// Tiles run each step's transformer per tile and blend the predictions
	// (LTX2DFREpilogueTiles over the latent canvas).
	Tiles []LTX2DFRTile
	Seed  uint64
	// Noise is the packed draw for the whole sequence ((S, C): base,
	// appended, slots, reference) and AudioNoise the packed audio draw;
	// nil draws from Seed.
	Noise, AudioNoise []float32
	// OnStep sees the packed video sequence and audio after each step.
	OnStep func(i int, x, ax []float32)
	// teach (tests) replaces the packed sequence and audio a step starts from.
	teach func(i int, x, ax []float32) error
}

// LTX2DFRResult is a DFR pass' or round's output, de-normalised.
type LTX2DFRResult struct {
	Latents       *tensor.Tensor // (1, C, F, h, w): the padded canvas
	Slots         *tensor.Tensor // (1, C, K, h, w): the generated slots (or the pinned guidance)
	SlotPositions []int
	AudioLatents  *tensor.Tensor // (1, C, L, M)
	Frames        int            // the canvas' pixel frames
	Requested     int            // the frames asked for (TrimCanvas)
}

// LTX2TrimCanvas is trim_canvas: the latent frames covering frames pixel
// frames.
func LTX2TrimCanvas(z *tensor.Tensor, frames, ratio int) (*tensor.Tensor, error) {
	keep := (frames-1)/ratio + 1
	if keep >= z.Dim(2) {
		return z, nil
	}
	return narrowContigD(z, 2, 0, keep)
}

// dfrCond is an encoded condition placed by pixel frame: its packed
// normalised latent (nf·h·w·C), strength and pixel frame count.
type dfrCond struct {
	pixel  int
	lat    []float32
	nf     int
	st     float32
	pixels int
}

// dfrSeq is a pass' packed sequence: [base | appended | slots | reference].
type dfrSeq struct {
	x, clean       []float32 // (S, C)
	mask, marks    []float32 // per token
	coords         []float32 // (S, 3, 2)
	S, C           int
	F, h, w        int
	slot0, nslots  int // first slot token, slots
	appended, refN int
}

// dfrPrep is prepare_latents' inputs (normalised, packed).
type dfrPrep struct {
	conds      []dfrCond
	keys       []dfrCond // pinned keyframes (one latent frame, a one-pixel-frame extent)
	slotPos    []int
	slotInit   []float32 // K·h·w·C or nil
	ref        []float32
	rF, rh, rw int
	refScale   int
	base       []float32 // F·h·w·C or nil
	F, h, w, C int
	fps        float64
	noiseScale float32
	noise      []float32 // the whole sequence's draw
}

// videoCoords is prepare_video_coords: per token [start, end) in pixel
// space, the time shifted for the causal first frame, clamped at 0, over
// fps.
func (p *LTX2) videoCoords(F, h, w int, fps float64) []float32 {
	st, ss := float32(p.cfg.VAEScaleFactors[0]), float32(p.cfg.VAEScaleFactors[1])
	sw := float32(p.cfg.VAEScaleFactors[2])
	off := float32(p.cfg.CausalOffset)
	fp := float32(fps)
	out := make([]float32, 0, 6*F*h*w)
	for f := range F {
		t0 := max(float32(float32(f)*st)+off-st, 0) / fp
		t1 := max(float32(float32(f+1)*st)+off-st, 0) / fp
		for y := range h {
			for x := range w {
				out = append(out, t0, t1, float32(y)*ss, float32(y+1)*ss, float32(x)*sw, float32(x+1)*sw)
			}
		}
	}
	return out
}

// keyframeCoords is _prepare_keyframe_coords: an appended block of nf
// latent frames at pixel frame idx (no causal shift; one pixel frame wide
// when pixels is 1), over fps.
func (p *LTX2) keyframeCoords(nf, h, w, idx, pixels int, fps float64) []float32 {
	st, ss := float32(p.cfg.VAEScaleFactors[0]), float32(p.cfg.VAEScaleFactors[1])
	sw := float32(p.cfg.VAEScaleFactors[2])
	fp := float32(fps)
	out := make([]float32, 0, 6*nf*h*w)
	for f := range nf {
		t0 := float32(float32(f)*st) + float32(idx)
		t1 := float32(float32(f+1)*st) + float32(idx)
		if pixels == 1 {
			t1 = t0 + 1
		}
		t0, t1 = t0/fp, t1/fp
		for y := range h {
			for x := range w {
				out = append(out, t0, t1, float32(y)*ss, float32(y+1)*ss, float32(x)*sw, float32(x+1)*sw)
			}
		}
	}
	return out
}

// dfrPrepare is LTX2DFRPipeline.prepare_latents: the packed sequence, the
// conditioning mask (strengths), the clean targets, the positions and the
// keyframe marks, noised: x = noise·s + x·(1 − s), then x = clean·m +
// x·(1 − m).
func (p *LTX2) dfrPrepare(a dfrPrep) (*dfrSeq, error) {
	F, h, w, C := a.F, a.h, a.w, a.C
	hw := h * w
	q := &dfrSeq{C: C, F: F, h: h, w: w}
	nb := F * hw
	q.x = make([]float32, nb*C, (nb+4*hw)*C)
	if a.base != nil {
		if len(a.base) != nb*C {
			return nil, fmt.Errorf("ltx2 dfr: base latents %d values, want %d", len(a.base), nb*C)
		}
		copy(q.x, a.base)
	}
	q.clean = make([]float32, nb*C, cap(q.x))
	q.mask = make([]float32, nb)
	q.marks = make([]float32, nb)
	for i := range min(hw, nb) { // the causal first frame is one pixel frame
		q.marks[i] = 1
	}
	q.coords = p.videoCoords(F, h, w, a.fps)
	appendBlock := func(x, clean []float32, m, mark float32, coords []float32) {
		n := len(clean) / C
		if x == nil {
			x = make([]float32, len(clean))
		}
		q.x = append(q.x, x...)
		q.clean = append(q.clean, clean...)
		for range n {
			q.mask = append(q.mask, m)
			q.marks = append(q.marks, mark)
		}
		q.coords = append(q.coords, coords...)
	}
	for _, c := range a.conds {
		if c.pixel == 0 {
			n := len(c.lat) / C
			if n > nb {
				return nil, fmt.Errorf("ltx2 dfr: a first-frame condition of %d tokens on %d", n, nb)
			}
			for i := range n {
				q.mask[i] = c.st
			}
			copy(q.clean, c.lat)
			continue
		}
		appendBlock(nil, c.lat, c.st, 0, p.keyframeCoords(c.nf, h, w, c.pixel, c.pixels, a.fps))
		q.appended += len(c.lat) / C
	}
	for _, k := range a.keys {
		appendBlock(nil, k.lat, k.st, 0, p.keyframeCoords(1, h, w, k.pixel, 1, a.fps))
		q.appended += len(k.lat) / C
	}
	q.slot0 = len(q.mask)
	if len(a.slotPos) > 0 {
		K := len(a.slotPos)
		init := a.slotInit
		if init == nil {
			init = make([]float32, K*hw*C)
		}
		if len(init) != K*hw*C {
			return nil, fmt.Errorf("ltx2 dfr: slot latents %d values for %d slots", len(init), K)
		}
		for k, pos := range a.slotPos {
			appendBlock(init[k*hw*C:(k+1)*hw*C], make([]float32, hw*C), 0, 1, p.keyframeCoords(1, h, w, pos, 1, a.fps))
		}
		q.nslots = K
	}
	if a.ref != nil {
		co := p.videoCoords(a.rF, a.rh, a.rw, a.fps)
		for i := range len(co) / 6 {
			for j := 2; j < 6; j++ {
				co[6*i+j] *= float32(a.refScale)
			}
		}
		appendBlock(nil, a.ref, 1, 0, co)
		q.refN = len(a.ref) / C
	}
	q.S = len(q.mask)
	if len(a.noise) != q.S*C {
		return nil, fmt.Errorf("ltx2 dfr: noise %d values, want %d (%d tokens)", len(a.noise), q.S*C, q.S)
	}
	s := a.noiseScale
	k := float32(1 - float64(s))
	for i := range q.x {
		q.x[i] = float32(a.noise[i]*s) + float32(q.x[i]*k)
	}
	for t := range q.S {
		m := q.mask[t]
		km := 1 - m
		for c := range C {
			i := t*C + c
			q.x[i] = float32(q.clean[i]*m) + float32(q.x[i]*km)
		}
	}
	return q, nil
}

// dfrAncestral is LTXEulerAncestralRFScheduler's step parameters: eta and
// the noise of step i (n values).
type dfrAncestral struct {
	eta   float32
	noise func(i, n int) []float32
}

// dfrDenoise is LTX2DFRPipeline.denoise: per step one transformer pass (or
// one per tile, blended), every token at t·(1 − strength), the prediction
// turned to x0 with each token's own sigma and blended toward the clean
// targets, then an Euler step (or with anc an ancestral one, the blend
// re-applied); the audio steps too unless frozen (held at timestep 0).
func (p *LTX2) dfrDenoise(q *dfrSeq, text, atext *tensor.Tensor, ax []float32, A int, sigmas []float32, fps float64,
	freeze bool, plan []ltx2DFRTokenPlan, anc *dfrAncestral, onStep func(int, []float32, []float32),
	teach func(int, []float32, []float32) error) error {
	sig := append(append([]float32(nil), sigmas...), 0)
	if !p.Scheduler.UseDynamicShifting && anc == nil {
		sig = ltx2Shifted(p.Scheduler, sigmas, 0)
	} else if anc == nil {
		return fmt.Errorf("ltx2 dfr: the scheduler shifts dynamically (diffusers' DFR passes need explicit sigmas)")
	}
	C, S := q.C, q.S
	Fa := len(ax) / A
	tr := p.Transformer
	vt := make([]float32, S)
	for i := range len(sig) - 1 {
		if teach != nil {
			if err := teach(i, q.x, ax); err != nil {
				return fmt.Errorf("ltx2 dfr step %d (teacher): %w", i, err)
			}
		}
		t := float32(sig[i] * 1000)
		for j, m := range q.mask {
			vt[j] = t * (1 - m)
		}
		at := t
		if freeze {
			at = 0
		}
		at3, err := tensor.New(ax, []int{1, A, Fa}, p.Dev)
		if err != nil {
			return err
		}
		run := func(x []float32, ts, marks, coords []float32) ([]float32, []float32, error) {
			n := len(ts)
			v, err := tensor.New(x, []int{1, n, C}, p.Dev)
			if err != nil {
				return nil, nil, err
			}
			vo, ao, err := tr.Forward(models.LTX2Inputs{Video: v, Audio: at3, Text: text, AText: atext,
				TokenTimesteps: ts, AudioTimesteps: []float32{at}, Sigma: []float32{t}, AudioSigma: []float32{at},
				Coords: coords, KeyframeMarks: marks, FPS: fps})
			if err != nil {
				return nil, nil, err
			}
			hv, err := host(vo)
			if err != nil {
				return nil, nil, err
			}
			ha, err := host(ao)
			return hv, ha, err
		}
		var pv, pa []float32
		if plan == nil {
			if pv, pa, err = run(q.x, vt, q.marks, q.coords); err != nil {
				return fmt.Errorf("ltx2 dfr step %d: %w", i, err)
			}
		} else {
			pv = make([]float32, S*C)
			for ti, tp := range plan {
				n := len(tp.keep)
				xs, ts, ms := make([]float32, n*C), make([]float32, n), make([]float32, n)
				for k, j := range tp.keep {
					copy(xs[k*C:(k+1)*C], q.x[j*C:(j+1)*C])
					ts[k], ms[k] = vt[j], q.marks[j]
				}
				tv, ta, err := run(xs, ts, ms, tp.coords)
				if err != nil {
					return fmt.Errorf("ltx2 dfr step %d tile %d: %w", i, ti, err)
				}
				for k, j := range tp.keep {
					wt := tp.weights[k]
					for c := range C {
						pv[j*C+c] += float32(tv[k*C+c] * wt)
					}
				}
				inv := float32(len(plan))
				if pa == nil {
					pa = make([]float32, len(ta))
					for j, v := range ta {
						pa[j] = v / inv
					}
				} else {
					for j, v := range ta {
						pa[j] += v / inv
					}
				}
			}
		}
		s0, s1 := sig[i], sig[i+1]
		for tk := range S {
			m := q.mask[tk]
			pts := vt[tk] / 1000
			km := 1 - m
			for c := range C {
				j := tk*C + c
				d := q.x[j] - float32(pv[j]*pts)
				d = float32(d*km) + float32(q.clean[j]*m)
				pv[j] = (q.x[j] - d) / s0 // the velocity
			}
		}
		if anc == nil {
			dt := s1 - s0
			for j := range q.x {
				q.x[j] = q.x[j] + float32(dt*pv[j])
			}
		} else if err := dfrAncestralStep(q, pv, s0, s1, anc, i); err != nil {
			return err
		}
		if !freeze {
			dt := s1 - s0
			for j := range ax {
				d := ax[j] - float32(pa[j]*s0)
				v := (ax[j] - d) / s0
				ax[j] = ax[j] + float32(dt*v)
			}
		}
		if onStep != nil {
			onStep(i, q.x, ax)
		}
	}
	return nil
}

// dfrAncestralStep is LTXEulerAncestralRFScheduler.step (s_noise 1) on the
// velocity v, then the conditioning blend again.
func dfrAncestralStep(q *dfrSeq, v []float32, s, sn float32, anc *dfrAncestral, i int) error {
	x := q.x
	if float32(math.Abs(float64(sn))) < 1e-8 {
		for j := range x {
			x[j] = x[j] - float32(s*v[j])
		}
	} else {
		eta := anc.eta
		ratio := 1 + float32((sn/s-1)*eta)
		sd := sn * ratio
		a1, ad := 1-sn, 1-sd
		sr := sd / s
		ksr := 1 - sr
		re := float32(sn*sn) - float32(float32(float32(sd*sd)*float32(a1*a1))/float32(float32(ad*ad)+1e-12))
		re = float32(math.Sqrt(float64(max(re, 0))))
		sc := a1 / (ad + 1e-12)
		var nz []float32
		if eta > 0 {
			nz = anc.noise(i, len(x))
			if len(nz) != len(x) {
				return fmt.Errorf("ltx2 dfr: ancestral noise %d values, want %d", len(nz), len(x))
			}
		}
		for j := range x {
			d := x[j] - float32(s*v[j])
			y := float32(sr*x[j]) + float32(ksr*d)
			if nz != nil {
				y = float32(sc*y) + float32(nz[j]*re)
			}
			x[j] = y
		}
	}
	C := q.C
	for t, m := range q.mask {
		km := 1 - m
		for c := range C {
			j := t*C + c
			x[j] = float32(x[j]*km) + float32(q.clean[j]*m)
		}
	}
	return nil
}

// dfrText returns the prompt's connector states (no negative: the DFR
// schedules run without guidance), reusing a cached encoding.
func (p *LTX2) dfrText(prompt string, ids []int64, L int) (*tensor.Tensor, *tensor.Tensor, []int64, error) {
	var err error
	if ids == nil {
		if ids, err = p.tokenize(prompt, L); err != nil {
			return nil, nil, nil, err
		}
	}
	posKey := fmt.Sprint(ids, "|", L)
	pr := &p.prompt
	if pr.video == nil || pr.posKey != posKey {
		if p.TextEncoder == nil {
			if err := p.loadEncoder(); err != nil {
				return nil, nil, nil, err
			}
		}
		*pr = ltx2Prompt{encodes: pr.encodes}
		if pr.video, pr.audio, err = p.EncodeIDs(ids, L); err != nil {
			return nil, nil, nil, err
		}
		pr.encodes++
		pr.posKey, pr.key, pr.ids = posKey, posKey, ids
	}
	return pr.video, pr.audio, ids, nil
}

// dfrReady frees the text encoder (Sequential) and loads the transformer.
func (p *LTX2) dfrReady() error {
	if p.opts.Sequential && p.TextEncoder != nil {
		p.TextEncoder, p.Connectors = nil, nil
		releaseMemory()
	}
	if p.Transformer == nil {
		if err := p.loadTransformer(); err != nil {
			return err
		}
	}
	if p.Transformer.KeyframesAbsPos == nil {
		return fmt.Errorf("ltx2 dfr: the transformer has no keyframes_abs_pos_embedding (LTX-2.5 and later)")
	}
	return nil
}

// dfrEncodeConditions is encode_conditions: each condition trimmed to
// 1 + 8k frames that fit frames, encoded at w x h, placed at pixel frame
// (index − 1)·8 + 1 (0 for index 0).
func (p *LTX2) dfrEncodeConditions(conds []LTX2Keyframe, w, h, frames int) ([]dfrCond, error) {
	ts := p.VAE.TemporalScale()
	Fl := (frames-1)/ts + 1
	hw := (h / p.VAE.SpatialScale()) * (w / p.VAE.SpatialScale())
	C := p.cfg.InChannels
	var out []dfrCond
	for k, kf := range conds {
		idx := kf.Index
		if idx < 0 {
			idx = (idx%Fl + Fl) % Fl
		}
		if idx >= Fl {
			if p.Notes != nil {
				fmt.Fprintf(p.Notes, "condition %d at latent frame %d of %d: skipped\n", k, kf.Index, Fl)
			}
			continue
		}
		st := kf.Strength
		if st == 0 {
			st = 1
		}
		fr := kf.Video
		if fr == nil {
			if kf.Image == nil {
				return nil, fmt.Errorf("ltx2 dfr: condition %d has no image", k)
			}
			fr = []image.Image{kf.Image}
		}
		start := max((idx-1)*ts+1, 0)
		n := min(len(fr), frames-start)
		n = (n-1)/ts*ts + 1
		lat, err := p.conditionLatent(fr[:n], w, h, kf.CRF)
		if err != nil {
			return nil, fmt.Errorf("ltx2 dfr condition %d: %w", k, err)
		}
		pix := 0
		if idx != 0 {
			pix = (idx-1)*ts + 1
		}
		out = append(out, dfrCond{pixel: pix, lat: lat, nf: len(lat) / (hw * C), st: st, pixels: n})
	}
	return out, nil
}

// normPacked is raw (1, C, F, h, w) latents normalised and packed.
func (p *LTX2) normPacked(z *tensor.Tensor) ([]float32, error) {
	if z.Rank() != 5 || z.Dim(0) != 1 || z.Dim(1) != p.cfg.InChannels {
		return nil, fmt.Errorf("ltx2 dfr: latents %v, want (1, %d, F, h, w)", z.Shape(), p.cfg.InChannels)
	}
	return p.initVideo(z)
}

// rawVideo unpacks (n·h·w·C normalised) to de-normalised (1, C, n, h, w).
func (p *LTX2) rawVideo(v []float32, n, h, w int) (*tensor.Tensor, error) {
	t, err := tensor.New(append([]float32(nil), v...), []int{1, n, h, w, p.cfg.InChannels}, p.Dev)
	if err != nil {
		return nil, err
	}
	if t, err = permuteVideo(t); err != nil {
		return nil, err
	}
	return p.VAE.DenormalizeLatents(t)
}

// rawAudio unpacks normalised packed audio (A, C·M) to (1, C, A, M).
func (p *LTX2) rawAudio(ax []float32, A int) (*tensor.Tensor, error) {
	at, err := tensor.New(append([]float32(nil), ax...), []int{1, A, len(ax) / A}, p.Dev)
	if err != nil {
		return nil, err
	}
	if at, err = p.AudioVAE.Denormalize(at); err != nil {
		return nil, err
	}
	return p.AudioVAE.Unpack(at)
}

// GenerateDFR runs one DFR pass (LTX2DFRPipeline, output_type="latent").
func (p *LTX2) GenerateDFR(o LTX2DFROptions) (*LTX2DFRResult, error) {
	if o.FPS == 0 {
		o.FPS = 24
	}
	if o.MaxSequenceLength == 0 {
		o.MaxSequenceLength = 1024
	}
	if o.MinSeconds == 0 {
		o.MinSeconds = 1
	}
	if o.MaxSeconds == 0 {
		o.MaxSeconds = 20
	}
	if o.Sigmas == nil {
		o.Sigmas = LTX2DistilledSigmas
	}
	if o.NoiseScale == 0 {
		o.NoiseScale = o.Sigmas[0]
	}
	if o.ReferenceScale == 0 {
		o.ReferenceScale = 2
	}
	if o.GuidanceStrength == 0 {
		o.GuidanceStrength = 1
	}
	ss, ts := p.VAE.SpatialScale(), p.VAE.TemporalScale()
	if o.Width%ss != 0 || o.Height%ss != 0 || o.Width == 0 || o.Height == 0 {
		return nil, fmt.Errorf("ltx2 dfr: width and height must be multiples of %d", ss)
	}
	if o.NoSlots && o.SlotLatents != nil {
		return nil, fmt.Errorf("ltx2 dfr: slot latents with NoSlots")
	}
	if o.Guidance != nil && len(o.GuidancePositions) != o.Guidance.Dim(2) {
		return nil, fmt.Errorf("ltx2 dfr: %d guidance keyframes, %d positions", o.Guidance.Dim(2), len(o.GuidancePositions))
	}
	text, atext, _, err := p.dfrText(o.Prompt, o.PromptIDs, o.MaxSequenceLength)
	if err != nil {
		return nil, err
	}
	if o.Frames == 0 {
		if p.DurationHead == nil {
			return nil, fmt.Errorf("ltx2 dfr: Frames 0 needs the duration head")
		}
		sec, err := p.DurationHead.Seconds(text, atext)
		if err != nil {
			return nil, err
		}
		o.Frames = models.LTX2DurationFrames(sec, o.FPS, ts, o.MinSeconds, o.MaxSeconds)
		if p.Notes != nil {
			fmt.Fprintf(p.Notes, "duration head: %.2f s, %d frames at %g fps\n", sec, o.Frames, o.FPS)
		}
	}
	canvas, _, grid, err := LTX2DFRCanvas(o.Frames, ts)
	if err != nil {
		return nil, err
	}
	if err := p.dfrReady(); err != nil {
		return nil, err
	}
	C := p.cfg.InChannels
	F, h, w := (canvas-1)/ts+1, o.Height/ss, o.Width/ss
	fps := ltx2DFRConditioningFPS(o.FPS)
	a := dfrPrep{F: F, h: h, w: w, C: C, fps: fps, noiseScale: o.NoiseScale, refScale: o.ReferenceScale}
	if a.conds, err = p.dfrEncodeConditions(o.Conditions, o.Width, o.Height, canvas); err != nil {
		return nil, err
	}
	if o.Guidance != nil {
		g, err := p.normPacked(o.Guidance)
		if err != nil {
			return nil, err
		}
		n := h * w * C
		for k, pos := range o.GuidancePositions {
			a.keys = append(a.keys, dfrCond{pixel: pos, lat: g[k*n : (k+1)*n], nf: 1, st: o.GuidanceStrength, pixels: 1})
		}
	}
	if !o.NoSlots {
		a.slotPos = o.SlotPositions
		if a.slotPos == nil {
			a.slotPos = grid
		}
		if o.SlotLatents != nil {
			if o.SlotLatents.Dim(2) != len(a.slotPos) {
				return nil, fmt.Errorf("ltx2 dfr: %d slot latents for %d positions", o.SlotLatents.Dim(2), len(a.slotPos))
			}
			if a.slotInit, err = p.normPacked(o.SlotLatents); err != nil {
				return nil, err
			}
		}
	}
	if o.Reference != nil {
		if a.ref, err = p.normPacked(o.Reference); err != nil {
			return nil, err
		}
		a.rF, a.rh, a.rw = o.Reference.Dim(2), o.Reference.Dim(3), o.Reference.Dim(4)
	}
	if o.Latents != nil {
		if o.Latents.Rank() != 5 || o.Latents.Dim(2) != F || o.Latents.Dim(3) != h || o.Latents.Dim(4) != w {
			return nil, fmt.Errorf("ltx2 dfr: latents %v, want (1, %d, %d, %d, %d)", o.Latents.Shape(), C, F, h, w)
		}
		if a.base, err = p.normPacked(o.Latents); err != nil {
			return nil, err
		}
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	S := F*h*w + 0
	{ // the sequence length, for the draw
		n := S
		for _, c := range a.conds {
			if c.pixel != 0 {
				n += len(c.lat) / C
			}
		}
		for _, k := range a.keys {
			n += len(k.lat) / C
		}
		n += len(a.slotPos) * h * w
		n += len(a.ref) / C
		S = n
	}
	a.noise = o.Noise
	if a.noise == nil {
		a.noise = ltx2Noise(S*C, rng)
	}
	q, err := p.dfrPrepare(a)
	if err != nil {
		return nil, err
	}
	var plan []ltx2DFRTokenPlan
	if o.Tiles != nil {
		if plan, err = ltx2DFRTilePlan(o.Tiles, q.coords, F, h, w); err != nil {
			return nil, err
		}
	}
	// Audio: the given latents re-noised (or held), else a draw.
	Ca, M := p.AudioVAE.Cfg.LatentChannels, p.AudioVAE.LatentMelBins()
	var ax []float32
	A := 0
	if o.AudioLatents != nil {
		A = o.AudioLatents.Dim(2)
		if ax, err = p.initAudio(o.AudioLatents, Ca, A, M); err != nil {
			return nil, err
		}
		nz := o.AudioNoise
		if nz == nil {
			nz = ltx2Noise(len(ax), rng)
		}
		s := o.NoiseScale
		if o.FreezeAudio {
			s = 0
		}
		ltx2NoisedF32(ax, nz, s)
	} else {
		A = int(math.RoundToEven(float64(canvas) / o.FPS * p.AudioVAE.LatentsPerSecond()))
		ax = o.AudioNoise
		if ax == nil {
			ax = ltx2Noise(A*Ca*M, rng)
		}
		ax = append([]float32(nil), ax...)
	}
	if len(ax) != A*Ca*M {
		return nil, fmt.Errorf("ltx2 dfr: audio %d values, want %d", len(ax), A*Ca*M)
	}
	if err := p.dfrDenoise(q, text, atext, ax, A, o.Sigmas, fps, o.FreezeAudio, plan, nil, o.OnStep, o.teach); err != nil {
		return nil, err
	}
	res := &LTX2DFRResult{Frames: canvas, Requested: o.Frames}
	if res.Latents, err = p.rawVideo(q.x[:F*h*w*C], F, h, w); err != nil {
		return nil, err
	}
	if q.nslots > 0 {
		if res.Slots, err = p.rawVideo(q.x[q.slot0*C:(q.slot0+q.nslots*h*w)*C], q.nslots, h, w); err != nil {
			return nil, err
		}
		res.SlotPositions = slices.Clone(a.slotPos)
	} else if o.Guidance != nil {
		res.Slots, res.SlotPositions = o.Guidance, slices.Clone(o.GuidancePositions)
	}
	if res.AudioLatents, err = p.rawAudio(ax, A); err != nil {
		return nil, err
	}
	return res, nil
}

// ltx2NoisedF32 is _create_noised_state in place with the draw nz: x =
// s·nz + (1 − s)·x.
func ltx2NoisedF32(x, nz []float32, s float32) {
	k := float32(1 - float64(s))
	for i := range x {
		x[i] = float32(s*nz[i]) + float32(k*x[i])
	}
}

// LTX2DFRRoundOptions are one temporal refine round
// (LTX2DFRTemporalRefinePipeline, output_type="latent"), on a previous
// pass' de-normalised outputs.
type LTX2DFRRoundOptions struct {
	Prompt            string
	PromptIDs         []int64
	MaxSequenceLength int
	// Latents, Slots, SlotPositions are the previous pass' canvas, carry
	// keyframes and their pixel positions; AudioLatents the frozen stage-1
	// audio.
	Latents, Slots *tensor.Tensor
	SlotPositions  []int
	AudioLatents   *tensor.Tensor
	// Conditions at latent frames of ConditionFrames (the original request;
	// default the input canvas' frames), scaled by 2^Round.
	Conditions      []LTX2Keyframe
	ConditionFrames int
	FPS             float64 // the input's playback rate (default 24); the round doubles it
	SourceSeconds   float64 // the stage-1 audio's duration (default the input's frames / FPS)
	Round           int     // 1-based (default 1): 2^Round tiles
	Sigmas          []float32
	NoiseScale      float32
	Eta             float32 // default 0.5
	Seed            uint64
	// TileNoise / StepNoise replace the draws (tests): tile k's sequence,
	// and its ancestral step i's.
	TileNoise func(tile, n int) []float32
	StepNoise func(tile, step, n int) []float32
	// OnStep sees tile k's packed sequence after each step; teach replaces
	// it before.
	OnStep func(tile, i int, x []float32)
	teach  func(tile, i int, x []float32) error
}

// ltx2DFRAudioWindow is _audio_window_for_tile: the frozen packed audio
// (A, Fa) resampled linearly to a tile's playback window.
func ltx2DFRAudioWindow(ax []float32, A, Fa, pixelStart, tileFrames int, playback, source, fps, lps float64) ([]float32, int) {
	n := int(math.RoundToEven(float64(tileFrames) / fps * lps))
	start := float64(pixelStart) / playback / source * float64(A)
	span := float64(tileFrames) / playback / source * float64(A)
	st, step := float32(start), float32(span/float64(n))
	out := make([]float32, n*Fa)
	for i := range n {
		pos := float32(st + float32(step*float32(i)))
		pos = min(max(pos, 0), float32(A-1))
		lo := int(math.Floor(float64(pos)))
		hi := min(lo+1, A-1)
		wt := pos - float32(lo)
		kw := 1 - wt
		for c := range Fa {
			out[i*Fa+c] = float32(ax[lo*Fa+c]*kw) + float32(ax[hi*Fa+c]*wt)
		}
	}
	return out, n
}

// RefineDFRRound runs one temporal refine round: the temporal upsampler
// (2(N − 1) + 1 frames at twice the frame rate), tiles cut on the seam
// keyframes (2^Round of them), each re-denoised with ancestral Euler from
// its slice, the carried seam keyframes pinned at 0.95, new slots invented
// mid-segment and the stage-1 audio held frozen over its window; stitched
// by dropping each later tile's lead-in, the carry keyframes merged.
func (p *LTX2) RefineDFRRound(o LTX2DFRRoundOptions) (*LTX2DFRResult, error) {
	if o.Latents == nil || o.Slots == nil || o.SlotPositions == nil || o.AudioLatents == nil {
		return nil, fmt.Errorf("ltx2 dfr round: needs the previous pass' latents, slots, positions and audio")
	}
	if o.FPS == 0 {
		o.FPS = 24
	}
	if o.MaxSequenceLength == 0 {
		o.MaxSequenceLength = 1024
	}
	if o.Round == 0 {
		o.Round = 1
	}
	if o.Sigmas == nil {
		o.Sigmas = LTX2TemporalRoundSigmas
	}
	if o.NoiseScale == 0 {
		o.NoiseScale = o.Sigmas[0]
	}
	if o.Eta == 0 {
		o.Eta = 0.5
	}
	ss, ts := p.VAE.SpatialScale(), p.VAE.TemporalScale()
	C := p.cfg.InChannels
	Fin, h, w := o.Latents.Dim(2), o.Latents.Dim(3), o.Latents.Dim(4)
	frames := (Fin-1)*ts + 1
	if o.SourceSeconds == 0 {
		o.SourceSeconds = float64(frames) / o.FPS
	}
	if o.ConditionFrames == 0 {
		o.ConditionFrames = frames
	}
	if len(o.SlotPositions) != o.Slots.Dim(2) {
		return nil, fmt.Errorf("ltx2 dfr round: %d slots, %d positions", o.Slots.Dim(2), len(o.SlotPositions))
	}
	text, atext, _, err := p.dfrText(o.Prompt, o.PromptIDs, o.MaxSequenceLength)
	if err != nil {
		return nil, err
	}
	if err := p.dfrReady(); err != nil {
		return nil, err
	}
	up, err := p.UpsampleTemporal(o.Latents, LTX2UpsampleOptions{})
	if err != nil {
		return nil, err
	}
	video, err := p.normPacked(up)
	if err != nil {
		return nil, err
	}
	carry, err := p.normPacked(o.Slots)
	if err != nil {
		return nil, err
	}
	Ca, M := p.AudioVAE.Cfg.LatentChannels, p.AudioVAE.LatentMelBins()
	A0 := o.AudioLatents.Dim(2)
	stage1, err := p.initAudio(o.AudioLatents, Ca, A0, M)
	if err != nil {
		return nil, err
	}
	canvas := 2*(frames-1) + 1
	playback := 2 * o.FPS
	fps := ltx2DFRConditioningFPS(playback)
	seams := make([]int, len(o.SlotPositions))
	seamIdx := map[int]int{}
	for i, pp := range o.SlotPositions {
		seams[i] = 2 * pp
		seamIdx[2*pp] = i
	}
	tiles, err := LTX2DFRTemporalTiles(seams, canvas, 1<<o.Round, ts)
	if err != nil {
		return nil, err
	}
	scale := 1 << o.Round
	conds, err := p.dfrEncodeConditions(o.Conditions, w*ss, h*ss, o.ConditionFrames)
	if err != nil {
		return nil, err
	}
	hw := h * w
	Fc := (canvas-1)/ts + 1
	if len(video) != Fc*hw*C {
		return nil, fmt.Errorf("ltx2 dfr round: upsampled to %d latent frames, want %d", len(video)/(hw*C), Fc)
	}
	var stitched []float32
	var slotPos []int
	var slotLat []float32
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x5eed1000))
	for ti, tl := range tiles {
		tf := (tl.End-tl.Start-1)*ts + 1
		Ft := tl.End - tl.Start
		base := video[tl.Start*hw*C : tl.End*hw*C]
		a := dfrPrep{F: Ft, h: h, w: w, C: C, fps: fps, noiseScale: o.NoiseScale,
			base: append([]float32(nil), base...)}
		for _, c := range conds {
			px := c.pixel * scale
			if tl.PixelStart <= px && px <= tl.PixelEnd {
				c.pixel = px - tl.PixelStart
				a.conds = append(a.conds, c)
			}
		}
		for _, pos := range tl.Anchors {
			k := seamIdx[pos]
			a.keys = append(a.keys, dfrCond{pixel: pos - tl.PixelStart, lat: carry[k*hw*C : (k+1)*hw*C], nf: 1,
				st: ltx2AnchorStrength, pixels: 1})
		}
		for _, pos := range tl.Slots {
			rp := pos - tl.PixelStart
			a.slotPos = append(a.slotPos, rp)
			si := min(int(math.RoundToEven(float64(rp)/float64(ts))), Ft-1)
			a.slotInit = append(a.slotInit, base[si*hw*C:(si+1)*hw*C]...)
		}
		n := Ft * hw
		for _, c := range a.conds {
			if c.pixel != 0 {
				n += len(c.lat) / C
			}
		}
		n += (len(a.keys) + len(a.slotPos)) * hw
		if o.TileNoise != nil {
			a.noise = o.TileNoise(ti, n*C)
		} else {
			a.noise = ltx2Noise(n*C, rng)
		}
		q, err := p.dfrPrepare(a)
		if err != nil {
			return nil, err
		}
		tax, A := ltx2DFRAudioWindow(stage1, A0, Ca*M, tl.PixelStart, tf, playback, o.SourceSeconds, fps,
			p.AudioVAE.LatentsPerSecond())
		trng := rand.New(rand.NewPCG(o.Seed+uint64(1000*o.Round+ti), 0xa5ce57a1))
		anc := &dfrAncestral{eta: o.Eta, noise: func(i, n int) []float32 {
			if o.StepNoise != nil {
				return o.StepNoise(ti, i, n)
			}
			return ltx2Noise(n, trng)
		}}
		var onStep func(int, []float32, []float32)
		if o.OnStep != nil {
			onStep = func(i int, x, _ []float32) { o.OnStep(ti, i, x) }
		}
		var teach func(int, []float32, []float32) error
		if o.teach != nil {
			teach = func(i int, x, _ []float32) error { return o.teach(ti, i, x) }
		}
		if err := p.dfrDenoise(q, text, atext, tax, A, o.Sigmas, fps, true, nil, anc, onStep, teach); err != nil {
			return nil, fmt.Errorf("tile %d: %w", ti, err)
		}
		stitched = append(stitched, q.x[tl.LeftRamp*hw*C:Ft*hw*C]...)
		if q.nslots > 0 {
			slotPos = append(slotPos, tl.Slots...)
			slotLat = append(slotLat, q.x[q.slot0*C:(q.slot0+q.nslots*hw)*C]...)
		}
	}
	if len(stitched) != Fc*hw*C {
		return nil, fmt.Errorf("ltx2 dfr round: stitched %d latent frames, want %d", len(stitched)/(hw*C), Fc)
	}
	bag := map[int][]float32{}
	for i, pos := range seams {
		bag[pos] = carry[i*hw*C : (i+1)*hw*C]
	}
	seen := map[int]bool{}
	for i, pos := range slotPos {
		if !seen[pos] {
			seen[pos] = true
			bag[pos] = slotLat[i*hw*C : (i+1)*hw*C]
		}
	}
	var positions []int
	for pos := range bag {
		positions = append(positions, pos)
	}
	slices.Sort(positions)
	var kv []float32
	for _, pos := range positions {
		kv = append(kv, bag[pos]...)
	}
	res := &LTX2DFRResult{Frames: canvas, Requested: canvas, SlotPositions: positions, AudioLatents: o.AudioLatents}
	if res.Latents, err = p.rawVideo(stitched, Fc, h, w); err != nil {
		return nil, err
	}
	if res.Slots, err = p.rawVideo(kv, len(positions), h, w); err != nil {
		return nil, err
	}
	return res, nil
}

// RebuildDFRKeyframes is rebuild_epilogue_keyframes: each carry keyframe
// (1, C, K, h, w) decoded on its own by the VAE, rounded to 8 bits,
// stretched 2x with Pillow's Lanczos and encoded again (the mean):
// (1, C, K, 2h, 2w), de-normalised.
func (p *LTX2) RebuildDFRKeyframes(z *tensor.Tensor) (*tensor.Tensor, error) {
	if z.Rank() != 5 || z.Dim(0) != 1 {
		return nil, fmt.Errorf("ltx2 dfr: keyframes %v, want (1, C, K, h, w)", z.Shape())
	}
	var parts []*tensor.Tensor
	for k := range z.Dim(2) {
		pl, err := narrowContigD(z, 2, k, 1)
		if err != nil {
			return nil, err
		}
		if pl, err = pl.To(p.Dev); err != nil {
			return nil, err
		}
		fr, err := p.VAE.Decode(pl) // (1, 3, 1, H, W) in [-1, 1]
		if err != nil {
			return nil, err
		}
		v, err := host(fr)
		if err != nil {
			return nil, err
		}
		H, W := fr.Dim(3), fr.Dim(4)
		rgb := make([]uint8, 3*H*W)
		for c := range 3 {
			for i := range H * W {
				x := min(max(v[c*H*W+i], -1), 1)
				rgb[3*i+c] = uint8(math.RoundToEven(float64(float32((x + 1) * 127.5))))
			}
		}
		big := models.ResizeRGBLanczos(rgb, W, H, 2*W, 2*H)
		px := make([]float32, 3*4*H*W)
		for c := range 3 {
			for i := range 4 * H * W {
				px[c*4*H*W+i] = float32(big[3*i+c])/127.5 - 1
			}
		}
		x, err := tensor.New(px, []int{1, 3, 1, 2 * H, 2 * W}, p.Dev)
		if err != nil {
			return nil, err
		}
		e, err := p.VAE.EncodeMean(x)
		if err != nil {
			return nil, err
		}
		parts = append(parts, e)
	}
	return ops.Concat(parts, 2)
}

// LTX2DFRRecipe is the DFR recipe of diffusers' LTX-2 docs, end to end.
type LTX2DFRRecipe struct {
	Prompt            string
	MaxSequenceLength int
	// Width and Height are the full size (multiples of 2x the VAE's
	// spatial scale): the first pass runs at half.
	Width, Height, Frames int
	FPS                   float64
	Conditions            []LTX2Keyframe
	Seed                  uint64
	// NoTemporal stops after the full-size pass (no temporal round: the
	// clip plays at FPS instead of 2·FPS).
	NoTemporal bool
	// DecodeAudio also makes the waveform (the first pass' audio).
	DecodeAudio   bool
	DecoderSteps  int
	DecoderTiling *models.LTX2DecodeTiling
	// OnStage sees each stage start: 1 the half-size pass, 2 the full-size
	// pass, 3 the temporal round, 4 the decode.
	OnStage func(stage int)
	OnStep  func(i int, x, ax []float32)
}

// GenerateDFRRecipe runs LTX2DFRPipeline at half size, the 2x latent
// upsampler on its latents and slots, LTX2DFRPipeline at full size from
// them (STAGE_2 sigmas, the half-size latents as the reference), one
// temporal refine round (doubling the frames and the frame rate), then
// trim_canvas and the decode. Lightricks' recipe loads the Pixel Spatial
// Upscaler IC-LoRA (weight 0.5) for the full-size pass; that LoRA is not
// applied here. The result's Frames is the decoded clip's; play it at
// 2·FPS (FPS with NoTemporal).
func (p *LTX2) GenerateDFRRecipe(o LTX2DFRRecipe) (*LTX2Result, error) {
	if o.FPS == 0 {
		o.FPS = 24
	}
	ss, ts := p.VAE.SpatialScale(), p.VAE.TemporalScale()
	if o.Width%(2*ss) != 0 || o.Height%(2*ss) != 0 {
		return nil, fmt.Errorf("ltx2 dfr: width and height must be multiples of %d (the first pass runs at half size)", 2*ss)
	}
	stage := func(s int) {
		if o.OnStage != nil {
			o.OnStage(s)
		}
	}
	stage(1)
	r1, err := p.GenerateDFR(LTX2DFROptions{Prompt: o.Prompt, MaxSequenceLength: o.MaxSequenceLength,
		Width: o.Width / 2, Height: o.Height / 2, Frames: o.Frames, FPS: o.FPS, Conditions: o.Conditions,
		Seed: o.Seed, OnStep: o.OnStep})
	if err != nil {
		return nil, err
	}
	frames := r1.Requested
	upv, err := p.Upsample(r1.Latents, LTX2UpsampleOptions{})
	if err != nil {
		return nil, err
	}
	upk, err := p.Upsample(r1.Slots, LTX2UpsampleOptions{})
	if err != nil {
		return nil, err
	}
	if p.opts.Sequential {
		p.Upsampler = nil
	}
	stage(2)
	r2, err := p.GenerateDFR(LTX2DFROptions{Prompt: o.Prompt, MaxSequenceLength: o.MaxSequenceLength,
		Width: o.Width, Height: o.Height, Frames: frames, FPS: o.FPS, Conditions: o.Conditions,
		Sigmas: LTX2Stage2Sigmas, Latents: upv, AudioLatents: r1.AudioLatents, SlotLatents: upk,
		SlotPositions: r1.SlotPositions, Reference: r1.Latents, Seed: o.Seed + 1, OnStep: o.OnStep})
	if err != nil {
		return nil, err
	}
	z, out := r2.Latents, frames
	if !o.NoTemporal {
		stage(3)
		var onStep func(int, int, []float32)
		if o.OnStep != nil {
			onStep = func(_, i int, x []float32) { o.OnStep(i, x, nil) }
		}
		r3, err := p.RefineDFRRound(LTX2DFRRoundOptions{Prompt: o.Prompt, MaxSequenceLength: o.MaxSequenceLength,
			Latents: r2.Latents, Slots: r2.Slots, SlotPositions: r2.SlotPositions, AudioLatents: r1.AudioLatents,
			Conditions: o.Conditions, ConditionFrames: frames, FPS: o.FPS,
			SourceSeconds: float64(r2.Frames) / o.FPS, Seed: o.Seed + 2, OnStep: onStep})
		if err != nil {
			return nil, err
		}
		z, out = r3.Latents, 2*(frames-1)+1
	}
	if z, err = LTX2TrimCanvas(z, out, ts); err != nil {
		return nil, err
	}
	if p.opts.Sequential {
		p.Transformer, p.TemporalUpsampler = nil, nil
		releaseMemory()
	}
	stage(4)
	res := &LTX2Result{Latents: z, AudioLatents: r1.AudioLatents, Frames: out}
	var vid *tensor.Tensor
	if p.DiffusionDecoder != nil {
		p.DiffusionDecoder.Tiling = o.DecoderTiling
		vid, err = p.DiffusionDecoder.Decode(z, nil, o.DecoderSteps, o.Seed^0xd1ffd3c0de)
	} else {
		vid, err = p.VAE.Decode(z)
	}
	if err != nil {
		return nil, err
	}
	if res.Video, err = toUnitRange(vid); err != nil {
		return nil, err
	}
	if o.DecodeAudio {
		if p.Vocoder == nil {
			return nil, fmt.Errorf("ltx2: the audio VAE / vocoder are not loaded (LTX2LoadOptions.NoAudio)")
		}
		az, err := r1.AudioLatents.To(p.audioDev)
		if err != nil {
			return nil, err
		}
		mel, err := p.AudioVAE.Decode(az)
		if err != nil {
			return nil, err
		}
		wav, err := p.Vocoder.Forward(mel)
		if err != nil {
			return nil, err
		}
		if res.Audio, err = wav.To(device.CPU()); err != nil {
			return nil, err
		}
		res.SampleRate = p.Vocoder.SampleRate()
	}
	return res, nil
}
