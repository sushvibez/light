package diffusion

import (
	"fmt"
	"image"
	"math"
	"path/filepath"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// MiniMaxH3Reference is one ref2va reference: an image (a subject, style
// or scene) or an audio clip (a voice or music; never alone). Video
// references (motion + soundtrack) are not supported yet: they need
// Qwen3-VL's video vision blocks.
type MiniMaxH3Reference struct {
	Image image.Image
	// Audio is a mono or stereo waveform (channels of samples) at
	// SampleRate (0: the audio VAE's 32 kHz; other rates are not
	// resampled yet).
	Audio      [][]float32
	SampleRate int
}

// h3Refs is a request's normalized references.
type h3Refs struct {
	items  []h3Item       // the presentation, in packed order
	images []image.Image  // image references, normalized, in packed order
	sizes  []image.Point  // their sizes
	kinds  []string       // "image" / "audio" per reference
	arows  []int          // audio rows per audio reference
	audio  *tensor.Tensor // (Σ rows, latent channels) normalized reference rows
}

// h3RefBlock is one reference block of the ref2va layout: an image's
// latent geometry (frames, height, width) or an audio clip's row count.
type h3RefBlock struct {
	Kind      string
	F, H, W   int
	AudioRows int
}

func (r *h3Refs) blocks(ratio int) []h3RefBlock {
	var out []h3RefBlock
	im, au := 0, 0
	for _, k := range r.kinds {
		if k == "image" {
			s := r.sizes[im]
			out = append(out, h3RefBlock{Kind: k, F: 1, H: s.Y / ratio, W: s.X / ratio})
			im++
		} else {
			out = append(out, h3RefBlock{Kind: k, AudioRows: r.arows[au]})
			au++
		}
	}
	return out
}

// minimaxRefImage is MiniMaxH3Ref2VASetupStep's image rule: resized
// (Pillow Lanczos) so its short edge is short, both sides rounded
// (half to even) to multiples of 32, at least 32.
func minimaxRefImage(img image.Image, short int) (image.Image, error) {
	rgb, w, h := models.ImageRGB(img)
	tw, th, err := minimaxRefSize(w, h, short)
	if err != nil {
		return nil, err
	}
	if tw != w || th != h {
		rgb = models.ResizeRGBLanczos(rgb, w, h, tw, th)
	}
	return rgbImage(rgb, tw, th), nil
}

func minimaxRefSize(w, h, short int) (tw, th int, err error) {
	if w <= 0 || h <= 0 || w > 4*h || h > 4*w {
		return 0, 0, fmt.Errorf("minimax-h3: a reference image must be within 1:4 and 4:1, got %dx%d", w, h)
	}
	if short < 32 {
		return 0, 0, fmt.Errorf("minimax-h3: a reference short edge of %d (at least 32)", short)
	}
	scale := float64(short) / float64(min(w, h))
	th = max(32, int(math.RoundToEven(float64(h)*scale/32))*32)
	tw = max(32, int(math.RoundToEven(float64(w)*scale/32))*32)
	return tw, th, nil
}

// MiniMaxH3RefShortEdge is the released checkpoint's reference size.
const MiniMaxH3RefShortEdge = 2048

// MiniMaxH3RefRows is what an image reference of w x h pixels costs at a
// short edge (0: MiniMaxH3RefShortEdge): the size it is resized to and the
// rows it adds to the DiT's sequence, its latent patches and its vision
// tokens in the conditioner's part (each also in the conditioner's own
// sequence), for the released model's 16x VAE, 2x2 patches and Qwen3-VL
// processor.
func MiniMaxH3RefRows(w, h, short int) (tw, th, rows int, err error) {
	if short == 0 {
		short = MiniMaxH3RefShortEdge
	}
	if tw, th, err = minimaxRefSize(w, h, short); err != nil {
		return 0, 0, 0, err
	}
	n, err := models.Qwen35ImageTokens(tw, th, models.Qwen35ImageConfig{PatchSize: 16, MergeSize: 2, MinPixels: 65536, MaxPixels: 16777216})
	return tw, th, (tw/32)*(th/32) + n + 2, err // + vision start / end
}

// MiniMaxH3ClipRows is the generated clip's part of the sequence for w x h
// pixels (0: the default 16:9 canvas) and frames, the released model's
// geometry: video latent patches and stereo audio latents.
func MiniMaxH3ClipRows(w, h, frames int) (int, error) {
	if w == 0 || h == 0 {
		var err error
		if w, h, err = MiniMaxH3Canvas(16, 9); err != nil {
			return 0, err
		}
	}
	frames = MiniMaxH3AlignFrames(frames)
	return ((frames-5)/17*5+2)*(w/32)*(h/32) + 2*int(math.RoundToEven(float64(frames)/MiniMaxH3FPS*minimaxH3AudioRate)), nil
}

// prepareReferences normalizes the references (images to their short
// edge, audio truncated to the clip and encoded to normalized
// channel-major rows) and builds the presentation's items.
func (p *MiniMaxH3) prepareReferences(refs []MiniMaxH3Reference, frames, short int) (*h3Refs, error) {
	if short == 0 {
		short = MiniMaxH3RefShortEdge
	}
	r := &h3Refs{}
	nimg, naud := 0, 0
	var rows []*tensor.Tensor
	for i, ref := range refs {
		switch {
		case ref.Image != nil && ref.Audio != nil:
			return nil, fmt.Errorf("minimax-h3: reference %d is both an image and audio", i)
		case ref.Image != nil:
			img, err := minimaxRefImage(ref.Image, short)
			if err != nil {
				return nil, err
			}
			nimg++
			r.items = append(r.items, h3Item{fmt.Sprintf("<Picture %d>: ", nimg), img})
			r.images = append(r.images, img)
			r.sizes = append(r.sizes, img.Bounds().Size())
			r.kinds = append(r.kinds, "image")
		case ref.Audio != nil:
			naud++
			r.items = append(r.items, h3Item{fmt.Sprintf("<Audio %d>: ", naud), nil})
			a, err := p.referenceAudioRows(ref, float64(frames)/MiniMaxH3FPS)
			if err != nil {
				return nil, err
			}
			rows = append(rows, a)
			r.arows = append(r.arows, a.Dim(0))
			r.kinds = append(r.kinds, "audio")
		default:
			return nil, fmt.Errorf("minimax-h3: reference %d has neither an image nor audio", i)
		}
	}
	if nimg == 0 {
		return nil, fmt.Errorf("minimax-h3: an audio reference needs at least one image reference")
	}
	if nimg > 9 || naud > 3 {
		return nil, fmt.Errorf("minimax-h3: at most 9 image and 3 audio references (got %d, %d)", nimg, naud)
	}
	if len(rows) > 0 {
		var err error
		if r.audio, err = ops.Concat(rows, 0); err != nil {
			return nil, err
		}
	}
	return r, nil
}

// referenceAudioRows is the audio reference encoding: the waveform
// truncated to maxSec, a mono one duplicated, each channel through the
// audio VAE encoder's posterior mean, normalized, as channel-major rows
// (2·n, latent channels).
func (p *MiniMaxH3) referenceAudioRows(ref MiniMaxH3Reference, maxSec float64) (*tensor.Tensor, error) {
	rate := p.acfg.SamplingRate
	if ref.SampleRate != 0 && ref.SampleRate != rate {
		return nil, fmt.Errorf("minimax-h3: audio reference at %d Hz; resample it to %d Hz first", ref.SampleRate, rate)
	}
	ch := ref.Audio
	if len(ch) == 1 {
		ch = [][]float32{ch[0], ch[0]}
	}
	if len(ch) != 2 || len(ch[0]) == 0 || len(ch[0]) != len(ch[1]) {
		return nil, fmt.Errorf("minimax-h3: an audio reference must be a mono or stereo waveform")
	}
	n := min(len(ch[0]), int(maxSec*float64(rate)))
	wav := make([]float32, 0, 2*n)
	wav = append(append(wav, ch[0][:n]...), ch[1][:n]...)
	if p.AudioEncoder == nil {
		e, err := models.LoadMiniMaxH3AudioEncoder(filepath.Join(p.dir, "audio_vae"), p.Dev)
		if err != nil {
			return nil, fmt.Errorf("minimax-h3 audio encoder: %w", err)
		}
		p.AudioEncoder = e
	}
	x, err := tensor.New(wav, []int{2, 1, n}, p.Dev)
	if err != nil {
		return nil, err
	}
	m, err := p.AudioEncoder.EncodeMean(x) // (2, C, L)
	if err != nil {
		return nil, err
	}
	z, err := minimaxNormalize(m, p.acfg.LatentsMean, p.acfg.LatentsStd)
	if err != nil {
		return nil, err
	}
	rows, err := permuteContigD(z, 0, 2, 1)
	if err != nil {
		return nil, err
	}
	return rows.Reshape(2*z.Dim(2), z.Dim(1))
}

// MiniMaxH3PackRef2VA is MiniMaxH3Ref2VAPrepareLayoutStep's
// build_ref2va_packed_sequence: [text | reference blocks | target audio |
// target video] with one shared rotary clock that each block advances
// (an image by 1, an audio clip by its latents); it returns the layout and
// the reference video and audio row counts.
func MiniMaxH3PackRef2VA(textTags []int, refs []h3RefBlock, nlat, lh, lw, naud, ph, pw int) (*models.MiniMaxH3Layout, int, int, error) {
	nt := len(textTags)
	rowsPer := (lh / ph) * (lw / pw)
	ncv, nca := 0, 0
	for _, r := range refs {
		switch r.Kind {
		case "image":
			ncv += r.F * (r.H / ph) * (r.W / pw)
		case "audio":
			nca += r.AudioRows
		default:
			return nil, 0, 0, fmt.Errorf("minimax-h3: reference kind %q", r.Kind)
		}
	}
	S := nt + ncv + nca + 2*naud + nlat*rowsPer
	l := &models.MiniMaxH3Layout{Pos: make([][3]float64, S), Tags: make([]int, S)}
	for i := range nt {
		l.Pos[i][0] = float64(i)
		l.Tags[i] = textTags[i]
		l.TextIdx = append(l.TextIdx, i)
	}
	grid := func(h, w int) ([][2]float64, []float64) {
		sq := math.Sqrt(float64(h * w))
		hg, wg := minimaxSpatialGrid(h, ph, sq), minimaxSpatialGrid(w, pw, sq)
		var g [][2]float64
		for _, y := range hg {
			for _, x := range wg {
				g = append(g, [2]float64{y, x})
			}
		}
		return g, wg
	}
	audio := func(start, n int, t float64, wg []float64) {
		for k := range 2 * n {
			l.Pos[start+k][0] = t + float64(k%n)
			l.Pos[start+k][2] = wg[len(wg)-1]
			if k < n {
				l.Pos[start+k][2] = wg[0]
			}
		}
	}
	tg, twg := grid(lh, lw)
	var vref, aref []int
	cursor, t := nt, float64(nt)
	for _, r := range refs {
		if r.Kind == "image" {
			g, _ := grid(r.H, r.W)
			for f := range r.F {
				for k, yx := range g {
					l.Pos[cursor+f*len(g)+k] = [3]float64{t, yx[0], yx[1]}
				}
			}
			n := r.F * len(g)
			for i := cursor; i < cursor+n; i++ {
				vref = append(vref, i)
			}
			cursor += n
			t++
			continue
		}
		n := r.AudioRows / 2
		audio(cursor, n, t, twg)
		for i := cursor; i < cursor+r.AudioRows; i++ {
			aref = append(aref, i)
		}
		cursor += r.AudioRows
		t += float64(n)
	}
	as := cursor
	vs := as + 2*naud
	audio(as, naud, t, twg)
	cum := 0.0
	for f := range nlat {
		for k, yx := range tg {
			l.Pos[vs+f*rowsPer+k] = [3]float64{t + cum, yx[0], yx[1]}
		}
		cum += minimaxH3RopeFrame * minimaxH3FramesPerLatent[f%5]
	}
	l.VideoIdx = vref
	for i := vs; i < S; i++ {
		l.VideoIdx = append(l.VideoIdx, i)
	}
	l.AudioIdx = aref
	for i := as; i < vs; i++ {
		l.AudioIdx = append(l.AudioIdx, i)
	}
	for _, i := range l.AudioIdx {
		l.Tags[i] = models.MiniMaxH3TagAudio
	}
	for _, i := range l.VideoIdx {
		l.Tags[i] = models.MiniMaxH3TagVideo
	}
	return l, ncv, nca, nil
}
