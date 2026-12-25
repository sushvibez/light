package models

import (
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Lumina-DiMOO (Alpha-VLLM/Lumina-DiMOO): LLaDA-8B with its vocabulary
// extended by 8192 image tokens (the codes of DiMOOVQ), run as a masked
// diffusion model over one joint sequence of text and image tokens. Text to
// image and editing fill a canvas of mask tokens (one newline token after
// every row of codes) with MaskGIT's parallel decoding: each step samples
// every masked code (Gumbel-max at the temperature, classifier-free guidance
// on the logits), then masks the least confident again (Gumbel-perturbed
// log-probabilities) down to a cosine schedule. Understanding fills a text
// canvas with LLaDA's low-confidence remasking over blocks. The model is
// loaded by LoadLLaDA (the checkpoint keeps LLaDA's names).

// DiMOOTokens are the special token ids the release hard-codes (config.py).
type DiMOOTokens struct {
	Mask, Newline, BOA, EOA, BOI, EOI, Uncondition, EOS int64
	ImageOffset                                         int64 // <IMAGE0>, the first image code
	Codebook                                            int
}

// DiMOOReleaseTokens are Lumina-DiMOO's ids.
func DiMOOReleaseTokens() DiMOOTokens {
	return DiMOOTokens{Mask: 126336, Newline: 126084, BOA: 126354, EOA: 126355, BOI: 126349, EOI: 126350,
		Uncondition: 126351, EOS: 126081, ImageOffset: 126356, Codebook: 8192}
}

// The release's system prompts (utils/prompt_utils.py).
const (
	DiMOOSystemT2I        = "Generate an image according to the text prompt."
	DiMOOSystemEdit       = "Generate an image applying the following editing instruction based on the original image."
	DiMOOSystemUnderstand = "You are a multimodal model that can process both text and images. Answer the following question based on the provided images. Analyze each image and combine relevant details to answer."
)

// DiMOOPrompts are the conditional and unconditional prompt strings of
// generate_text_to_image_prompt / generate_image_to_image_prompt for a
// system prompt (DiMOOSystemT2I, DiMOOSystemEdit, ...).
func DiMOOPrompts(system, prompt string) (cond, uncond string) {
	cond = "<system>" + system + "</system><user>" + prompt + "</user>"
	uncond = "<system>" + system + "</system><user><uncondition></user>"
	return
}

// DiMOOEditPrompt is generate_image_to_image_prompt: the system prompt and
// user text for an edit type of inference_i2i.py ("edit", "canny_pred",
// "depth_control", "subject_driven", "image_ref_transfer", "multi_view_<view>",
// ...), and the prompts built from them.
func DiMOOEditPrompt(editType, prompt string) (cond, uncond string) {
	system, text := "Generate an image according to the prompt and image.", prompt
	desc := map[string]string{"canny": "canny edge map", "hed": "hed edge map", "normal": "normal map",
		"sam2mask": "sam2 mask", "depth": "depth map", "openpose": "pose estimation map"}
	switch {
	case strings.Contains(editType, "dense"):
		d, ok := desc[strings.Split(editType, "_")[0]]
		if !ok {
			d = "dense map"
		}
		system, text = "Perform dense prediction on the given images.", "Generate a "+d+" according to the image."
	case strings.Contains(editType, "control"):
		system = "Generate an image according to the text prompt and the given control image."
	case strings.Contains(editType, "subject"):
		system = "Generate an image according to the text prompt and the given object image."
	case strings.Contains(editType, "edit"):
		system = DiMOOSystemEdit
	case strings.Contains(editType, "ref_transfer"):
		system = "Transform the current image into the style of the provided image."
		text = system
	case strings.Contains(editType, "multi_view"):
		parts := strings.Split(editType, "_")
		system = "Generate a view-image based on the given image."
		text = "Generate the " + parts[len(parts)-1] + " view based on the provided front view."
	}
	return DiMOOPrompts(system, text)
}

// DiMOOAddBreakLine is the release's add_break_line: the first h rows of
// w tokens (Python slices: short or empty past the end), each followed by
// nl.
func DiMOOAddBreakLine(seq []int64, h, w int, nl int64) []int64 {
	out := make([]int64, 0, h*(w+1))
	for i := range h {
		a, b := min(i*w, len(seq)), min((i+1)*w, len(seq))
		out = append(append(out, seq[a:b]...), nl)
	}
	return out
}

// DiMOOImageCanvas is the answer canvas of inference_t2i.py: <answer>
// <IMAGE> rows of masks (or img, a painted canvas from PaintTokens) with
// newlines </IMAGE> </answer>.
func DiMOOImageCanvas(gh, gw int, img []int64, tok DiMOOTokens) []int64 {
	if img == nil {
		m := make([]int64, gh*gw)
		for i := range m {
			m[i] = tok.Mask
		}
		img = DiMOOAddBreakLine(m, gh, gw, tok.Newline)
	}
	out := append([]int64{tok.BOA, tok.BOI}, img...)
	return append(out, tok.EOI, tok.EOA)
}

// DiMOOI2ISequences builds inference_i2i.py's inputs: the conditional
// sequence (prompt with the input image's tokens, wrapped in <IMAGE> ...
// </IMAGE>, before its last token, then the canvas), the text- and
// image-unconditional prefixes, and the canvas's first code position.
func DiMOOI2ISequences(prompt, uncond, image []int64, gh, gw int, tok DiMOOTokens) (seq, uncondText, uncondImage []int64, codeStart int) {
	in := append(append([]int64{tok.BOI}, image...), tok.EOI)
	splice := func(p []int64) []int64 {
		out := append(append([]int64(nil), p[:len(p)-1]...), in...)
		return append(out, p[len(p)-1])
	}
	con := splice(prompt)
	codeStart = len(con) + 2
	seq = append(con, DiMOOImageCanvas(gh, gw, nil, tok)...)
	return seq, splice(uncond), append([]int64(nil), prompt...), codeStart
}

// DiMOOUnderstandSequence builds inference_mmu.py's input: the question's
// tokens with the image's before the last, then <answer>, genLen masks and
// </answer>; and the first mask's position. image is the release's
// encode_img_with_breaks output without the <IMAGE> wrap; as the release
// does, the wrapped tokens go through add_break_line a second time, which
// re-cuts them into rows of gw (and drops the last gh + 2).
func DiMOOUnderstandSequence(question, image []int64, gh, gw, genLen int, tok DiMOOTokens) ([]int64, int) {
	img := append(append([]int64{tok.BOI}, image...), tok.EOI)
	img = DiMOOAddBreakLine(img, gh, gw, tok.Newline)
	seq := append(append([]int64(nil), question[:len(question)-1]...), img...)
	seq = append(seq, question[len(question)-1], tok.BOA)
	codeStart := len(seq)
	for range genLen {
		seq = append(seq, tok.Mask)
	}
	return append(seq, tok.EOA), codeStart
}

// DiMOOCropSize is var_center_crop's choice for a w x h image among
// generate_crop_size_list((side/32)^2, 32): the size of aspect ratio closest
// to the image's (the larger on ties).
func DiMOOCropSize(w, h, side int) (int, int) {
	n := (side / 32) * (side / 32)
	bw, bh, best := 0, 0, -1.0
	for wp, hp := n, 1; wp > 0; {
		if float64(max(wp, hp))/float64(min(wp, hp)) <= 4 {
			cw, ch := wp*32, hp*32
			rw, rh := float64(cw)/float64(w), float64(ch)/float64(h)
			r := math.Min(rw, rh) / math.Max(rw, rh)
			if r > best || (r == best && (cw > bw || (cw == bw && ch > bh))) {
				bw, bh, best = cw, ch, r
			}
		}
		if (hp+1)*wp <= n {
			hp++
		} else {
			wp--
		}
	}
	return bw, bh
}

// DiMOOCrop is the release's var_center_crop(img, generate_crop_size_list(
// (side/32)^2, 32)): halve with BOX while both sides are at least twice the
// crop, scale with Pillow's bicubic to cover it, then crop. The release
// crops at a random offset (random.randint); this crops the centre.
// Returns RGB bytes and the size.
func DiMOOCrop(img image.Image, side int) ([]uint8, int, int) {
	rgb, w, h := rgbBytes(img)
	cw, ch := DiMOOCropSize(w, h, side)
	for w >= 2*cw && h >= 2*ch {
		rgb, w, h = pilResizeBox(rgb, w, h, w/2, h/2), w/2, h/2
	}
	s := math.Max(float64(cw)/float64(w), float64(ch)/float64(h))
	nw, nh := int(math.RoundToEven(float64(w)*s)), int(math.RoundToEven(float64(h)*s))
	if nw != w || nh != h {
		rgb, w, h = PILBicubicRGB(rgb, w, h, nw, nh), nw, nh
	}
	l, t := (w-cw)/2, (h-ch)/2
	out := make([]uint8, cw*ch*3)
	for y := range ch {
		copy(out[y*cw*3:(y+1)*cw*3], rgb[((t+y)*w+l)*3:((t+y)*w+l+cw)*3])
	}
	return out, cw, ch
}

// DiMOOImageOpts controls DiMOOGenerateImage.
type DiMOOImageOpts struct {
	Steps       int     // timesteps (the release: 64)
	CFG         float64 // text guidance (cfg_scale; t2i 4, i2i 2.5)
	CFGImage    float64 // image guidance (cfg_img, i2i 4)
	Temperature float64 // Gumbel-max sampling and remasking noise (1); 0 is greedy
	// Seed starts PyTorch's CPU generator (torch.manual_seed): with it the
	// noise is the release's on the CPU, draw for draw. Uniform, when set,
	// replaces that stream (values in [0, 1)).
	Seed    uint32
	Uniform func() float32
	// OnStep, when set, sees the sequence at the start of each step.
	OnStep func(step int, seq []int64)
	// Force (tests), when set, may overwrite the sequence at the start of
	// each step (teacher forcing from a reference run).
	Force func(step int, seq []int64)
	// OnLogits (tests) sees each step's masked positions, their
	// conditional and unconditional (text) image logits (rows of
	// Codebook; uncond nil without guidance) and the sampled codes.
	OnLogits func(step int, masked []int, cond, uncond []float32, sampled []int)
}

// torchUniform is torch.rand on the CPU in float32 after
// torch.manual_seed(seed): one Mersenne Twister draw per value, its low 24
// bits / 2^24.
func torchUniform(seed uint32) func() float32 {
	mt := newMirageMT(seed)
	return func() float32 { return float32(mt.next()&(1<<24-1)) / (1 << 24) }
}

// dimooGumbel is the release's gumbel_noise in float32:
// -log(-log(u + 1e-20) + 1e-20).
func dimooGumbel(u float32) float32 {
	const eps = float32(1e-20)
	a := float32(math.Log(float64(u + eps)))
	return -float32(math.Log(float64(-a + eps)))
}

// DiMOOModel is the masked diffusion LM with a head restricted to the image
// codes (the last Codebook rows of the LM head).
type DiMOOModel struct {
	LM  *Llama
	Tok DiMOOTokens
	img *nn.Linear
}

// NewDiMOOModel wraps a model loaded with LoadLLaDA.
func NewDiMOOModel(lm *Llama, tok DiMOOTokens) (*DiMOOModel, error) {
	V := lm.Cfg.VocabSize
	if int64(V-tok.Codebook) != tok.ImageOffset {
		return nil, fmt.Errorf("DiMOO: vocabulary %d - %d codes is not the image offset %d", V, tok.Codebook, tok.ImageOffset)
	}
	if lm.LMHead == nil || lm.LMHead.W == nil || !(lm.LMHead.W.DType() == dtype.F32 || lm.LMHead.W.DType() == dtype.BF16 || lm.LMHead.W.DType() == dtype.F16) {
		return nil, fmt.Errorf("DiMOO: the LM head must be a plain F32 / 16-bit weight")
	}
	w, err := lm.LMHead.W.Narrow(0, V-tok.Codebook, tok.Codebook)
	if err == nil {
		w, err = w.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	head, err := nn.NewLinearTied(w, false, w.Device())
	if err != nil {
		return nil, err
	}
	return &DiMOOModel{LM: lm, Tok: tok, img: head}, nil
}

// rows runs seq bidirectionally and returns the logits of the given
// positions through head (all of the LM head when nil), F32 on the host,
// row after row.
func (d *DiMOOModel) rows(seq []int64, pos []int, head *nn.Linear) ([]float32, error) {
	if len(pos) == 0 {
		return nil, nil
	}
	m := d.LM
	dev := m.TokenEmb.Weight.Device()
	x, err := tensor.New(seq, []int{1, len(seq)}, dev)
	if err != nil {
		return nil, err
	}
	h, err := m.Embed(x)
	if err != nil {
		return nil, err
	}
	if h, err = m.EncodeEmbeds(h); err != nil {
		return nil, err
	}
	if h, err = h.Reshape(len(seq), h.Dim(2)); err != nil {
		return nil, err
	}
	idx := make([]int64, len(pos))
	for i, p := range pos {
		idx[i] = int64(p)
	}
	it, err := tensor.New(idx, []int{len(idx)}, dev)
	if err != nil {
		return nil, err
	}
	if h, err = ops.IndexSelect(h, it); err != nil {
		return nil, err
	}
	if head == nil {
		head = m.LMHead
	}
	out, err := head.Forward(h)
	if err != nil {
		return nil, err
	}
	if out.DType() != dtype.F32 {
		if out, err = ops.Cast(out, dtype.F32); err != nil {
			return nil, err
		}
	}
	if out, err = out.To(device.CPU()); err != nil {
		return nil, err
	}
	if out, err = out.Contiguous(); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](out)...), nil
}

// ImageLogits returns the image-code logits (len(pos), Codebook) of seq at
// the given positions.
func (d *DiMOOModel) ImageLogits(seq []int64, pos []int) ([]float32, error) {
	return d.rows(seq, pos, d.img)
}

// GenerateImage is the release's generate_image (uncondImage nil: text to
// image and in/outpainting, guidance (1+CFG)·cond − CFG·uncond when CFG > 0)
// and generate_i2i (uncondImage set: cond + CFG·(cond − uncond_text) +
// CFGImage·(cond − uncond_image)). seq holds the canvas from codeStart − 2
// (<answer> <IMAGE>) to the end; uncondText / uncondImage are the prefixes
// the canvas is appended to. Returns the codes (0..Codebook−1, row-major,
// newlines removed).
func (d *DiMOOModel) GenerateImage(seq []int64, codeStart int, uncondText, uncondImage []int64, o DiMOOImageOpts) ([]int64, error) {
	tok, CB := d.Tok, d.Tok.Codebook
	if o.Steps <= 0 {
		return nil, fmt.Errorf("DiMOO: steps must be > 0")
	}
	if codeStart < 2 || codeStart > len(seq)-2 {
		return nil, fmt.Errorf("DiMOO: code start %d outside the sequence", codeStart)
	}
	x := append([]int64(nil), seq...)
	uni := o.Uniform
	if uni == nil {
		uni = torchUniform(o.Seed)
	}
	vqLen := 0
	for _, t := range x {
		if t == tok.Mask {
			vqLen++
		}
	}
	i2i := uncondImage != nil
	guided := o.CFG > 0 || (i2i && o.CFGImage > 0)
	tail := codeStart - 2
	f32 := func(v float64) float32 { return float32(v) }
	for step := range o.Steps {
		if o.Force != nil {
			o.Force(step, x)
		}
		var masked []int
		for i, t := range x {
			if t == tok.Mask {
				masked = append(masked, i)
			}
		}
		if len(masked) == 0 {
			break
		}
		if o.OnStep != nil {
			o.OnStep(step, x)
		}
		keep := 0
		if step < o.Steps-1 {
			// cosine_schedule on a float32 tensor: cos(π/2 · t), floor(n · frac).
			t := f32(float64(step+1) / float64(o.Steps))
			frac := f32(math.Cos(float64(f32(0.5*math.Pi) * t)))
			keep = max(int(math.Floor(float64(f32(float64(vqLen))*frac))), 1)
		}
		L := len(masked)
		cond, err := d.ImageLogits(x, masked)
		if err != nil {
			return nil, err
		}
		logits := cond
		var u1 []float32
		if guided {
			un := func(prefix []int64) ([]float32, error) {
				s := append(append([]int64(nil), prefix...), x[tail:]...)
				pos := make([]int, L)
				for i, p := range masked {
					pos[i] = p - tail + len(prefix)
				}
				return d.ImageLogits(s, pos)
			}
			u1, err = un(uncondText)
			if err != nil {
				return nil, err
			}
			logits = make([]float32, len(cond))
			if !i2i {
				a, b := f32(1+o.CFG), f32(o.CFG)
				for i := range logits {
					logits[i] = float32(a*cond[i]) - float32(b*u1[i])
				}
			} else {
				s1, s2 := f32(o.CFG), f32(o.CFGImage)
				for i := range logits {
					logits[i] = cond[i] + float32(s1*float32(cond[i]-u1[i]))
				}
				if s2 != 0 {
					u2, err := un(uncondImage)
					if err != nil {
						return nil, err
					}
					for i := range logits {
						logits[i] += float32(s2 * float32(cond[i]-u2[i]))
					}
				}
			}
		}
		// gumbel_max_sample, then the softmax probability of each sample.
		sampled := make([]int, L)
		conf := make([]float32, L)
		tau := f32(o.Temperature)
		for r := range L {
			row := logits[r*CB : (r+1)*CB]
			best, bv := 0, float32(math.Inf(-1))
			for v, l := range row {
				s := l
				if o.Temperature != 0 {
					s = float32(l/tau) + dimooGumbel(uni())
				}
				if s > bv {
					best, bv = v, s
				}
			}
			sampled[r] = best
			mx := row[0]
			for _, l := range row {
				mx = max(mx, l)
			}
			var sum float64
			for _, l := range row {
				sum += math.Exp(float64(l - mx))
			}
			conf[r] = float32(math.Exp(float64(row[best]-mx)) / sum)
		}
		if o.OnLogits != nil {
			o.OnLogits(step, masked, cond, u1, sampled)
		}
		for r, p := range masked {
			x[p] = int64(sampled[r]) + tok.ImageOffset
		}
		// mask_by_random_topk: keep the keep lowest Gumbel-perturbed
		// log-confidences masked (the noise is drawn at temperature 0 too).
		c := make([]float32, L)
		for r := range L {
			g := dimooGumbel(uni())
			c[r] = float32(math.Log(float64(max(conf[r], 1e-20)))) + float32(f32(o.Temperature)*g)
		}
		sorted := append([]float32(nil), c...)
		sort.Slice(sorted, func(a, b int) bool { return sorted[a] < sorted[b] })
		cut := sorted[min(max(keep, 0), L-1)]
		for r, p := range masked {
			if c[r] < cut {
				x[p] = tok.Mask
			}
		}
	}
	var codes []int64
	for _, t := range x[codeStart : len(x)-2] {
		if t != tok.Newline {
			codes = append(codes, t-tok.ImageOffset)
		}
	}
	for _, c := range codes {
		if c < 0 || c >= int64(CB) {
			return nil, fmt.Errorf("DiMOO: the canvas holds a non-image token %d", c+tok.ImageOffset)
		}
	}
	return codes, nil
}

// DiMOOTextOpts controls GenerateText.
type DiMOOTextOpts struct {
	GenLength, BlockLength, Steps int     // the release: 1024, 256, 128
	CFG                           float64 // unsupervised CFG (the release: 0)
	Temperature                   float64 // 0 (the release's default) is greedy; otherwise Gumbel noise from Rng (not torch's stream)
	Rng                           *rand.Rand
	// StopAtEOS ends after the first block holding EOS (the release means
	// to; its early stop raises NameError).
	StopAtEOS bool
	OnBlock   func(block int, seq []int64)
	// Force (tests), when set, may overwrite the whole sequence at the
	// start of each step (teacher forcing); OnStep sees it after each
	// step's tokens are placed.
	Force  func(block, step int, seq []int64)
	OnStep func(block, step int, seq []int64)
}

// GenerateText is the release's generate_text_understanding: low-confidence
// remasking of the mask canvas at codeStart over GenLength / BlockLength
// semi-autoregressive blocks, Steps divided among them. seq is
// DiMOOUnderstandSequence's. Returns the generated tokens (the canvas,
// without the closing </answer>).
func (d *DiMOOModel) GenerateText(seq []int64, codeStart int, o DiMOOTextOpts) ([]int64, error) {
	tok := d.Tok
	G, BL := o.GenLength, o.BlockLength
	if BL <= 0 {
		BL = G
	}
	if G <= 0 || G%BL != 0 || o.Steps <= 0 || o.Steps%(G/BL) != 0 {
		return nil, fmt.Errorf("DiMOO: gen length %d, block length %d, steps %d: need gen = k·block and steps a multiple of k", G, BL, o.Steps)
	}
	if codeStart+G > len(seq) {
		return nil, fmt.Errorf("DiMOO: canvas of %d at %d past the sequence (%d)", G, codeStart, len(seq))
	}
	nb, steps := G/BL, o.Steps/(G/BL)
	x := append([]int64(nil), seq...)
	prompt := make([]bool, len(x))
	for i, t := range x {
		prompt[i] = t != tok.Mask
	}
	mo := &MaskedDiffusionOpts{Rng: o.Rng}
	for b := range nb {
		start, end := codeStart+b*BL, codeStart+(b+1)*BL
		masked := 0
		for i := start; i < end; i++ {
			if x[i] == tok.Mask {
				masked++
			}
		}
		for s := range steps {
			if o.Force != nil {
				o.Force(b, s, x)
			}
			k := masked / steps
			if s < masked%steps {
				k++
			}
			// Only the block's masked positions can be chosen (the rest
			// have confidence −inf), so only their logits are needed.
			var pos []int
			for i := start; i < end; i++ {
				if x[i] == tok.Mask {
					pos = append(pos, i)
				}
			}
			if len(pos) == 0 {
				continue
			}
			logits, err := d.rows(x, pos, nil)
			if err != nil {
				return nil, err
			}
			V := len(logits) / len(pos)
			if o.CFG > 0 {
				un := append([]int64(nil), x...)
				for i := range un {
					if prompt[i] {
						un[i] = tok.Mask
					}
				}
				ul, err := d.rows(un, pos, nil)
				if err != nil {
					return nil, err
				}
				a := float32(o.CFG + 1)
				for i := range logits {
					logits[i] = ul[i] + float32(a*float32(logits[i]-ul[i]))
				}
			}
			type cand struct {
				pos  int
				tok  int64
				conf float64
			}
			cands := make([]cand, len(pos))
			for r, p := range pos {
				row := logits[r*V : (r+1)*V]
				t := argmaxGumbel(row, o.Temperature, mo)
				cands[r] = cand{p, int64(t), softmaxAt(row, t)}
			}
			sort.SliceStable(cands, func(a, b int) bool { return cands[a].conf > cands[b].conf })
			for _, c := range cands[:min(k, len(cands))] {
				x[c.pos] = c.tok
			}
			if o.OnStep != nil {
				o.OnStep(b, s, x)
			}
		}
		if o.OnBlock != nil {
			o.OnBlock(b, x[codeStart:codeStart+G])
		}
		if o.StopAtEOS {
			for _, t := range x[codeStart:end] {
				if t == tok.EOS {
					return append([]int64(nil), x[codeStart:end]...), nil
				}
			}
		}
	}
	return append([]int64(nil), x[codeStart:codeStart+G]...), nil
}

// LoadDiMOOTokenizer loads the release's tokenizer (tokenizer.json with
// tokenizer_config.json) from a local folder or the Hub repo.
func LoadDiMOOTokenizer(repo string) (tokenizer.Tokenizer, error) {
	p := filepath.Join(repo, "tokenizer.json")
	if _, err := os.Stat(p); err != nil {
		if p, err = hub.Download(repo, "main", "tokenizer.json"); err != nil {
			return nil, err
		}
		if _, err := hub.Download(repo, "main", "tokenizer_config.json"); err != nil {
			return nil, err
		}
	}
	return tokenizer.Load(p)
}

// DiMOOEncode is the release's tokenizer(text)["input_ids"] (no BOS).
func DiMOOEncode(tk tokenizer.Tokenizer, text string) []int64 {
	ids := tk.Encode(text)
	out := make([]int64, len(ids))
	for i, id := range ids {
		out[i] = int64(id)
	}
	return out
}
