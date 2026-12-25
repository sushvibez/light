package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Emu3.5 text to image and any to image (BAAI/Emu3.5-Image, BAAI/Emu3.5):
// pure next-token prediction of the vision tokenizer's codes with
// classifier-free guidance on the log-probabilities against an
// unconditional prompt without the text (github.com/baaivision/Emu3.5,
// inference.py with configs/example_config_t2i.py / _x2i.py).

// Emu35VQRepo is the vision tokenizer both releases use.
const Emu35VQRepo = "BAAI/Emu3.5-VisionTokenizer"

// IsEmu35 reports whether repo is an Emu3.5 release: a folder whose
// config.json has model_type "Emu3", or a Hub id naming Emu3.5 (not its
// vision tokenizer).
func IsEmu35(repo string) bool {
	if raw, err := os.ReadFile(filepath.Join(repo, "config.json")); err == nil {
		var c struct {
			ModelType string `json:"model_type"`
		}
		return json.Unmarshal(raw, &c) == nil && c.ModelType == "Emu3"
	}
	b := strings.ToLower(filepath.Base(strings.TrimRight(repo, "/\\")))
	return strings.HasPrefix(b, "emu3.5") && !strings.Contains(b, "tokenizer")
}

// Emu35 is a loaded release.
type Emu35 struct {
	AR  *models.Emu35AR
	VQ  *models.Emu35VQ
	Tok *tokenizer.BPE
}

// LoadEmu35 loads repo's decoder and tokenizer and the vision tokenizer vq
// ("" is repo/vq when that folder exists, else BAAI/Emu3.5-VisionTokenizer),
// weights at wdt (BF16 as released on GPUs; F32 on the CPU).
func LoadEmu35(repo, vq string, dev device.Device, wdt dtype.DType) (*Emu35, error) {
	if vq == "" {
		vq = Emu35VQRepo
		if st, err := os.Stat(filepath.Join(repo, "vq", "config.json")); err == nil && !st.IsDir() {
			vq = filepath.Join(repo, "vq")
		}
	}
	tp, err := hub.Download(repo, "main", "emu3.tiktoken")
	if err != nil {
		return nil, err
	}
	f, err := os.Open(tp)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	p := &Emu35{}
	if p.Tok, err = tokenizer.LoadTiktoken(f, emu35Pattern, models.Emu35Specials()); err != nil {
		return nil, fmt.Errorf("emu3.5 tokenizer: %w", err)
	}
	if p.VQ, err = models.LoadEmu35VQ(vq, dev, dtype.F32); err != nil {
		return nil, err
	}
	if p.AR, err = models.LoadEmu35AR(repo, dev, wdt); err != nil {
		return nil, err
	}
	return p, nil
}

// emu35Pattern is tokenization_emu3.py's PAT_STR (Qwen's split).
const emu35Pattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

// Emu35Request is one image to make.
type Emu35Request struct {
	Prompt string
	// Refs makes it any-to-image (the x2i template): the output takes the
	// last reference's token grid, as the release forces it.
	Refs []image.Image
	// Width and Height in pixels for text to image (rounded to 16; 0 is the
	// release's default 1168 x 880, "55*73" tokens).
	Width, Height int
	Guidance      float64 // 0: the release's 5 for text to image, 3 with references
	ImageArea     int     // reference images are resized to about this many pixels (0: 1024²)
	Seed          uint64
	MaxNewTokens  int // 0: 5120
	OnToken       func(done, total int)
	startImage    bool // tests: the prompt ends with <|image start|> (a tiny model never writes it)
}

// emu35Prompts are build_unc_and_template's prompts with the images in.
func (p *Emu35) prompts(question string, images []int64) (cond, unc []int64) {
	enc := func(s string) []int64 {
		ids := p.Tok.Encode(s)
		out := make([]int64, len(ids))
		for i, v := range ids {
			out[i] = int64(v)
		}
		return out
	}
	join := func(parts ...[]int64) []int64 {
		var out []int64
		for _, x := range parts {
			out = append(out, x...)
		}
		return out
	}
	if images == nil {
		return enc("<|extra_203|>You are a helpful assistant for t2i task. USER: " + question + " ASSISTANT: <|extra_100|>"),
			enc("<|extra_203|>You are a helpful assistant. USER:  ASSISTANT: <|extra_100|>")
	}
	// the image string starts and ends with markers, so the text around it
	// tokenizes on its own as in the release's single string
	return join(enc("<|extra_203|>You are a helpful assistant for x2i task. USER: "), images, enc(question+" ASSISTANT: <|extra_100|>")),
		join(enc("<|extra_203|>You are a helpful assistant. USER: "), images, enc(" ASSISTANT: <|extra_100|>"))
}

// Emu35SmartSize is smart_resize's target size for a w x h image and area.
func Emu35SmartSize(w, h, area int) (int, int) {
	aspect := float64(w) / float64(h)
	nh := int(math.Sqrt(float64(area) / aspect))
	nw := int(float64(nh) * aspect)
	r := func(x int) int { return (x + 8) / 16 * 16 }
	return r(nw), r(nh)
}

// ImageTokens is build_image: img resized (Pillow bicubic) to about area
// pixels in multiples of 16, encoded, as its token string.
func (p *Emu35) ImageTokens(img image.Image, area int) ([]int64, error) {
	rgb, w, h := models.ImageRGB(img)
	ow, oh := Emu35SmartSize(w, h, area)
	if ow <= 0 || oh <= 0 {
		return nil, fmt.Errorf("emu3.5: a %d x %d image is too small", w, h)
	}
	if ow != w || oh != h {
		rgb = models.ResizeRGB(rgb, w, h, ow, oh)
	}
	x := make([]float32, 3*oh*ow)
	for i := range oh * ow {
		for c := range 3 {
			x[c*oh*ow+i] = float32(float64(rgb[i*3+c])/127.5 - 1)
		}
	}
	t, err := tensor.New(x, []int{1, 3, oh, ow}, device.CPU())
	if err != nil {
		return nil, err
	}
	codes, gh, gw, err := p.VQ.Encode(t)
	if err != nil {
		return nil, err
	}
	return models.Emu35ImageTokens(codes, gh, gw), nil
}

// Emu35Pixels is decode_image's last step: ((x + 1)·127.5) clamped to
// [0, 255] and truncated to bytes, for x (1, 3, H, W).
func Emu35Pixels(x *tensor.Tensor) (*image.RGBA, error) {
	x, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	H, W := x.Dim(2), x.Dim(3)
	v := tensor.MustSlice[float32](x)
	img := image.NewRGBA(image.Rect(0, 0, W, H))
	px := func(f float32) uint8 {
		f = (f + 1) * 127.5
		return uint8(min(max(f, 0), 255))
	}
	for y := range H {
		for xx := range W {
			i := y*W + xx
			img.SetRGBA(xx, y, color.RGBA{px(v[i]), px(v[H*W+i]), px(v[2*H*W+i]), 255})
		}
	}
	return img, nil
}

// Generate makes the image: the prompt (with the references' token strings
// when given), the model writes <|image start|> and the image token by
// token, and the vision tokenizer decodes it. Generation stops at the
// image's end (the release goes on to its end token; that text is not
// used).
func (p *Emu35) Generate(r Emu35Request) (image.Image, error) {
	var imgs []int64
	area := r.ImageArea
	if area <= 0 {
		area = 1 << 20
	}
	for i, ref := range r.Refs {
		t, err := p.ImageTokens(ref, area)
		if err != nil {
			return nil, fmt.Errorf("emu3.5 reference %d: %w", i+1, err)
		}
		imgs = append(imgs, t...)
	}
	cond, unc := p.prompts(r.Prompt, imgs)
	if r.startImage {
		cond = append(cond, models.Emu35BOI)
	}
	o := models.Emu35Options{Guidance: r.Guidance, Seed: r.Seed, MaxNewTokens: r.MaxNewTokens, StopAtImage: true}
	if o.Guidance == 0 {
		o.Guidance = 5
		if len(r.Refs) > 0 {
			o.Guidance = 3
		}
	}
	gh, gw := 55, 73
	if len(r.Refs) == 0 {
		if r.Width > 0 && r.Height > 0 {
			gh, gw = max(1, (r.Height+8)/16), max(1, (r.Width+8)/16)
		}
		o.Height, o.Width = gh, gw
	}
	total := gh * (gw + 1)
	if r.OnToken != nil {
		o.OnToken = func(done int, _ int64) error { r.OnToken(done, total); return nil }
	}
	toks, err := p.AR.Generate(cond, unc, o)
	if err != nil {
		return nil, err
	}
	codes, h, w, err := models.Emu35Grid(toks)
	if err != nil {
		return nil, err
	}
	x, err := p.VQ.Decode(codes, h, w)
	if err != nil {
		return nil, err
	}
	return Emu35Pixels(x)
}
