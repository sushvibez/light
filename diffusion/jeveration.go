package diffusion

import (
	"context"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"light/chattemplate"
	"light/device"
	"light/dtype"
	"light/models"
	"light/nn"
	"light/ops"
	"light/pth"
	"light/safetensors"
	"light/tensor"
	"light/tokenizer"
)

// JeverationImageSize is upstream config.IMAGE_SIZE: the decoder's output
// side, overriding TA-TiTok's 256 px crop_size.
const JeverationImageSize = 512

// JeverationOptions optionally overrides local copies of the pinned models.
// Empty folders resolve through the shared Hugging Face cache.
// Generation loads the backbone and pixel decoder sequentially. A call is
// batch-one text-to-image; image-to-image and dense prediction are not exposed.
type JeverationOptions struct {
	Weights, Backbone, Tokenizer, CLIP string
	CLIPTokenizer                      string // separate vocabulary snapshot; empty resolves automatically
	Device                             device.Device
	Storage16                          bool
	Progress                           func(string)

	// Parity hooks (Go seeds cannot reproduce torch's random stream).
	// State, the standardised N×C random state, with T, its masked share,
	// replaces the seeded draw. Codes (N codebook ids) skip the generator
	// entirely and go straight to the pixel decoder.
	State []float32
	T     float32
	Codes []int
}

func (o JeverationOptions) phase(s string) {
	if o.Progress != nil {
		o.Progress(s)
	}
}

type JeverationTimings struct{ GeneratorLoad, Decision, DecoderLoad, Decode time.Duration }

// JeverationResult is one generation plus its intermediate decisions.
type JeverationResult struct {
	Image        Image
	PromptIDs    []int64   // backbone chat-format prompt; nil when Codes were injected
	CLIPIDs      []int64   // OpenCLIP tokens read by the decoder's text tower
	Codes        []int     // the sampled (or injected) codes
	Logits       []float32 // N×K code logits; nil when Codes were injected
	TextGuidance []float32 // CLIP token states read by the decoder (77×768)
	Timings      JeverationTimings
}

// GenerateJeveration runs native Go inference. Matmuls dispatch to the CPU
// SIMD or WebGPU backend; no Python runtime is required.
func GenerateJeveration(ctx context.Context, o JeverationOptions, prompt string, seed uint64) (JeverationResult, error) {
	var res JeverationResult
	tm := &res.Timings
	if o.Device == nil {
		return res, fmt.Errorf("jeveration: device required")
	}
	o.phase("resolve model assets (Hugging Face cache)")
	var err error
	if o, err = ResolveJeverationAssets(ctx, o); err != nil {
		return res, err
	}
	need := []string{filepath.Join(o.Weights, "decoder512.pt"), filepath.Join(o.Tokenizer, "model.safetensors"), filepath.Join(o.Tokenizer, "config.json"), filepath.Join(o.CLIP, "open_clip_model.safetensors"), filepath.Join(o.CLIPTokenizer, "vocab.json"), filepath.Join(o.CLIPTokenizer, "merges.txt")}
	if o.Codes == nil {
		need = append(need, filepath.Join(o.Weights, "jeveration.pt"), filepath.Join(o.Backbone, "config.json"), filepath.Join(o.Backbone, "tokenizer.json"))
	}
	for _, p := range need {
		if st, e := os.Stat(p); e != nil || st.IsDir() {
			return res, fmt.Errorf("jeveration: required local file unavailable: %s", p)
		}
	}
	if err := ctx.Err(); err != nil {
		return res, err
	}
	cb, cdim, err := loadJeverationCodebook(filepath.Join(o.Tokenizer, "model.safetensors"))
	if err != nil {
		return res, err
	}
	if o.Codes != nil {
		for _, id := range o.Codes {
			if id < 0 || (id+1)*cdim > len(cb) {
				return res, fmt.Errorf("jeveration: injected code %d out of range", id)
			}
		}
		res.Codes = append([]int(nil), o.Codes...)
	} else {
		o.phase("load generator")
		if err = jeverationCodes(ctx, o, prompt, seed, cb, cdim, &res); err != nil {
			return res, err
		}
		runtime.GC()
		if err = ctx.Err(); err != nil {
			return res, err
		}
	}
	raw, err := os.ReadFile(filepath.Join(o.Tokenizer, "config.json"))
	if err != nil {
		return res, err
	}
	dcfg, err := models.ParseTiTokDecoderConfig(raw, JeverationImageSize)
	if err != nil {
		return res, err
	}
	o.phase("load image decoder and CLIP")
	t0 := time.Now()
	w, err := models.LoadJeverationWeights(filepath.Join(o.Weights, "decoder512.pt"), "ema_plain", o.Device, o.Storage16)
	if err != nil {
		return res, err
	}
	clip, err := loadJeverationCLIP(filepath.Join(o.CLIP, "open_clip_model.safetensors"), o.Device, o.Storage16)
	if err != nil {
		return res, err
	}
	tm.DecoderLoad = time.Since(t0)
	// OpenCLIP pads with token zero, rather than EOS as in SD 1.5.
	vf, err := os.Open(filepath.Join(o.CLIPTokenizer, "vocab.json"))
	if err != nil {
		return res, err
	}
	defer vf.Close()
	mf, err := os.Open(filepath.Join(o.CLIPTokenizer, "merges.txt"))
	if err != nil {
		return res, err
	}
	defer mf.Close()
	tok, err := tokenizer.LoadCLIPTokenizer(vf, mf)
	if err != nil {
		return res, err
	}
	ids := tok.EncodeOpenCLIP(prompt)
	res.CLIPIDs = ids
	if err = ctx.Err(); err != nil {
		return res, err
	}
	o.phase("encode CLIP text and decode pixels")
	t0 = time.Now()
	text, err := models.JeverationCLIP(clip, ids, o.Device)
	if err != nil {
		return res, err
	}
	clip = nil
	runtime.GC()
	host, err := text.To(device.CPU())
	if err != nil {
		return res, err
	}
	res.TextGuidance = append([]float32(nil), tensor.MustSlice[float32](host)...)
	z := make([]float32, len(res.Codes)*cdim)
	for i, id := range res.Codes {
		copy(z[i*cdim:], cb[id*cdim:(id+1)*cdim])
	}
	zt, err := tensor.New(z, []int{1, len(res.Codes), cdim}, o.Device)
	if err != nil {
		return res, err
	}
	px, err := models.JeverationDecoder(w, zt, text, dcfg)
	if err != nil {
		return res, err
	}
	px, err = px.To(device.CPU())
	if err != nil {
		return res, err
	}
	tm.Decode = time.Since(t0)
	res.Image = Image{Pixels: px}
	return res, nil
}

// loadJeverationCodebook reads TA-TiTok's K×C VQ codebook as F32.
func loadJeverationCodebook(path string) ([]float32, int, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer file.Close()
	book, err := safetensors.LoadTensor(file, "quantize.embedding.weight", device.CPU())
	if err != nil {
		return nil, 0, err
	}
	if book.Rank() != 2 {
		return nil, 0, fmt.Errorf("jeveration: codebook shape %v", book.Shape())
	}
	if book, err = ops.Cast(book, dtype.F32); err != nil {
		return nil, 0, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](book)...), book.Dim(1), nil
}

// jeverationCodes fills res.PromptIDs, Logits, Codes and the generator timings.
func jeverationCodes(ctx context.Context, o JeverationOptions, prompt string, seed uint64, cb []float32, cdim int, res *JeverationResult) error {
	tm := &res.Timings
	t0 := time.Now()
	tok, err := tokenizer.Load(filepath.Join(o.Backbone, "tokenizer.json"))
	if err != nil {
		return err
	}
	tpl, err := chattemplate.LoadDir(o.Backbone)
	if err != nil {
		return err
	}
	const marker = "\x00PROMPT\x00"
	rendered, err := tpl.Render([]chattemplate.Message{{Role: "user", Content: "Generate an image: " + marker}}, chattemplate.Options{AddGenerationPrompt: true, Vars: map[string]any{"enable_thinking": false}})
	if err != nil {
		return err
	}
	parts := strings.Split(rendered, marker)
	if len(parts) != 2 {
		return fmt.Errorf("jeveration: template did not preserve prompt marker")
	}
	pp := tok.Encode(prompt)
	if len(pp) > 128 {
		pp = pp[:128]
	}
	raw := append(tok.Encode(parts[0]), pp...)
	raw = append(raw, tok.Encode(parts[1])...)
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	res.PromptIDs = ids
	var m *models.Qwen35
	load := func() error { var e error; m, e = models.LoadQwen35FromHF(o.Backbone, o.Device, dtype.F32); return e }
	if o.Storage16 {
		err = nn.WithWeightStorage16(dtype.F16, load)
	} else {
		err = nn.WithDefaultWeightStorage(load)
	}
	if err != nil {
		return err
	}
	// jeveration.pt is parsed once: {ema: adapters + heads, lat_mean, lat_std}.
	f, err := pth.Open(filepath.Join(o.Weights, "jeveration.pt"), "")
	if err != nil {
		return err
	}
	defer f.Close()
	if err = models.LoadJeverationAdapters(m, f, "ema.", o.Device); err != nil {
		return err
	}
	w, err := models.JeverationWeightsFrom(f, "ema.", o.Device, o.Storage16)
	if err != nil {
		return err
	}
	stat := func(n string) ([]float32, error) {
		t, err := f.Get(n, device.CPU())
		if err != nil {
			return nil, err
		}
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
		return tensor.MustSlice[float32](t), nil
	}
	mu, err := stat("lat_mean")
	if err != nil {
		return err
	}
	sd, err := stat("lat_std")
	if err != nil {
		return err
	}
	if len(mu) != cdim || len(sd) != cdim {
		return fmt.Errorf("jeveration: latent statistics have %d/%d entries, codebook width %d", len(mu), len(sd), cdim)
	}
	if w["mask_emb"] == nil || w["z_pos"] == nil {
		return fmt.Errorf("jeveration: missing mask_emb / z_pos")
	}
	n := w["z_pos"].Dim(0)
	state, t := o.State, o.T
	if state == nil {
		// Upstream set_codebook: half-rounded codebook, standardised.
		standard := make([]float32, len(cb))
		for i, v := range cb {
			if sd[i%cdim] <= 0 {
				return fmt.Errorf("jeveration: invalid latent std")
			}
			standard[i] = (dtype.HalfFromF32(v).ToF32() - mu[i%cdim]) / sd[i%cdim]
		}
		mask, err := w["mask_emb"].To(device.CPU())
		if err != nil {
			return err
		}
		if state, t, err = models.JeverationRandomState(standard, tensor.MustSlice[float32](mask), n, cdim, seed); err != nil {
			return err
		}
	} else if len(state) != n*cdim {
		return fmt.Errorf("jeveration: injected state has %d values, want %dx%d", len(state), n, cdim)
	}
	tm.GeneratorLoad = time.Since(t0)
	if err = ctx.Err(); err != nil {
		return err
	}
	o.phase("generate image codes")
	t0 = time.Now()
	logits, err := models.JeverationDecide(m, w, ids, state, t)
	if err != nil {
		return err
	}
	host, err := logits.To(device.CPU())
	if err != nil {
		return err
	}
	values := append([]float32(nil), tensor.MustSlice[float32](host)...)
	k := len(cb) / cdim
	if len(values) != n*k {
		return fmt.Errorf("jeveration: unexpected logits shape %v", host.Shape())
	}
	codes := make([]int, n)
	rng := rand.New(rand.NewPCG(seed^12345, seed))
	for i := range codes {
		codes[i] = models.SampleLogits(values[i*k:(i+1)*k], models.SampleOpts{Temperature: 1, Rng: rng})
	}
	tm.Decision = time.Since(t0)
	res.Codes, res.Logits = codes, values
	return nil
}

func loadJeverationCLIP(path string, dev device.Device, storage16 bool) (models.JeverationWeights, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	header, _, err := safetensors.Header(f)
	if err != nil {
		return nil, err
	}
	w := models.JeverationWeights{}
	for name := range header {
		if strings.HasPrefix(name, "visual.") || name == "text_projection" || name == "logit_scale" || name == "logit_bias" {
			continue
		}
		t, err := safetensors.LoadTensor(f, name, device.CPU())
		if err != nil {
			return nil, err
		}
		dt := dtype.F32
		if storage16 && t.Rank() == 2 && strings.HasSuffix(name, "weight") {
			dt = dtype.F16
		}
		if t.DType() != dt {
			t, err = ops.Cast(t, dt)
			if err != nil {
				return nil, err
			}
		}
		t, err = t.To(dev)
		if err != nil {
			return nil, err
		}
		name = strings.ReplaceAll(name, ".in_proj_weight", ".in_proj.weight")
		name = strings.ReplaceAll(name, ".in_proj_bias", ".in_proj.bias")
		w[name] = t
	}
	return w, nil
}
