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

	"github.com/sushvibez/light/chattemplate"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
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
	// NoConvert, with Storage16, reads the released checkpoints every time
	// instead of the converted snapshot (written on first use, then mapped
	// in place; see ConvertJeveration).
	NoConvert bool
	Progress  func(string)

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

// JeverationTimings: Convert covers finding (or, on first use, writing) the
// converted snapshot.
type JeverationTimings struct{ Convert, GeneratorLoad, Decision, DecoderLoad, Decode time.Duration }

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
	pinned := jevPinned(o)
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
	// snap: the converted snapshot (jeveration_convert.go), "" to parse the
	// released files.
	snap := ""
	if o.Storage16 && !o.NoConvert {
		o.phase("converted snapshot (written on first use)")
		t0 := time.Now()
		if snap, err = convertJeveration(ctx, o, pinned); err != nil {
			if ctx.Err() != nil {
				return res, ctx.Err()
			}
			o.phase(fmt.Sprintf("converted snapshot unavailable (%v); reading the released checkpoints", err))
			snap = ""
		}
		tm.Convert = time.Since(t0)
	}
	cb, cdim, err := loadJeverationCodebook(snap, filepath.Join(o.Tokenizer, "model.safetensors"))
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
		if err = jeverationCodes(ctx, o, snap, prompt, seed, cb, cdim, &res); err != nil {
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
	var w, clip models.JeverationWeights
	if snap != "" {
		for _, p := range []struct {
			dst  *models.JeverationWeights
			name string
		}{{&w, "decoder.safetensors"}, {&clip, "clip_text.safetensors"}} {
			ts, err := jevLoadConverted(snap, p.name)
			if err != nil {
				return res, err
			}
			if *p.dst, err = models.JeverationConverted(ts, nil, o.Device); err != nil {
				return res, err
			}
		}
	} else {
		if w, err = models.LoadJeverationWeights(filepath.Join(o.Weights, "decoder512.pt"), "ema_plain", o.Device, o.Storage16); err != nil {
			return res, err
		}
		if clip, err = loadJeverationCLIP(filepath.Join(o.CLIP, "open_clip_model.safetensors"), o.Device, o.Storage16); err != nil {
			return res, err
		}
	}
	jevPrefetch(nil, w, clip)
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

// loadJeverationCodebook reads TA-TiTok's K×C VQ codebook as F32, from the
// converted snapshot when snap is set.
func loadJeverationCodebook(snap, path string) ([]float32, int, error) {
	var book *tensor.Tensor
	if snap != "" {
		ts, err := jevLoadConverted(snap, "codebook.safetensors")
		if err != nil {
			return nil, 0, err
		}
		if book = ts[jevCodebook]; book == nil {
			return nil, 0, fmt.Errorf("jeveration: converted codebook missing")
		}
	} else {
		file, err := os.Open(path)
		if err != nil {
			return nil, 0, err
		}
		defer file.Close()
		if book, err = safetensors.LoadTensor(file, jevCodebook, device.CPU()); err != nil {
			return nil, 0, err
		}
	}
	if book.Rank() != 2 {
		return nil, 0, fmt.Errorf("jeveration: codebook shape %v", book.Shape())
	}
	book, err := ops.Cast(book, dtype.F32)
	if err != nil {
		return nil, 0, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](book)...), book.Dim(1), nil
}

// jeverationCodes fills res.PromptIDs, Logits, Codes and the generator timings.
func jeverationCodes(ctx context.Context, o JeverationOptions, snap, prompt string, seed uint64, cb []float32, cdim int, res *JeverationResult) error {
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
	// Only the prompt's embedding rows are read: on a device the table stays
	// on the host (mapped) instead of being uploaded.
	lo := models.Qwen35LoadOptions{HostEmbedding: !device.IsCPU(o.Device)}
	load := func() error {
		var e error
		m, e = models.LoadQwen35FromHFWith(o.Backbone, o.Device, dtype.F32, lo)
		return e
	}
	if o.Storage16 {
		err = nn.WithWeightStorage16(dtype.BF16, load)
	} else {
		err = nn.WithDefaultWeightStorage(load)
	}
	if err != nil {
		return err
	}
	// Heads stay F32 under Storage16 too: at F16 they alone account for a
	// 1.8e-2 max |Δ| in the code logits (2.3e-4 at F32).
	var w models.JeverationWeights
	var mu, sd []float32
	stat := func(t *tensor.Tensor) ([]float32, error) {
		if t == nil {
			return nil, fmt.Errorf("jeveration: missing lat_mean / lat_std")
		}
		t, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return nil, err
		}
		return append([]float32(nil), tensor.MustSlice[float32](t)...), nil
	}
	if snap != "" {
		ts, err := jevLoadConverted(snap, "generator.safetensors")
		if err != nil {
			return err
		}
		if mu, err = stat(ts["lat_mean"]); err != nil {
			return err
		}
		if sd, err = stat(ts["lat_std"]); err != nil {
			return err
		}
		delete(ts, "lat_mean")
		delete(ts, "lat_std")
		if w, err = models.JeverationConverted(ts, m, o.Device); err != nil {
			return err
		}
	} else {
		// jeveration.pt is parsed once: {ema: adapters + heads, lat_mean, lat_std}.
		f, err := pth.Open(filepath.Join(o.Weights, "jeveration.pt"), "")
		if err != nil {
			return err
		}
		defer f.Close()
		if err = models.LoadJeverationAdapters(m, f, "ema.", o.Device); err != nil {
			return err
		}
		if w, err = models.JeverationWeightsFrom(f, "ema.", o.Device, false); err != nil {
			return err
		}
		for _, p := range []struct {
			dst  *[]float32
			name string
		}{{&mu, "lat_mean"}, {&sd, "lat_std"}} {
			t, err := f.Get(p.name, device.CPU())
			if err != nil {
				return err
			}
			if *p.dst, err = stat(t); err != nil {
				return err
			}
		}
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
	jevPrefetch(m, w)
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
		if !jevCLIPText(name) {
			continue
		}
		t, err := safetensors.LoadTensor(f, name, device.CPU())
		if err != nil {
			return nil, err
		}
		dt := models.JeverationStorageDType(name, t.Rank(), storage16)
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
		w[jevCLIPName(name)] = t
	}
	return w, nil
}

// jevPrefetch faults in the mapped CPU weights a pass will read (the
// backbone's adapted linears and their LoRA factors, the given weight
// sets), so the pass does not take the page faults itself; see
// storage.Prefetch. The token embedding is left alone: few rows are read.
func jevPrefetch(m *models.Qwen35, ws ...models.JeverationWeights) {
	var ss []*storage.Storage
	add := func(t *tensor.Tensor) {
		if t != nil && t.Device().Kind() == device.KindCPU {
			ss = append(ss, t.Storage())
		}
	}
	if m != nil {
		for _, l := range m.JeverationLinears() {
			add(l.W)
			if l.LoRA != nil {
				add(l.LoRA.AT)
				add(l.LoRA.BT)
			}
		}
	}
	for _, w := range ws {
		for _, t := range w {
			add(t)
		}
	}
	storage.Prefetch(ss)
}
