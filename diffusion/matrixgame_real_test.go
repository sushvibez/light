package diffusion

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// Matrix-Game 4.0 (castle) on real weights against the release's own code
// (scripts/verify/ref_matrixgame_real.py: matrix-game render's quality
// preset streamed through CastleStream.push at BF16, and its DiT at F32
// teacher-forced on that run as the yardstick). Stage by stage:
//   - UMT5 (BF16 weights, as the release runs it) against the release's BF16 caption states;
//   - the Wan2.2 VAE (F32): the sink image's latent, every chunk's streamed
//     control latent from the same low-poly PNGs, and the streamed decode of
//     the release's latents against its frames;
//   - the DiT teacher-forced on every step of every chunk (the release's
//     inputs, control, sink, caption and history): Light F32 against the
//     release's F32, then Light BF16 held to 1.5x the release's own BF16
//     error (mean and max over the calls);
//   - Light's own run (BF16 weights) from the release's noise, chunk by
//     chunk, against the release's F32 run from the same noise (its BF16
//     run drifts away from both within two chunks: the history feeds every
//     later chunk), its decoded frames written to <dir>/light.mp4.
//
// LIGHT_MG4_REF is the reference folder; LIGHT_MG4_CKPT the scene's
// model.safetensors, LIGHT_MG4_BASE the base folder, LIGHT_MG4_FRAMES the
// low-poly PNGs, LIGHT_MG4_SINK the sink image. On CUDA.
func TestMatrixGameRealMatchesRelease(t *testing.T) {
	dir := os.Getenv("LIGHT_MG4_REF")
	if dir == "" {
		t.Skip("LIGHT_MG4_REF not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	base, ck := os.Getenv("LIGHT_MG4_BASE"), os.Getenv("LIGHT_MG4_CKPT")
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Chunks int `json:"chunks"`
		Yard   struct {
			Mean float64 `json:"mean"`
			Max  float64 `json:"max"`
		} `json:"bf16_vs_f32_x0_rel"`
		Secs []float64 `json:"push_seconds"`
		Peak float64   `json:"peak_gib"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	get := func(name string) *tensor.Tensor {
		x, ok := ref[name]
		if !ok {
			t.Fatalf("reference has no %s", name)
		}
		return x
	}
	has := func(name string) bool { _, ok := ref[name]; return ok }
	lat := func(name string) *tensor.Tensor { // [1, 1, C, h, w] as (1, C, 1, h, w), on the device
		x := get(name)
		r, err := x.Reshape(1, x.Dim(2), 1, x.Dim(3), x.Dim(4))
		if err != nil {
			t.Fatal(err)
		}
		if r, err = r.To(dev); err != nil {
			t.Fatal(err)
		}
		return r
	}
	rel := func(a, b *tensor.Tensor) float64 {
		av, bv := mgHost(t, a), mgHost(t, b)
		if len(av) != len(bv) {
			t.Fatalf("%d values, want %d", len(av), len(bv))
		}
		var d, n float64
		for i := range av {
			e := float64(av[i] - bv[i])
			d += e * e
			n += float64(bv[i]) * float64(bv[i])
		}
		return math.Sqrt(d / max(n, 1e-30))
	}
	prompt, err := get("prompt").To(dev)
	if err != nil {
		t.Fatal(err)
	}
	scene := MatrixGameScenes["castle"]
	cfg := MatrixGameDefaults()

	// UMT5 with BF16 weights.
	t0 := time.Now()
	w := &Wan{Dev: dev, encDev: dev}
	if w.Tok, err = tokenizer.Load(filepath.Join(base, "google/umt5-xxl/tokenizer.json")); err != nil {
		t.Fatal(err)
	}
	if err := nn.WithWeightStorage16(dtype.BF16, func() (err error) {
		w.TextEncoder, err = models.LoadT5EncoderWan(filepath.Join(base, "models_t5_umt5-xxl-enc-bf16.pth"), dev, dtype.F32)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	pt := &MatrixGame{Text: w, Scene: scene, Cfg: cfg, Dev: dev}
	text, err := pt.EncodePrompt("")
	if err != nil {
		t.Fatal(err)
	}
	if e := rel(text, get("prompt")); e > 0.05 {
		t.Errorf("UMT5 states: rel L2 %.4f > 0.05", e)
	} else {
		t.Logf("UMT5 states (Light BF16 weights vs release BF16): rel L2 %.4f (%v)", e, time.Since(t0).Round(time.Second))
	}
	pt.FreeText()
	w = nil

	// The VAE at F32.
	vae, err := models.LoadViduS3VAE(filepath.Join(base, "Wan2.2_VAE.pth"), "", dev)
	if err != nil {
		t.Fatal(err)
	}
	pv := &MatrixGame{VAE: vae, Scene: scene, Cfg: cfg, Dev: dev}
	simg, err := loadImageFile(os.Getenv("LIGHT_MG4_SINK"))
	if err != nil {
		t.Fatal(err)
	}
	sink, err := pv.EncodeSink(simg)
	if err != nil {
		t.Fatal(err)
	}
	if e := rel(sink, lat("sink")); e > 0.03 {
		t.Errorf("sink latent: rel L2 %.4f > 0.03", e)
	} else {
		t.Logf("sink latent (Light F32 vs release BF16): rel L2 %.4f", e)
	}
	pngs, err := filepath.Glob(filepath.Join(os.Getenv("LIGHT_MG4_FRAMES"), "*.png"))
	if err != nil || len(pngs) != 1+4*(meta.Chunks-1) {
		t.Fatalf("%d low-poly frames for %d chunks (%v)", len(pngs), meta.Chunks, err)
	}
	sort.Strings(pngs)
	frames := make([]image.Image, len(pngs))
	for i, p := range pngs {
		if frames[i], err = loadImageFile(p); err != nil {
			t.Fatal(err)
		}
	}
	enc := vae.NewEncodeSession()
	worstC := 0.0
	for i, k := 0, 0; i < meta.Chunks; i++ {
		n := 4
		if i == 0 {
			n = 1
		}
		x, err := MatrixGamePixels(frames[k:k+n], cfg.Width, cfg.Height, false)
		if err != nil {
			t.Fatal(err)
		}
		if x, err = x.To(dev); err != nil {
			t.Fatal(err)
		}
		mu, err := enc.Encode(x)
		if err != nil {
			t.Fatal(err)
		}
		c, err := vae.NormalizeLatents(mu)
		if err != nil {
			t.Fatal(err)
		}
		worstC = max(worstC, rel(c, lat(fmt.Sprintf("c%d.control", i))))
		k += n
	}
	if worstC > 0.03 {
		t.Errorf("control latents: worst rel L2 %.4f > 0.03", worstC)
	} else {
		t.Logf("control latents, %d chunks streamed (Light F32 vs release BF16): worst rel L2 %.4f", meta.Chunks, worstC)
	}
	psnr := func(a *tensor.Tensor, want *tensor.Tensor) float64 { // a (1, 3, F, H, W) in [0, 1], want (F, H, W, 3) uint8
		av := mgHost(t, a)
		wv := tensor.MustSlice[uint8](want)
		F, H, W := want.Dim(0), want.Dim(1), want.Dim(2)
		var se float64
		for f := range F {
			for y := range H {
				for x := range W {
					for c := range 3 {
						g := math.Round(255 * math.Max(0, math.Min(1, float64(av[((c*F+f)*H+y)*W+x]))))
						d := g - float64(wv[((f*H+y)*W+x)*3+c])
						se += d * d
					}
				}
			}
		}
		return 10 * math.Log10(255*255/max(se/float64(F*H*W*3), 1e-12))
	}
	decodeChunks := func(dec *models.WanDecodeSession, z *tensor.Tensor) *tensor.Tensor {
		d, err := vae.DenormalizeLatents(z)
		if err != nil {
			t.Fatal(err)
		}
		o, err := dec.Decode(d)
		if err != nil {
			t.Fatal(err)
		}
		if o, err = ops.Affine(o, 0.5, 0.5); err != nil {
			t.Fatal(err)
		}
		return o
	}
	dec := vae.NewDecodeSession()
	for i := range meta.Chunks {
		o := decodeChunks(dec, lat(fmt.Sprintf("c%d.pred", i)))
		if name := fmt.Sprintf("c%d.rgb", i); has(name) {
			if p := psnr(o, get(name)); p < 30 {
				t.Errorf("decode of chunk %d: PSNR %.1f dB < 30", i, p)
			} else {
				t.Logf("decode of the release's chunk %d latent (Light F32 vs release BF16): PSNR %.1f dB", i, p)
			}
		}
	}

	// The DiT teacher-forced on every step.
	tf := func(storage16 bool) (errs []float64) {
		mcfg := MatrixGameWanConfig()
		load := func() (*models.WanTransformer, error) {
			return models.LoadWanTransformerOpts(ck, dev, models.WanTransformerLoadOptions{Config: &mcfg})
		}
		var tr *models.WanTransformer
		var err error
		if storage16 {
			err = nn.WithWeightStorage16(dtype.BF16, func() (err error) { tr, err = load(); return err })
		} else {
			tr, err = load()
		}
		if err != nil {
			t.Fatal(err)
		}
		p := &MatrixGame{Transformer: tr, Scene: scene, Cfg: cfg, Dev: dev}
		s, err := p.Start(prompt, lat("sink"))
		if err != nil {
			t.Fatal(err)
		}
		s.StepInput = func(chunk, step int) *tensor.Tensor { return lat(fmt.Sprintf("c%d.s%d.x", chunk, step)) }
		s.TeacherForce = func(chunk int) *tensor.Tensor { return lat(fmt.Sprintf("c%d.pred", chunk)) }
		s.StepHook = func(chunk, step int, ts float32, x, x0 *tensor.Tensor) {
			if want := tensor.MustSlice[float32](get(fmt.Sprintf("c%d.s%d.t", chunk, step)))[0]; math.Abs(float64(ts-want)) > 0.01 {
				t.Errorf("chunk %d step %d: timestep %v, want %v", chunk, step, ts, want)
			}
			errs = append(errs, rel(x0, lat(fmt.Sprintf("f32.c%d.s%d.x0", chunk, step))))
		}
		for i := range meta.Chunks {
			if _, err := s.Step(lat(fmt.Sprintf("c%d.control", i))); err != nil {
				t.Fatal(err)
			}
		}
		if storage16 {
			freeRun(t, p, meta.Chunks, ref, prompt, lat, rel, psnr, decodeChunks, vae, dir)
		}
		p.Transformer = nil
		tr = nil
		releaseMemory()
		return errs
	}
	stat := func(e []float64) (mean, mx float64) {
		for _, v := range e {
			mean += v
			mx = max(mx, v)
		}
		return mean / float64(len(e)), mx
	}
	m32, x32 := stat(tf(false))
	t.Logf("DiT x0 teacher-forced, %d chunks: Light F32 vs release F32 rel L2 mean %.5f max %.5f", meta.Chunks, m32, x32)
	if x32 > 0.01 {
		t.Errorf("Light F32 DiT: max rel L2 %.5f > 0.01", x32)
	}
	m16, x16 := stat(tf(true))
	t.Logf("DiT x0 teacher-forced: Light BF16 vs release F32 rel L2 mean %.4f max %.4f; release BF16 vs F32 mean %.4f max %.4f",
		m16, x16, meta.Yard.Mean, meta.Yard.Max)
	if m16 > 1.5*meta.Yard.Mean || x16 > 1.5*meta.Yard.Max {
		t.Errorf("Light BF16 DiT error above 1.5x the release's BF16 error")
	}
	if len(meta.Secs) > 1 {
		var s float64
		for _, v := range meta.Secs[1:] {
			s += v
		}
		s /= float64(len(meta.Secs) - 1)
		t.Logf("release: %.3f s a chunk after the first (%.1f fps), peak %.1f GiB", s, 4/s, meta.Peak)
	}
}

// freeRun is Light's own stream (BF16 weights) from the release's noise:
// each chunk's latent against the release's F32 run (and, for the record,
// its BF16 run), and the clip written to <dir>/light.mp4.
func freeRun(t *testing.T, p *MatrixGame, chunks int, ref map[string]*tensor.Tensor, prompt *tensor.Tensor, lat func(string) *tensor.Tensor,
	rel func(a, b *tensor.Tensor) float64, psnr func(a, want *tensor.Tensor) float64,
	decode func(*models.WanDecodeSession, *tensor.Tensor) *tensor.Tensor, vae *models.WanVAE, dir string) {
	var queue []*tensor.Tensor
	for i := range chunks {
		queue = append(queue, lat(fmt.Sprintf("c%d.noise", i)))
		for k := 0; ; k++ {
			name := fmt.Sprintf("c%d.renoise%d", i, k)
			if _, ok := ref[name]; !ok {
				break
			}
			queue = append(queue, lat(name))
		}
	}
	p.Noise = func(shape []int) (*tensor.Tensor, error) {
		if len(queue) == 0 {
			return nil, fmt.Errorf("out of reference noise")
		}
		n := queue[0]
		queue = queue[1:]
		return n, nil
	}
	s, err := p.Start(prompt, lat("sink"))
	if err != nil {
		t.Fatal(err)
	}
	dec := vae.NewDecodeSession()
	var sum, worst, sum16 float64
	var curve []string
	var dit time.Duration
	var clip []*tensor.Tensor
	for i := range chunks {
		t0 := time.Now()
		pred, err := s.Step(lat(fmt.Sprintf("c%d.control", i)))
		if err != nil {
			t.Fatal(err)
		}
		e := rel(pred, lat(fmt.Sprintf("f32free.c%d.pred", i))) // reads back: waits for the device
		if i > 0 {
			dit += time.Since(t0)
		}
		sum += e
		worst = max(worst, e)
		e16 := rel(pred, lat(fmt.Sprintf("c%d.pred", i)))
		sum16 += e16
		curve = append(curve, fmt.Sprintf("%.4f", e))
		o := decode(dec, pred)
		clip = append(clip, o)
		if want, ok := ref[fmt.Sprintf("c%d.rgb", i)]; ok {
			t.Logf("free run chunk %d: latent rel L2 %.4f against the release's F32 run; %.4f and frames PSNR %.1f dB against its BF16 run",
				i, e, e16, psnr(o, want))
		}
	}
	if len(queue) != 0 {
		t.Errorf("%d reference draws left over", len(queue))
	}
	mean := sum / float64(chunks)
	t.Logf("free run, %d chunks from the same noise: latent rel L2 against the release's F32 run mean %.5f, worst %.5f; "+
		"against its BF16 run mean %.4f (the release's own F32 run is as far from it); DiT %.0f ms a chunk",
		chunks, mean, worst, sum16/float64(chunks), float64(dit.Milliseconds())/float64(max(1, chunks-1)))
	t.Logf("free run against the release's F32 run, chunk by chunk: %s", strings.Join(curve, " "))
	if worst > 0.01 {
		t.Errorf("free run: worst latent rel L2 %.5f against the release's F32 run > 0.01", worst)
	}
	all, err := ops.Concat(clip, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := SaveWanVideo(filepath.Join(dir, "light.mp4"), all, 24); err != nil {
		t.Log("no video:", err)
	}
}
