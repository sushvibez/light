package diffusion

import (
	"encoding/json"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

var cogTiny = testfix.Path("../models/testdata/cogvideox-tiny")

type cogCase struct {
	Steps     int                `json:"steps"`
	Guidance  float64            `json:"guidance"`
	Timesteps []int              `json:"timesteps"`
	Draws     int                `json:"draws"`
	Sched     CogVideoXScheduler `json:"scheduler"`
	Prompt    string             `json:"prompt"`
	PromptIDs []int64            `json:"prompt_ids"`
	LongIDs   []int64            `json:"long_ids"`
}

func readCogCase(t *testing.T) cogCase {
	t.Helper()
	raw, err := os.ReadFile(cogTiny + "/case.json")
	if err != nil {
		t.Fatal(err)
	}
	var c cogCase
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	return c
}

func cogTinyNpy(t *testing.T, name string) *tensor.Tensor {
	t.Helper()
	x, err := npy.ReadFile(cogTiny+"/"+name+".npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func cogRel(t *testing.T, what string, got, want *tensor.Tensor) {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: shape %v, want %v", what, got.Shape(), want.Shape())
	}
	g, w := tensor.MustSlice[float32](got), tensor.MustSlice[float32](want)
	var num, den float64
	for i := range w {
		d := float64(g[i] - w[i])
		num += d * d
		den += float64(w[i]) * float64(w[i])
	}
	rel := math.Sqrt(num / den)
	t.Logf("%s: relative L2 %.2e", what, rel)
	if rel > 1e-5 {
		t.Fatalf("%s off by %.2e", what, rel)
	}
}

// TestCogVideoXDenoiseTinyMatchesDiffusers runs CogVideoXPipeline's loop
// (output_type="latent") for three steps with guidance 6 against diffusers
// (scripts/verify/ref_cogvideox.py): CogVideoXDDIMScheduler with and without
// use_dynamic_cfg, and CogVideoXDPMScheduler with it, fed the noise draws
// its stochastic steps made.
func TestCogVideoXDenoiseTinyMatchesDiffusers(t *testing.T) {
	c := readCogCase(t)
	if got := c.Sched.Timesteps(c.Steps); len(got) != len(c.Timesteps) || got[0] != c.Timesteps[0] || got[len(got)-1] != c.Timesteps[len(c.Timesteps)-1] {
		t.Fatalf("timesteps %v, want %v", got, c.Timesteps)
	}
	tr, err := models.LoadCogVideoXTransformer(cogTiny+"/transformer", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	draws := cogTinyNpy(t, "dpm_noise") // (n, 1, F, C, h, w)
	if draws.Dim(0) != c.Draws {
		t.Fatalf("%d noise draws, case.json says %d", draws.Dim(0), c.Draws)
	}
	for _, k := range []struct {
		name         string
		dpm, dynamic bool
	}{{"ddim", false, true}, {"ddim_static", false, false}, {"dpm", true, true}} {
		used := 0
		noise := func() (*tensor.Tensor, error) {
			d, err := draws.Narrow(0, used, 1)
			if err != nil {
				return nil, err
			}
			used++
			if d, err = d.Contiguous(); err != nil {
				return nil, err
			}
			return d.Reshape(draws.Shape().Dims()[1:]...)
		}
		got, err := CogVideoXDenoise(tr, cogTinyNpy(t, "noise"), cogTinyNpy(t, "pos"), cogTinyNpy(t, "neg"),
			CogVideoXDenoiseOptions{Sched: c.Sched, Steps: c.Steps, Guidance: c.Guidance, Dynamic: k.dynamic, DPM: k.dpm, Noise: noise})
		if err != nil {
			t.Fatal(err)
		}
		if k.dpm && used != c.Draws {
			t.Fatalf("dpm drew %d noises, diffusers %d", used, c.Draws)
		}
		cogRel(t, k.name+" latents", got, cogTinyNpy(t, k.name))
	}
}

// TestCogVideoXSchedule checks the release's schedule: 50 trailing
// timesteps 999, 979, ..., 19 and the zero terminal SNR.
func TestCogVideoXSchedule(t *testing.T) {
	s := DefaultCogVideoXScheduler()
	ts := s.Timesteps(50)
	if len(ts) != 50 || ts[0] != 999 || ts[1] != 979 || ts[49] != 19 {
		t.Fatalf("timesteps %v", ts)
	}
	ac := s.AlphasCumprod()
	if ac[999] != 0 || math.Abs(ac[0]-(1-0.00085)) > 1e-12 {
		t.Fatalf("alphas_cumprod[0] %v, [999] %v", ac[0], ac[999])
	}
	if g := CogVideoXGuidance(6, 999, 50, false); g != 6 {
		t.Fatalf("static guidance %v", g)
	}
}

// TestCogVideoXPromptIDs checks the T5 ids against sentencepiece with the
// release's spiece.model (from the HF cache): </s>, padding to 226, and the
// truncation that keeps </s>.
func TestCogVideoXPromptIDs(t *testing.T) {
	c := readCogCase(t)
	if c.PromptIDs == nil {
		t.Skip("case.json was written without the tokenizer")
	}
	path, err := hub.Download("zai-org/CogVideoX-5b", "main", "tokenizer/spiece.model")
	if err != nil {
		t.Skip("zai-org/CogVideoX-5b's spiece.model not in the HF cache")
	}
	tok, err := tokenizer.LoadSentencePieceModel(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []struct {
		text string
		want []int64
	}{{c.Prompt, c.PromptIDs}, {func() string {
		s := ""
		for range 20 {
			s += c.Prompt
		}
		return s
	}(), c.LongIDs}} {
		got := CogVideoXPromptIDs(tok, k.text, CogVideoXMaxText)
		if len(got) != len(k.want) {
			t.Fatalf("%d ids, want %d", len(got), len(k.want))
		}
		for i := range got {
			if got[i] != k.want[i] {
				t.Fatalf("id %d: %d, want %d", i, got[i], k.want[i])
			}
		}
	}
}

// TestCogVideoXGenerateTiny runs Generate but T5 on the tiny transformer
// and VAE from the reference's noise: the latents match the pipeline's
// (DDIM, dynamic CFG on by default) and the clip has 1 + 4(F − 1) frames
// of 8x the latent size in [0, 1].
func TestCogVideoXGenerateTiny(t *testing.T) {
	c := readCogCase(t)
	tr, err := models.LoadCogVideoXTransformer(cogTiny+"/transformer", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	vae, err := models.LoadCogVideoXVAE(cogTiny+"/vae", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	p := &CogVideoX{Dev: device.CPU(), VAE: vae, Transformer: tr, Sched: c.Sched, SchedClass: "CogVideoXDDIMScheduler"}
	noise := cogTinyNpy(t, "noise") // (1, F, C, h, w)
	F, h, w := noise.Dim(1), noise.Dim(3), noise.Dim(4)
	frames, W, H := 1+4*(F-1), 8*w, 8*h
	r, err := p.Generate(CogVideoXOptions{Width: W, Height: H, Frames: frames, Steps: c.Steps, Guidance: c.Guidance,
		Latents: noise, PromptStates: cogTinyNpy(t, "pos"), NegativeStates: cogTinyNpy(t, "neg")})
	if err != nil {
		t.Fatal(err)
	}
	cogRel(t, "Generate latents", r.Latents, cogTinyNpy(t, "ddim"))
	if s := r.Video.Shape().Dims(); len(s) != 5 || s[1] != 3 || s[2] != frames || s[3] != H || s[4] != W {
		t.Fatalf("video %v, want (1, 3, %d, %d, %d)", s, frames, H, W)
	}
	for _, v := range tensor.MustSlice[float32](r.Video) {
		if v < 0 || v > 1 || math.IsNaN(float64(v)) {
			t.Fatalf("pixel %v outside [0, 1]", v)
		}
	}
	if r.FPS != 8 {
		t.Fatalf("fps %v", r.FPS)
	}
}

// TestCogVideoXGenerateTinyImageToVideo runs Generate but T5 as
// CogVideoXImageToVideoPipeline (scripts/verify/ref_cogvideox_i2v.py) on a
// tiny I2V transformer and the tiny VAE: the first frame from a PNG, the
// VAE encoder's posterior sample with the pipeline's noise draw, times
// scaling_factor and zero-padded to the latent frames, concatenated on
// the channels over three guided DDIM steps.
func TestCogVideoXGenerateTinyImageToVideo(t *testing.T) {
	dir := testfix.Path("../models/testdata/cogvideox-i2v-tiny")
	ld := func(name string) *tensor.Tensor {
		t.Helper()
		x, err := npy.ReadFile(dir+"/"+name+".npy", device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	c := readCogCase(t)
	tr, err := models.LoadCogVideoXTransformer(dir+"/i2v", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	vae, err := models.LoadCogVideoXVAE(cogTiny+"/vae", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(dir + "/image.png")
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	p := &CogVideoX{Dir: filepath.Dir(cogTiny + "/vae"), Dev: device.CPU(), VAE: vae, Transformer: tr, Sched: c.Sched,
		SchedClass: "CogVideoXDDIMScheduler", I2V: true}
	noise := ld("noise")
	F, h, w := noise.Dim(1), noise.Dim(3), noise.Dim(4)
	r, err := p.Generate(CogVideoXOptions{Width: 8 * w, Height: 8 * h, Frames: 1 + 4*(F-1), Steps: 3, Guidance: 6,
		Latents: noise, PromptStates: ld("pos"), NegativeStates: ld("neg"), Image: img, ImageNoise: ld("image_eps")})
	if err != nil {
		t.Fatal(err)
	}
	cogRel(t, "image latents", r.ImageLatents, ld("image_latents"))
	cogRel(t, "Generate latents", r.Latents, ld("i2v_ddim"))
}

// TestCogVideoX15GenerateTiny runs Generate but T5 as CogVideoX 1.5's
// pipelines (scripts/verify/ref_cogvideox15.py) on tiny transformers with
// temporal patches of 2: 9 frames are 3 latent frames padded at the front
// to 4, three guided DDIM steps, the padding frame dropped before the
// decode; and as CogVideoXImageToVideoPipeline with the ofs embedding and
// the VAE's invert_scale_latents.
func TestCogVideoX15GenerateTiny(t *testing.T) {
	dir := testfix.Path("../models/testdata/cogvideox15-tiny")
	ld := func(name string) *tensor.Tensor {
		t.Helper()
		x, err := npy.ReadFile(dir+"/"+name+".npy", device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	raw, err := os.ReadFile(dir + "/case.json")
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Frames, Steps, Width, Height int
		Guidance                     float64
		Sched                        CogVideoXScheduler `json:"scheduler"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	vae, err := models.LoadCogVideoXVAE(dir+"/vae", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	o := CogVideoXOptions{Width: c.Width, Height: c.Height, Frames: c.Frames, Steps: c.Steps, Guidance: c.Guidance,
		Latents: ld("noise"), PromptStates: ld("pos"), NegativeStates: ld("neg")}

	tr, err := models.LoadCogVideoXTransformer(dir+"/t2v", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	p := &CogVideoX{Dir: dir, Dev: device.CPU(), VAE: vae, Transformer: tr, Sched: c.Sched, SchedClass: "CogVideoXDDIMScheduler"}
	r, err := p.Generate(o)
	if err != nil {
		t.Fatal(err)
	}
	cogRel(t, "t2v latents", r.Latents, ld("t2v_ddim"))
	cogRel(t, "t2v video", r.Video, ld("t2v_video"))
	if r.FPS != 16 {
		t.Fatalf("fps %v", r.FPS)
	}

	if tr, err = models.LoadCogVideoXTransformer(dir+"/i2v", device.CPU()); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(dir + "/image.png")
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	p = &CogVideoX{Dir: dir, Dev: device.CPU(), VAE: vae, Transformer: tr, Sched: c.Sched, SchedClass: "CogVideoXDDIMScheduler", I2V: true}
	o.Image, o.ImageNoise = img, ld("image_eps")
	if r, err = p.Generate(o); err != nil {
		t.Fatal(err)
	}
	cogRel(t, "i2v image latents", r.ImageLatents, ld("image_latents"))
	cogRel(t, "i2v latents", r.Latents, ld("i2v_ddim"))
}
