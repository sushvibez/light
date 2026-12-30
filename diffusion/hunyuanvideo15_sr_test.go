package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestHunyuanVideo15SRTinyMatchesRelease runs the super-resolution loop of
// scripts/verify/ref_hunyuanvideo15_sr_tiny.py (the release's SR pipeline on
// tiny random pieces, given noise) for text to video and image to video,
// and the low- to high-resolution bucket map.
func TestHunyuanVideo15SRTinyMatchesRelease(t *testing.T) {
	const dir, mdir = "testdata/hunyuanvideo15-sr-tiny", "../models/testdata/hunyuanvideo15-sr-tiny"
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Steps   int
		Shift   float64
		T, H, W int
		LH      int `json:"h"`
		LW      int `json:"w"`
		Buckets []struct {
			LR   [2]int `json:"lr"`
			Size int    `json:"size"`
			HR   [2]int `json:"hr"`
		}
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	for _, b := range meta.Buckets {
		if w, h := HunyuanVideo15SRSize(b.LR[0], b.LR[1], b.Size); w != b.HR[0] || h != b.HR[1] {
			t.Errorf("SR size of %v at %d: %dx%d, want %v", b.LR, b.Size, w, h, b.HR)
		}
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f := func(n string) []float32 { return tensor.MustSlice[float32](ref[n]) }
	cmp := func(t *testing.T, what string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
		}
		worst, scale := 0.0, 0.0
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
			scale = math.Max(scale, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max |diff| %.3g (max |ref| %.3g)", what, worst, scale)
		if worst > tol*math.Max(1, scale) {
			t.Errorf("%s differs by %.3g", what, worst)
		}
	}
	cfg, err := models.ReadHunyuanVideo15Config(mdir + "/transformer")
	if err != nil {
		t.Fatal(err)
	}
	sr := &HunyuanVideo15SR{Version: "720p_sr_distilled", TransformerDir: mdir + "/transformer", UpsamplerDir: mdir + "/up720",
		Cfg: cfg, BaseSize: 640, Size: 960, Steps: meta.Steps, Shift: meta.Shift}
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	}
	for _, dev := range devs {
		on := func(name string) *tensor.Tensor {
			y, err := ref[name].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			return y
		}
		p := &HunyuanVideo15{Dev: dev, encDev: dev}
		e := &HunyuanVideo15Embeds{Text: on("text"), Text2: on("text2")}
		for _, c := range []string{"t2v", "i2v"} {
			o := HunyuanVideo15SROptions{Width: 16 * meta.W, Height: 16 * meta.H, Noise: f(c + "_noise"), LQNoise: f(c + "_lq_noise")}
			if c == "i2v" {
				o.ImageLatent, o.ImageStates = f("image_latent"), on("image")
			}
			d := dev.String() + " " + c
			o.OnUpsampled = func(up []float32) { cmp(t, d+" upsampled condition", up, f(c+"_up"), 1e-4) }
			o.OnStep = func(i int, x []float32) { cmp(t, d+" step "+strconv.Itoa(i+1), x, f(c+"_step"+strconv.Itoa(i)), 1e-4) }
			x, W, H, err := p.SuperResolve(sr, f("lq"), meta.T, meta.LH, meta.LW, e, o)
			if err != nil {
				t.Fatal(err)
			}
			if W != 16*meta.W || H != 16*meta.H {
				t.Errorf("size %dx%d", W, H)
			}
			cmp(t, d+" latents", x, f(c+"_latents"), 1e-4)
		}
	}
}
