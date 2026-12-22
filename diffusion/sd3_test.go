package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// A tiny StableDiffusion3Pipeline (scripts/verify/ref_sd3_pipe.py) against
// diffusers at 24 × 32, 3 steps, guidance 4.5: token ids, prompt / negative
// embeddings and pooled projections, sigmas, and the final image for the
// SD3.5 Large (qk RMSNorm), SD3.5 Medium (MMDiT-X dual attention) and SD3
// Medium (no qk norm) transformer styles; without guidance (Large Turbo
// style, 2 steps; also loaded in turn with 16-bit storage); and SD3.5
// Medium's skip-layer guidance (4 steps). CPU and WebGPU.
func TestSD3PipelineTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/sd3-tiny-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		MaxSeqLen    int       `json:"max_seq_len"`
		Guidance     float32   `json:"guidance"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
		CLIPIDs      []int32   `json:"clip_ids"`
		CLIP2IDs     []int32   `json:"clip2_ids"`
		T5IDs        []int64   `json:"t5_ids"`
		Embeds       []float32 `json:"prompt_embeds"`
		NegEmbeds    []float32 `json:"negative_prompt_embeds"`
		Pooled       []float32 `json:"pooled"`
		NegPooled    []float32 `json:"negative_pooled"`
		Sigmas       []float32 `json:"sigmas"`
		SigmasNoCFG  []float32 `json:"sigmas_noguidance"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	var imgs map[string]json.RawMessage
	if err := json.Unmarshal(raw, &imgs); err != nil {
		t.Fatal(err)
	}
	image := func(name string) []float32 {
		var v []float32
		if err := json.Unmarshal(imgs["image_"+name], &v); err != nil {
			t.Fatal(name, err)
		}
		return v
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	cmp := func(t *testing.T, name string, x *tensor.Tensor, want []float32, tol float64) {
		t.Helper()
		x, err := x.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		got := tensor.MustSlice[float32](x)
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		md, ma := 0.0, 0.0
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
			ma = math.Max(ma, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max diff %.3g (max |ref| %.3g) over %d values", name, md, ma, len(got))
		if md > tol*math.Max(1, ma) {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	sigmasEq := func(t *testing.T, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("sigmas %v, want %v", got, want)
		}
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-6 {
				t.Errorf("sigmas %v, want %v", got, want)
				return
			}
		}
	}
	for _, dev := range devs {
		for _, tr := range []string{"transformer", "transformer_x", "transformer_v3"} {
			t.Run(fmt.Sprintf("%v/%s", dev, tr), func(t *testing.T) {
				p, err := LoadSD3(testfix.Path("testdata/sd3-tiny-pipe"), dev, SD3LoadOptions{Components: map[string]string{"transformer": testfix.Path("testdata/sd3-tiny-pipe/") + tr}})
				if err != nil {
					t.Fatal(err)
				}
				lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
				if err != nil {
					t.Fatal(err)
				}
				o := SD3Options{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height, Steps: ref.Steps,
					Guidance: ref.Guidance, MaxSeqLen: ref.MaxSeqLen, Latents: lat}
				res, err := p.Generate(o)
				if err != nil {
					t.Fatal(err)
				}
				if tr == "transformer" {
					if !slices.Equal(res.CLIPIDs, ref.CLIPIDs) || !slices.Equal(res.CLIPGIDs, ref.CLIP2IDs) || !slices.Equal(res.T5IDs, ref.T5IDs) {
						t.Errorf("ids\n got %v %v %v\nwant %v %v %v", res.CLIPIDs, res.CLIPGIDs, res.T5IDs, ref.CLIPIDs, ref.CLIP2IDs, ref.T5IDs)
					}
					cmp(t, "prompt_embeds", res.PromptEmbeds, ref.Embeds, 1e-5)
					cmp(t, "negative_prompt_embeds", res.NegEmbeds, ref.NegEmbeds, 1e-5)
					cmp(t, "pooled", res.Pooled, ref.Pooled, 1e-5)
					cmp(t, "negative_pooled", res.NegPooled, ref.NegPooled, 1e-5)
					sigmasEq(t, res.Sigmas, ref.Sigmas)
				}
				cmp(t, "image", res.Image, image(tr), 1e-4)
				switch tr {
				case "transformer":
					o.Steps, o.Guidance = 2, 1
					if res, err = p.Generate(o); err != nil {
						t.Fatal(err)
					}
					sigmasEq(t, res.Sigmas, ref.SigmasNoCFG)
					// The encoders and transformer loaded in turn, 16-bit weights.
					q, err := LoadSD3(testfix.Path("testdata/sd3-tiny-pipe"), dev, SD3LoadOptions{Sequential: true, Storage16: true})
					if err != nil {
						t.Fatal(err)
					}
					if q.Transformer != nil {
						t.Error("sequential load kept the transformer")
					}
					rq, err := q.Generate(o)
					if err != nil {
						t.Fatal(err)
					}
					cmp(t, "image (sequential, 16-bit storage)", rq.Image, image("noguidance"), 2e-2)
					if res.NegEmbeds != nil {
						t.Error("guidance 1 encoded a negative prompt")
					}
					cmp(t, "image (no guidance)", res.Image, image("noguidance"), 1e-4)
				case "transformer_x":
					o.Steps, o.SkipLayers, o.SLGScale, o.SLGStart, o.SLGStop = 4, []int{1}, 2.8, 0.01, 0.6
					if res, err = p.Generate(o); err != nil {
						t.Fatal(err)
					}
					if res.SkippedLayers != 2 {
						t.Errorf("skip-layer guidance ran on %d steps, want 2", res.SkippedLayers)
					}
					cmp(t, "image (skip-layer guidance)", res.Image, image("slg"), 1e-4)
				}
			})
		}
	}
}

// StableDiffusion3Img2ImgPipeline on the tiny SD3 pipe
// (scripts/verify/ref_sd3_img2img.py: VAE mode latents, injected noise,
// a 32 x 24 init image): 4 steps at strength 0.6 with guidance 4.5, and
// strength 1 without guidance (2 steps). CPU and WebGPU.
func TestSD3Img2ImgTinyMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/sd3-tiny-img2img.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt        string
		Height, Width int
		MaxSeqLen     int       `json:"max_seq_len"`
		Noise         []float32 `json:"noise"`
		NoiseShape    []int     `json:"noise_shape"`
		Runs          []struct {
			Steps              int
			Strength, Guidance float32
			Image              []float32
		}
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/sd3-init.png")
	if err != nil {
		t.Fatal(err)
	}
	init, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			p, err := LoadSD3(testfix.Path("testdata/sd3-tiny-pipe"), dev, SD3LoadOptions{})
			if err != nil {
				t.Fatal(err)
			}
			noise, err := tensor.New(ref.Noise, ref.NoiseShape, dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, run := range ref.Runs {
				res, err := p.Generate(SD3Options{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height, Steps: run.Steps,
					Guidance: run.Guidance, MaxSeqLen: ref.MaxSeqLen, Latents: noise,
					Img2Img: Img2Img{Image: init, Strength: run.Strength}})
				if err != nil {
					t.Fatal(err)
				}
				got := tensor.MustSlice[float32](res.Image)
				if len(got) != len(run.Image) {
					t.Fatalf("%d values, want %d", len(got), len(run.Image))
				}
				md := 0.0
				for i := range got {
					md = math.Max(md, math.Abs(float64(got[i]-run.Image[i])))
				}
				t.Logf("strength %g, guidance %g: max diff %.3g", run.Strength, run.Guidance, md)
				if md > 1e-4 {
					t.Errorf("strength %g image differs by %.3g", run.Strength, md)
				}
			}
		})
	}
}
