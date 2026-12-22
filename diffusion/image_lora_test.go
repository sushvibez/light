package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// The Z-Image pipeline takes LoRAs at load (resident and loaded in turn per
// image) and swaps them in a session with SetLoras: the LoRA moves the
// image, SetLoras(nil) gives the base image back (= the diffusers reference
// of TestZImagePipelineTinyMatchesDiffusers) and SetLoras again the LoRA
// image, bit for bit. models.TestImageLoRAMatchesDiffusers checks the
// adapters themselves against diffusers for Z-Image, FLUX 3 and
// Qwen-Image 2.1 (the three pipelines share the load / swap code).
func TestZImagePipelineLoRASwap(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/zimage-tiny-pipe.json")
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
		Image        []float32 `json:"image"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	lora := []FluxLoRA{{Path: testfix.Path("testdata/image-lora/zimage.peft.safetensors"), Scale: 0.7}}
	dev := device.CPU()
	gen := func(p *ZImage) []float32 {
		t.Helper()
		lat, err := tensor.New(ref.Latents, ref.LatentsShape, dev)
		if err != nil {
			t.Fatal(err)
		}
		res, err := p.Generate(ZImageOptions{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height,
			Steps: ref.Steps, Guidance: ref.Guidance, MaxSeqLen: ref.MaxSeqLen, Latents: lat})
		if err != nil {
			t.Fatal(err)
		}
		img, err := res.Image.To(device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](img)
	}
	diff := func(a, b []float32) float64 {
		d := 0.0
		for i := range a {
			d = max(d, math.Abs(float64(a[i]-b[i])))
		}
		return d
	}
	var withLoRA []float32
	for _, seq := range []bool{false, true} {
		p, err := LoadZImage(testfix.Path("testdata/zimage-tiny-pipe"), dev, ZImageLoadOptions{TokenizerJSON: tj, Sequential: seq, Loras: lora})
		if err != nil {
			t.Fatal(err)
		}
		a := gen(p)
		if withLoRA == nil {
			withLoRA = a
		} else if d := diff(a, withLoRA); d != 0 {
			t.Errorf("sequential: LoRA image differs from the resident one by %.3g", d)
		}
		if err := p.SetLoras(nil); err != nil {
			t.Fatal(err)
		}
		base := gen(p)
		if d := diff(base, ref.Image); d > 1e-4 {
			t.Errorf("seq=%v: SetLoras(nil) image differs from the base reference by %.3g", seq, d)
		}
		moved := diff(a, base)
		t.Logf("seq=%v: the LoRA moves the image %.3g", seq, moved)
		if moved < 1e-3 {
			t.Errorf("the LoRA hardly moves the image (%.3g)", moved)
		}
		if err := p.SetLoras(lora); err != nil {
			t.Fatal(err)
		}
		if d := diff(gen(p), a); d != 0 {
			t.Errorf("seq=%v: LoRA image after SetLoras differs by %.3g", seq, d)
		}
	}
}
