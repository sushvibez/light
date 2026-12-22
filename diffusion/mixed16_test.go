package diffusion

import (
	"github.com/sushvibez/light/internal/testfix"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/tensor"
)

// Mixed16 on FLUX 3 and Qwen-Image 2.1 (BF16 tensor-core compute is a CUDA
// path): the option loads and runs on the tiny pipelines, and on the CPU
// the image is bit-identical to plain 16-bit storage.
func TestMixed16OptionTiny(t *testing.T) {
	testfix.Need(t)
	cpu := device.CPU()
	same := func(t *testing.T, a, b *tensor.Tensor) {
		t.Helper()
		if !slices.Equal(tensor.MustSlice[float32](a), tensor.MustSlice[float32](b)) {
			t.Error("Mixed16 changed the CPU result")
		}
	}
	t.Run("flux3", func(t *testing.T) {
		tj, err := hub.Download("Qwen/Qwen3-VL-4B-Instruct", "main", "tokenizer.json")
		if err != nil {
			t.Skip(err)
		}
		var imgs []*tensor.Tensor
		for _, mixed := range []bool{false, true} {
			p, err := LoadFlux3(testfix.Path("testdata/flux3-tiny-pipe"), cpu, Flux3LoadOptions{TokenizerJSON: tj, Storage16: true, Mixed16: mixed})
			if err != nil {
				t.Fatal(err)
			}
			res, err := p.Generate(Flux3Options{Prompt: "a red cube on a blue table", Width: 64, Height: 64, Steps: 2, Seed: 1, Layers: []int{1, 2, 3}})
			if err != nil {
				t.Fatal(err)
			}
			imgs = append(imgs, res.Image)
		}
		same(t, imgs[0], imgs[1])
	})
	t.Run("qwenimage21", func(t *testing.T) {
		tj, err := hub.Download("Qwen/Qwen-Image-2.1", "main", "processor/tokenizer.json")
		if err != nil {
			t.Skip(err)
		}
		var imgs []*tensor.Tensor
		for _, mixed := range []bool{false, true} {
			p, err := LoadQwenImage21(testfix.Path("testdata/qwenimage21-tiny-pipe"), cpu, QwenImage21LoadOptions{TokenizerJSON: tj, Storage16: true, Mixed16: mixed})
			if err != nil {
				t.Fatal(err)
			}
			res, err := p.Generate(QwenImage21Options{Prompt: "a red cube on a blue table", Width: 64, Height: 64, Steps: 2, Seed: 1})
			if err != nil {
				t.Fatal(err)
			}
			imgs = append(imgs, res.Image)
		}
		same(t, imgs[0], imgs[1])
	})
}
