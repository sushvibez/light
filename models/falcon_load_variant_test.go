package models

import (
	"slices"
	"testing"
)

func TestDropVariantFiles(t *testing.T) {
	for _, c := range []struct{ in, want []string }{
		{[]string{"d/model.fp16.safetensors", "d/model.safetensors"}, []string{"d/model.safetensors"}},
		{[]string{"d/diffusion_pytorch_model-00001-of-00002.safetensors", "d/diffusion_pytorch_model-00002-of-00002.safetensors",
			"d/diffusion_pytorch_model.fp16-00001-of-00002.safetensors"},
			[]string{"d/diffusion_pytorch_model-00001-of-00002.safetensors", "d/diffusion_pytorch_model-00002-of-00002.safetensors"}},
		{[]string{"d/model.fp16.safetensors"}, []string{"d/model.fp16.safetensors"}},
		{[]string{"d/model-00001-of-00002.safetensors", "d/model-00002-of-00002.safetensors"},
			[]string{"d/model-00001-of-00002.safetensors", "d/model-00002-of-00002.safetensors"}},
	} {
		if got := dropVariantFiles(c.in); !slices.Equal(got, c.want) {
			t.Errorf("dropVariantFiles(%v) = %v, want %v", c.in, got, c.want)
		}
	}
}
