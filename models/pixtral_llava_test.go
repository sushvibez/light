package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"testing"
)

// Tiny random Pixtral 12B layout (model_type llava with a pixtral tower:
// 2D RoPE, a non-square 45 x 30 image rounded up to whole 8 px patches with
// torch's bicubic, the [IMG] / [IMG_BREAK] / [IMG_END] run, LLaVA's GELU
// projector with biases; Mistral decoder) against transformers F32
// (scripts/verify/make_llava_tiny.py pixtral): pixel_values, features,
// merged embeddings, prefill logits and 8 greedy steps, on the CPU, WebGPU
// and CUDA.
func TestPixtralLlavaTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	testLlavaTiny(t, testfix.Path("testdata/pixtral-tiny/"))
}
