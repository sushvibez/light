package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"testing"

	"github.com/sushvibez/light/dtype"
)

// TestT5GemmaEncoderMatchesReference runs a tiny T5Gemma encoder (random
// weights, one sliding layer with a window of 4 on 10 tokens, one full
// layer) against transformers' T5GemmaEncoderModel
// (scripts/verify/ref_vidu_s3.py). CPU and WebGPU.
func TestT5GemmaEncoderMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := viduRef(t, "t5gemma_ref.safetensors")
	for _, dev := range viduDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadT5GemmaEncoder(viduTiny+"t5gemma", dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			ids, err := ref["ids"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			h, err := T5GemmaEncode(m, ids)
			if err != nil {
				t.Fatal(err)
			}
			viduCmp(t, "hidden", h, ref["hidden"], 1e-4)
		})
	}
}

// TestT5GemmaEncoderNoSoftcapMatchesReference: Vidu S3 runs T5Gemma under
// transformers 4.x's sdpa attention, which drops the attention logit
// softcap. A tiny encoder with logits well past the cap
// (scripts/verify/ref_t5gemma_sdpa.py; capped and uncapped differ by 12 %)
// must match the capped states by default and the uncapped ones with
// NoAttnSoftcap. CPU and WebGPU.
func TestT5GemmaEncoderNoSoftcapMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := viduRef(t, "t5gemma_sharp_ref.safetensors")
	for _, dev := range viduDevices() {
		for _, nocap := range []bool{false, true} {
			want, name := ref["capped"], "capped"
			if nocap {
				want, name = ref["uncapped"], "uncapped"
			}
			t.Run(dev.String()+"/"+name, func(t *testing.T) {
				m, err := LoadT5GemmaEncoderOpts(viduTiny+"t5gemma_sharp", dev, dtype.F32, T5GemmaOptions{NoAttnSoftcap: nocap})
				if err != nil {
					t.Fatal(err)
				}
				ids, err := ref["ids"].To(dev)
				if err != nil {
					t.Fatal(err)
				}
				h, err := T5GemmaEncode(m, ids)
				if err != nil {
					t.Fatal(err)
				}
				viduCmp(t, name, h, want, 1e-4)
			})
		}
	}
}
