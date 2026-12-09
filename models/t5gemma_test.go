package models

import (
	"testing"

	"light/dtype"
)

// TestT5GemmaEncoderMatchesReference runs a tiny T5Gemma encoder (random
// weights, one sliding layer with a window of 4 on 10 tokens, one full
// layer) against transformers' T5GemmaEncoderModel
// (scripts/verify/ref_vidu_s3.py). CPU and WebGPU.
func TestT5GemmaEncoderMatchesReference(t *testing.T) {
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
