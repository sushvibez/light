package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"slices"
	"testing"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// Tiny random PaliGemma 1 (SigLIP tower without its head, linear
// projector, Gemma 1 decoder) against transformers F32
// (scripts/verify/make_paligemma_tiny.py 1): the processor's pixel_values,
// the projected features, the prompt layout, the merged embeddings (scaled
// text rows, unscaled image rows), the prefix-LM prefill's last logits
// (image and prompt attend both ways; a causal prefill differs by 0.31)
// and 8 causal greedy steps through the KV cache, on the CPU, WebGPU and
// CUDA.
func TestPaliGemmaTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	testPaliGemmaTiny(t, testfix.Path("testdata/paligemma-tiny/"))
}

// The same for PaliGemma 2 (Gemma 2 decoder: softcaps, query_pre_attn_scalar,
// sliding layers whose 8-token window is shorter than the 24-token prefix:
// the prefix block overrides the window in the prefill, the window holds
// in the decode steps).
func TestPaliGemma2TinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	testPaliGemmaTiny(t, testfix.Path("testdata/paligemma2-tiny/"))
}

func testPaliGemmaTiny(t *testing.T, dir string) {
	ref, img := readVLMTiny(t, dir)
	wantPV, wantF, wantM := readF32File(t, dir+"pixel_values.f32"), readF32File(t, dir+"features.f32"), readF32File(t, dir+"merged.f32")
	for di, dev := range vlmTinyDevices() {
		vis, err := LoadPaliGemmaVisionFromHF(dir, dev)
		if err != nil {
			t.Fatal(err)
		}
		p, err := vis.Preprocess(img)
		if err != nil {
			t.Fatal(err)
		}
		if di == 0 {
			if len(p.Pixels) != len(wantPV) {
				t.Fatalf("pixel_values: %d values, want %d %v", len(p.Pixels), len(wantPV), ref.PVShape)
			}
			md := 0.0
			for i, v := range wantPV {
				md = math.Max(md, math.Abs(float64(p.Pixels[i]-v)))
			}
			t.Logf("pixel_values %v: max diff %.3g", ref.PVShape, md)
			if md > 1e-6 {
				t.Fatalf("pixel_values differ from the processor's")
			}
			n := vis.NumTokens
			if n >= len(ref.IDs) || !slices.Equal(vis.PaliGemmaPrompt(1, ref.IDs[n], ref.IDs[n+1:]), ref.IDs) {
				t.Fatalf("prompt layout differs from the processor's (%d image tokens)", n)
			}
		}
		feats, err := vis.Features(p)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(feats.Shape().Dims(), ref.FShape) {
			t.Fatalf("%v: features %v, want %v", dev, feats.Shape(), ref.FShape)
		}
		fd := relMaxDiff(hostF32(t, feats), wantF)
		t.Logf("%v: features %v within %.3g relative", dev, ref.FShape, fd)
		if fd > 1e-4 {
			t.Errorf("%v: features differ", dev)
		}

		lm, err := LoadGemma3FromHF(dir, dev, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		ids, err := tensor.New(ref.IDs, []int{1, len(ref.IDs)}, dev)
		if err != nil {
			t.Fatal(err)
		}
		h, err := lm.Embed(ids)
		if err != nil {
			t.Fatal(err)
		}
		if h, err = ScatterImage(h, ref.IDs, ref.ImageToken, feats); err != nil {
			t.Fatal(err)
		}
		md := relMaxDiff(hostF32(t, h), wantM)
		t.Logf("%v: merged embeddings within %.3g relative", dev, md)
		if md > 1e-4 {
			t.Errorf("%v: merged embeddings differ", dev)
		}
		cache := NewKVCache(lm.NumLayers())
		logits, err := lm.ForwardEmbeds(h, cache, len(ref.IDs))
		if err != nil {
			t.Fatal(err)
		}
		checkVLMDecode(t, dev, ref, logits, func(tok int64) (*tensor.Tensor, error) {
			x, err := tensor.New([]int64{tok}, []int{1, 1}, dev)
			if err != nil {
				return nil, err
			}
			return lm.ForwardWithCache(x, cache)
		})
	}
}
