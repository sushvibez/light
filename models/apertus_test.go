package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
)

// Tiny-random Apertus checkpoints written with their references by
// `python -I scripts/verify/ref_apertus.py` (transformers 5.21
// ApertusForCausalLM, F32, eager): xIELU MLP with perturbed alpha_p /
// alpha_n / beta / eps per layer, per-head Q/K RMSNorm, Llama-3 RoPE
// scaling (θ 4e6, factor 32), GQA 4 / 2, perturbed norms.

// apertus-tiny: the v1 layout (model_type "apertus", Apertus-8B-2509 /
// v1.1), saved by transformers.
func TestApertusTinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	m := checkTinyLMAllDevices(t, testfix.Path("testdata/apertus-tiny"))
	c := m.Cfg
	if !c.XIELUMLP || !c.QKNorm || m.Blocks[0].GateProj != nil || m.Blocks[0].XIELU == nil ||
		c.RopeScaling == nil || c.RopeScaling.Type != "llama3" || c.VocabSize != 512 {
		t.Fatalf("config %+v", c)
	}
	x := m.Blocks[1].XIELU
	if x.Beta == 0.5 || x.Eps == -1e-6 || x.AlphaN <= x.Beta {
		t.Errorf("xIELU scalars not read from the checkpoint: %+v", *x)
	}
}

// apertus15-tiny: the Apertus 1.5 layout (model_type "apertus1p5", decoder
// under text_config and model.language_model., 656 input rows, LM head
// pruned to 520 text tokens, a vision-tokenizer tensor to skip). Light
// keeps the first 520 embedding rows.
func TestApertus15TinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	m := checkTinyLMAllDevices(t, testfix.Path("testdata/apertus15-tiny"))
	if m.VocabSize() != 520 || m.TokenEmb.Weight.Dim(0) != 520 || m.LMHead.W.Dim(0) != 520 {
		t.Fatalf("vocab %d, embedding %v, head %v", m.VocabSize(), m.TokenEmb.Weight.Shape(), m.LMHead.W.Shape())
	}
	ref := loadTinyLMRef(t, testfix.Path("testdata/apertus15-tiny"))
	mb, err := LoadCausalLMFromHF(testfix.Path("testdata/apertus15-tiny"), device.CPU(), dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	if d := maxAbsDiff(ref.Last, lastLogits(t, mb, ref.IDs, NewKVCache(mb.NumLayers()), device.CPU())); d > 0.03 {
		t.Errorf("BF16 vs transformers F32 logits differ by %.3f", d)
	}
	eos, err := EOSTokenIDs(testfix.Path("testdata/apertus15-tiny"))
	if err != nil || len(eos) != 2 || eos[0] != 2 || eos[1] != 15 {
		t.Errorf("EOS ids %v (%v), want [2 15]", eos, err)
	}
}
