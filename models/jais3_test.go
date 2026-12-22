package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
)

// Tiny-random Jais 3 (K2HorizonForCausalLM, the remote code of
// inception42/Jais-3-0.9B) written with its reference by
// `python -I scripts/verify/ref_jais3.py <empty scratch dir>`: 4 grouped
// RMSNorm slices of 16 (layernorm_num_groups, as Jais-3-7B / 32B), YaRN
// RoPE with a top-level rope_theta (the 0.9B config layout), GQA 4 / 2 heads
// of 24 on a 64-wide model, perturbed norms.
func TestJais3TinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	m := checkTinyLMAllDevices(t, testfix.Path("testdata/jais3-tiny"))
	c := m.Cfg
	if c.NormGroups != 4 || m.Blocks[0].N1.Groups != 4 || m.FinalNorm.Groups != 4 || c.HeadDim != 24 ||
		c.RopeScaling == nil || c.RopeScaling.Type != "yarn" || c.RopeBase != 1e6 || c.QKNorm || c.TieEmbed {
		t.Fatalf("config %+v", c)
	}
	// BF16 stays within BF16 noise of F32.
	ref := loadTinyLMRef(t, testfix.Path("testdata/jais3-tiny"))
	mb, err := LoadCausalLMFromHF(testfix.Path("testdata/jais3-tiny"), device.CPU(), dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	if d := maxAbsDiff(ref.Last, lastLogits(t, mb, ref.IDs, NewKVCache(mb.NumLayers()), device.CPU())); d > 0.03 {
		t.Errorf("BF16 vs transformers F32 logits differ by %.3f", d)
	}
}
