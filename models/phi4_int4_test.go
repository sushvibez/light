package models

import (
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
)

// TestPhi4Int4MatchesTransformers checks the 4-bit forms Phi-4 is published
// in (scripts/verify/ref_phi4_int4_tiny.py, tiny random weights): GPTQ and
// AWQ safetensors with the fused qkv_proj / gate_up_proj quantized as single
// modules (split along the output rows at load, kept in 4 bits), and Q4_0
// GGUFs of architecture phi3 (fused attn_qkv / ffn_up split at the byte
// level, kept quantized), in Phi-4's shape and in Phi-4-mini's (partial
// rotary, LongRoPE factor tensors, tied embedding). The reference is
// transformers F32 on the same files dequantized by independent code, so
// the logits agree to F32 rounding (bar 1e-4 on logits up to 3.7); greedy
// tokens through the KV cache. CPU and WebGPU.
func TestPhi4Int4MatchesTransformers(t *testing.T) {
	const root = "testdata/phi4-int4-tiny"
	for _, fmtName := range []string{"gptq", "awq"} {
		t.Run(fmtName, func(t *testing.T) {
			dir := filepath.Join(root, fmtName)
			checkLMRef(t, dir, 1e-4, func(dev device.Device) (CausalLM, error) {
				m, err := LoadChatModelFromHF(dir, dev, dtype.F32)
				if err != nil {
					return nil, err
				}
				l := m.(*Llama)
				for i, b := range l.Blocks {
					for _, lin := range []*struct {
						name string
						ok   bool
					}{
						{"q_proj", b.QProj.W4 != nil}, {"k_proj", b.KProj.W4 != nil}, {"v_proj", b.VProj.W4 != nil},
						{"o_proj", b.OProj.W4 != nil}, {"gate_proj", b.GateProj.W4 != nil},
						{"up_proj", b.UpProj.W4 != nil}, {"down_proj", b.DownProj.W4 != nil},
					} {
						if !lin.ok {
							t.Fatalf("layer %d %s not loaded as 4-bit", i, lin.name)
						}
					}
				}
				return m, nil
			})
		})
	}
	for _, name := range []string{"gguf", "gguf-mini"} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(root, name, "model.gguf")
			checkLMRef(t, filepath.Join(root, name), 1e-4, func(dev device.Device) (CausalLM, error) {
				m, err := LoadChatModelGGUF(path, dev)
				if err != nil {
					return nil, err
				}
				l := m.(*Llama)
				b := l.Blocks[0]
				if b.QProj.W.DType() != dtype.Q4_0 || b.GateProj.W.DType() != dtype.Q4_0 {
					t.Fatalf("q_proj %v, gate_proj %v: want Q4_0", b.QProj.W.DType(), b.GateProj.W.DType())
				}
				if name == "gguf-mini" {
					c := l.Cfg
					if c.HeadDim != 16 || c.PartialRotary != 0.75 || !c.TieEmbed || c.RopeScaling == nil ||
						c.RopeScaling.OriginalMaxPositions != 32 || c.RopeScaling.MaxPositions != 128 {
						t.Fatalf("config %+v", c)
					}
				}
				return m, nil
			})
		})
	}
}
