package models

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// LoRAs for Krea 2: diffusers / PEFT names ("transformer.transformer_blocks
// .N.attn.to_q.lora_A.weight"), the original module names under
// "diffusion_model." or "base_model.model." (diffusers'
// _convert_non_diffusers_krea2_lora_to_diffusers: blocks.N.attn.wq / wk /
// wv / wo / gate, blocks.N.mlp.*, txtfusion.*, first, last.linear, tmlp.*,
// tproj.1, txtmlp.*), and the kohya spelling of either. A key that is none
// of these is an error: nothing of a file is left out silently.

var (
	krea2Arch = loraArch{"Krea 2", krea2KohyaToDotted, krea2LoRATargets}

	reK2Block = regexp.MustCompile(`^(transformer_blocks|text_fusion\.layerwise_blocks|text_fusion\.refiner_blocks)\.(\d+)\.(.+)$`)
	reK2Kohya = regexp.MustCompile(`^(transformer_blocks|blocks|(?:text_fusion|txtfusion)_(?:layerwise|refiner)_blocks)_(\d+)_(attn|ff|mlp)_(.+)$`)
	krea2Sub  = map[string]bool{"attn.to_q": true, "attn.to_k": true, "attn.to_v": true, "attn.to_gate": true,
		"attn.to_out.0": true, "ff.gate": true, "ff.up": true, "ff.down": true}
	krea2Top = map[string]bool{"img_in": true, "time_embed.linear_1": true, "time_embed.linear_2": true,
		"time_mod_proj": true, "text_fusion.projector": true, "txt_in.linear_1": true, "txt_in.linear_2": true,
		"final_layer.linear": true}
	krea2KohyaTop = kohyaTop(krea2Top, map[string]bool{"first": true, "tmlp.0": true, "tmlp.2": true, "tproj.1": true,
		"txtfusion.projector": true, "txtmlp.1": true, "txtmlp.3": true, "last.linear": true})
)

func krea2KohyaToDotted(m string) string {
	if sm := reK2Kohya.FindStringSubmatch(m); sm != nil {
		stack := strings.NewReplacer("text_fusion_", "text_fusion.", "txtfusion_", "txtfusion.").Replace(sm[1])
		return stack + "." + sm[2] + "." + sm[3] + "." + strings.Replace(sm[4], "to_out_0", "to_out.0", 1)
	}
	if d, ok := krea2KohyaTop[m]; ok {
		return d
	}
	return m
}

func krea2LoRATargets(mod string) ([]string, []int) {
	d := strings.TrimSuffix(krea2DiffusersName(mod+"."), ".")
	if sm := reK2Block.FindStringSubmatch(d); sm != nil {
		if krea2Sub[sm[3]] {
			return []string{d}, nil
		}
		return nil, nil
	}
	if krea2Top[d] {
		return []string{d}, nil
	}
	return nil, nil
}

// LoadKrea2LoRA reads a Krea 2 LoRA safetensors file.
func LoadKrea2LoRA(path string) (*FluxLoRA, error) {
	ad, err := loadFluxFamilyLoRA(path, krea2Arch)
	return krea2AllRead(ad, err)
}

// ParseKrea2LoRA groups a Krea 2 LoRA state dict by module; meta is the
// file's safetensors header metadata (nil: none).
func ParseKrea2LoRA(ts map[string]*tensor.Tensor, meta map[string]string) (*FluxLoRA, error) {
	ad, err := parseLoRA(ts, meta, krea2Arch)
	return krea2AllRead(ad, err)
}

func krea2AllRead(ad *FluxLoRA, err error) (*FluxLoRA, error) {
	if err != nil {
		return nil, err
	}
	if n := len(ad.Skipped); n > 0 {
		return nil, fmt.Errorf("lora: %d keys are not Krea 2 transformer LoRA weights (%s)", n, strings.Join(ad.Skipped[:min(n, 4)], ", "))
	}
	if n := len(ad.Redundant); n > 0 {
		return nil, fmt.Errorf("lora: the file has %s under two names", strings.Join(ad.Redundant[:min(n, 4)], ", "))
	}
	return ad, nil
}

func (b *krea2Block) loraLinears(p string, ls map[string]*nn.Linear) {
	ls[p+"attn.to_q"], ls[p+"attn.to_k"], ls[p+"attn.to_v"] = b.Q, b.K, b.V
	ls[p+"attn.to_gate"], ls[p+"attn.to_out.0"] = b.AttnGate, b.Out
	ls[p+"ff.gate"], ls[p+"ff.up"], ls[p+"ff.down"] = b.Gate, b.Up, b.Down
}

// residentLinears are the linears loaded for good: all of them, except a
// streamed transformer's blocks.
func (m *Krea2Transformer) residentLinears() map[string]*nn.Linear {
	ls := map[string]*nn.Linear{"img_in": m.ImgIn, "time_embed.linear_1": m.TimeL1, "time_embed.linear_2": m.TimeL2,
		"time_mod_proj": m.TimeMod, "text_fusion.projector": m.Projector, "txt_in.linear_1": m.TxtL1, "txt_in.linear_2": m.TxtL2,
		"final_layer.linear": m.FinalLinear}
	for _, s := range []struct {
		name string
		bs   []*krea2Block
	}{{"text_fusion.layerwise_blocks", m.Layerwise}, {"text_fusion.refiner_blocks", m.Refiner}, {"transformer_blocks", m.Blocks}} {
		for i, b := range s.bs {
			b.loraLinears(fmt.Sprintf("%s.%d.", s.name, i), ls)
		}
	}
	return ls
}

// ApplyLoRA adds ad at strength to the transformer's linears. A streamed
// transformer applies it to each block as the block is built. Modules the
// model lacks are an error, and nothing is applied then.
func (m *Krea2Transformer) ApplyLoRA(ad *FluxLoRA, strength float32) error {
	ls := m.residentLinears()
	known := func(n string) bool { return ls[n] != nil }
	if m.stream != nil {
		blocks := map[string]*nn.Linear{}
		for i := range m.Cfg.NumLayers {
			(&krea2Block{}).loraLinears(fmt.Sprintf("transformer_blocks.%d.", i), blocks)
		}
		known = func(n string) bool {
			_, ok := blocks[n]
			return ok || ls[n] != nil
		}
	}
	if err := ad.missingIn(known, fmt.Sprintf("%d blocks", m.Cfg.NumLayers)); err != nil {
		return err
	}
	if err := applyFluxLoRA(ad, strength, ls, m.ones.Device()); err != nil {
		return err
	}
	if m.stream != nil {
		m.stream.cache.Clear() // blocks built without it
		m.stream.loras = append(m.stream.loras, fluxLoRAUse{ad, strength})
	}
	return nil
}

// ClearLoRAs removes every adapter ApplyLoRA added.
func (m *Krea2Transformer) ClearLoRAs() {
	clearLoRAs(m.residentLinears())
	if m.stream != nil {
		m.stream.loras = nil
		m.stream.cache.Clear()
	}
}
