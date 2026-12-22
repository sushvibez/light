package models

import (
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// FLUX.2 LoRA module names in each layout map onto the diffusers linears;
// BFL qkv splits in thirds, linear1 stays whole, the final modulation's B
// swaps halves; LoKr / DoRA files are refused.
func TestFlux2LoRAKeys(t *testing.T) {
	cases := map[string][]string{
		// ai-toolkit / ComfyUI (e.g. the scribbly-doodle klein LoRA)
		"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight":     {"transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_k", "transformer_blocks.0.attn.to_v"},
		"diffusion_model.double_blocks.3.txt_attn.qkv.lora_A.weight":     {"transformer_blocks.3.attn.add_q_proj", "transformer_blocks.3.attn.add_k_proj", "transformer_blocks.3.attn.add_v_proj"},
		"diffusion_model.double_blocks.1.txt_mlp.2.lora_A.weight":        {"transformer_blocks.1.ff_context.linear_out"},
		"diffusion_model.single_blocks.7.linear1.lora_A.weight":          {"single_transformer_blocks.7.attn.to_qkv_mlp_proj"},
		"base_model.model.single_blocks.7.linear2.lora_A.weight":         {"single_transformer_blocks.7.attn.to_out"},
		"diffusion_model.double_stream_modulation_img.lin.lora_A.weight": {"double_stream_modulation_img.linear"},
		"diffusion_model.final_layer.adaLN_modulation.1.lora_A.weight":   {"norm_out.linear"},
		// kohya / musubi
		"lora_unet_double_blocks_0_img_mlp_0.lora_down.weight":                               {"transformer_blocks.0.ff.linear_in"},
		"lora_unet_time_in_in_layer.lora_down.weight":                                        {"time_guidance_embed.timestep_embedder.linear_1"},
		"lora_unet_single_stream_modulation_lin.lora_down.weight":                            {"single_stream_modulation.linear"},
		"lora_transformer_single_transformer_blocks_2_attn_to_out.lora_down.weight":          {"single_transformer_blocks.2.attn.to_out"},
		"lora_transformer_transformer_blocks_2_attn_to_out_0.lora_down.weight":               {"transformer_blocks.2.attn.to_out.0"},
		"lora_transformer_single_transformer_blocks_2_attn_to_qkv_mlp_proj.lora_down.weight": {"single_transformer_blocks.2.attn.to_qkv_mlp_proj"},
		// diffusers / PEFT
		"transformer.transformer_blocks.4.ff_context.linear_in.lora_B.weight": {"transformer_blocks.4.ff_context.linear_in"},
		"single_transformer_blocks.0.attn.to_out.lora_B.weight":               {"single_transformer_blocks.0.attn.to_out"},
		"transformer.sformer_blocks.0.attn.to_q.lora.up.weight":               {"transformer_blocks.0.attn.to_q"},
		"time_guidance_embed.guidance_embedder.linear_2.lora_A.weight":        {"time_guidance_embed.guidance_embedder.linear_2"},
	}
	for key, want := range cases {
		mod, _, kohya, ok := splitLoRAKeyRaw(key)
		if !ok {
			t.Errorf("%s: not a LoRA key", key)
			continue
		}
		if kohya {
			mod = flux2KohyaToDotted(mod)
		}
		if got, _ := flux2LoRATargets(mod); !slices.Equal(got, want) {
			t.Errorf("%s: %v, want %v", key, got, want)
		}
	}
	for _, mod := range []string{"double_blocks.0.img_mod.lin", "single_blocks.0.modulation.lin", "time_text_embed.text_embedder.linear_1"} {
		if got, _ := flux2LoRATargets(mod); got != nil { // FLUX.1 modules
			t.Errorf("%s: %v", mod, got)
		}
	}

	cpu := device.CPU()
	z := func(dims ...int) *tensor.Tensor {
		x, _ := tensor.Zeros(dtype.F32, dims, cpu)
		return x
	}
	b := make([]float32, 8)
	for i := range b {
		b[i] = float32(i)
	}
	bmod, _ := tensor.New(b, []int{8, 1}, cpu)
	ad, err := ParseFlux2LoRA(map[string]*tensor.Tensor{
		"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": z(2, 8), "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight": z(24, 2),
		"diffusion_model.single_blocks.0.linear1.lora_A.weight": z(2, 8), "diffusion_model.single_blocks.0.linear1.lora_B.weight": z(56, 2),
		"diffusion_model.final_layer.adaLN_modulation.1.lora_A.weight": z(1, 8), "diffusion_model.final_layer.adaLN_modulation.1.lora_B.weight": bmod,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if m := ad.Modules["transformer_blocks.0.attn.to_k"]; m == nil || m.B.Dim(0) != 8 {
		t.Errorf("qkv split: %+v", m)
	}
	if m := ad.Modules["single_transformer_blocks.0.attn.to_qkv_mlp_proj"]; m == nil || m.B.Dim(0) != 56 {
		t.Errorf("linear1: %+v", m)
	}
	if got := tensor.MustSlice[float32](ad.Modules["norm_out.linear"].B); !slices.Equal(got, []float32{4, 5, 6, 7, 0, 1, 2, 3}) {
		t.Errorf("final modulation B %v, want the halves swapped", got)
	}

	for key, want := range map[string]string{
		"lycoris_transformer_blocks_0_attn_to_q.lokr_w1":           "LoKr",
		"transformer.transformer_blocks.0.attn.to_q.dora_scale":    "DoRA",
		"diffusion_model.double_blocks.0.img_attn.qkv.lora_B.bias": "biases",
	} {
		if _, err := ParseFlux2LoRA(map[string]*tensor.Tensor{key: z(2, 2)}, nil); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v, want a %s refusal", key, err, want)
		}
	}
	if _, err := ParseFlux2LoRA(map[string]*tensor.Tensor{"lora_te1_x.lora_down.weight": z(2, 2)}, nil); err == nil {
		t.Error("a file without transformer weights was accepted")
	}
	// PEFT metadata: lora_alpha, alpha_pattern (dotted suffix), use_rslora.
	meta := map[string]string{"lora_adapter_metadata": `{"transformer.lora_alpha": 8, "transformer.r": 4, "transformer.alpha_pattern": {"to_out": 2}, "transformer.use_rslora": true}`}
	ad, err = ParseFlux2LoRA(map[string]*tensor.Tensor{
		"transformer.transformer_blocks.0.attn.to_q.lora_A.weight": z(4, 8), "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": z(8, 4),
		"transformer.single_transformer_blocks.0.attn.to_out.lora_A.weight": z(4, 8), "transformer.single_transformer_blocks.0.attn.to_out.lora_B.weight": z(8, 4),
	}, meta)
	if err != nil {
		t.Fatal(err)
	}
	// rsLoRA: scale alpha / sqrt(r), stored as an alpha over r = alpha · sqrt(r).
	if a := ad.Modules["transformer_blocks.0.attn.to_q"].Alpha; a != 16 {
		t.Errorf("to_q alpha %v, want 8 · 2", a)
	}
	if a := ad.Modules["single_transformer_blocks.0.attn.to_out"].Alpha; a != 4 {
		t.Errorf("to_out alpha %v, want 2 · 2", a)
	}
}

// FLUX.1 kohya top-level names ("time_in_in_layer") and the final
// modulation's swap.
func TestFluxLoRAKohyaTop(t *testing.T) {
	for kohya, want := range map[string]string{"time_in_in_layer": "time_text_embed.timestep_embedder.linear_1",
		"final_layer_linear": "proj_out", "vector_in_out_layer": "time_text_embed.text_embedder.linear_2", "norm_out_linear": "norm_out.linear"} {
		if got, _ := fluxLoRATargets(kohyaToDotted(kohya)); len(got) != 1 || got[0] != want {
			t.Errorf("%s: %v, want %s", kohya, got, want)
		}
	}
	if _, splits := fluxLoRATargets(kohyaToDotted("final_layer_adaLN_modulation_1")); !slices.Equal(splits, []int{-3}) {
		t.Errorf("final_layer.adaLN_modulation.1: splits %v, want the swap", splits)
	}
}
