package models

import (
	"fmt"
	"maps"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// The try-on LoRAs' tensor names (read from their safetensors headers),
// rank 1 in place of their 16 / 32, with their linears' real widths: every
// module maps, none is skipped, and each lands on the linear (and output
// rows) it adapts.
//   - fal/flux-klein-9b-virtual-tryon-lora (avisw's is the same file):
//     FLUX.2 klein 9B (8 double, 24 single blocks, width 4096), BFL names
//     under "base_model.model." (flux-klein-tryon.safetensors) or
//     "diffusion_model." (flux-klein-tryon-comfy.safetensors), 176 tensors;
//   - FoxBaze/Try_On_Qwen_Edit_Lora_Alpha: Qwen-Image (60 blocks, width
//     3072), diffusers names under "diffusion_model.", 1680 tensors.
func TestTryOnLoRANames(t *testing.T) {
	cpu := device.CPU()
	z := func(dims ...int) *tensor.Tensor {
		x, err := tensor.Zeros(dtype.F32, dims, cpu)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	type lin struct{ in, out int }
	add := func(ts map[string]*tensor.Tensor, mod string, l lin) {
		ts[mod+".lora_A.weight"], ts[mod+".lora_B.weight"] = z(1, l.in), z(l.out, 1)
	}

	const D = 4096
	klein := map[string]lin{
		"double_stream_modulation_img.lin": {D, 6 * D}, "double_stream_modulation_txt.lin": {D, 6 * D},
		"single_stream_modulation.lin": {D, 3 * D}, "final_layer.linear": {D, 128}, "img_in": {128, D},
		"time_in.in_layer": {256, D}, "time_in.out_layer": {D, D}, "txt_in": {3 * D, D},
	}
	for i := range 8 {
		for _, s := range []string{"img", "txt"} {
			klein[fmt.Sprintf("double_blocks.%d.%s_attn.qkv", i, s)] = lin{D, 3 * D}
			klein[fmt.Sprintf("double_blocks.%d.%s_attn.proj", i, s)] = lin{D, D}
		}
	}
	for i := range 24 {
		klein[fmt.Sprintf("single_blocks.%d.linear1", i)] = lin{D, 9 * D}
		klein[fmt.Sprintf("single_blocks.%d.linear2", i)] = lin{4 * D, D}
	}
	wantKlein := map[string]int{ // target -> output rows
		"double_stream_modulation_img.linear": 6 * D, "double_stream_modulation_txt.linear": 6 * D,
		"single_stream_modulation.linear": 3 * D, "proj_out": 128, "x_embedder": D,
		"time_guidance_embed.timestep_embedder.linear_1": D, "time_guidance_embed.timestep_embedder.linear_2": D, "context_embedder": D,
	}
	for i := range 8 {
		p := fmt.Sprintf("transformer_blocks.%d.attn.", i)
		for _, n := range []string{"to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"} {
			wantKlein[p+n] = D
		}
	}
	for i := range 24 {
		p := fmt.Sprintf("single_transformer_blocks.%d.attn.", i)
		wantKlein[p+"to_qkv_mlp_proj"], wantKlein[p+"to_out"] = 9*D, D
	}

	const Q = 3072
	qwen := map[string]lin{}
	wantQwen := map[string]int{}
	for i := range 60 {
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		for n, l := range map[string]lin{
			"attn.to_q": {Q, Q}, "attn.to_k": {Q, Q}, "attn.to_v": {Q, Q}, "attn.to_out.0": {Q, Q},
			"attn.add_q_proj": {Q, Q}, "attn.add_k_proj": {Q, Q}, "attn.add_v_proj": {Q, Q}, "attn.to_add_out": {Q, Q},
			"img_mlp.net.0.proj": {Q, 4 * Q}, "img_mlp.net.2": {4 * Q, Q}, "txt_mlp.net.0.proj": {Q, 4 * Q}, "txt_mlp.net.2": {4 * Q, Q},
			"img_mod.1": {Q, 6 * Q}, "txt_mod.1": {Q, 6 * Q},
		} {
			qwen[p+n] = l
			wantQwen[p+qwenEditBlock[n]] = l.out
		}
	}

	check := func(name string, ad *FluxLoRA, err error, want map[string]int) {
		t.Helper()
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(ad.Skipped) > 0 || len(ad.Redundant) > 0 {
			t.Errorf("%s: skipped %v, redundant %v", name, ad.Skipped, ad.Redundant)
		}
		if got := slices.Sorted(maps.Keys(ad.Modules)); !slices.Equal(got, slices.Sorted(maps.Keys(want))) {
			t.Errorf("%s: %d modules, want %d", name, len(got), len(want))
		}
		for m, rows := range want {
			if a := ad.Modules[m]; a != nil && a.B.Dim(0) != rows {
				t.Errorf("%s: %s has %d output rows, want %d", name, m, a.B.Dim(0), rows)
			}
		}
	}
	for _, prefix := range []string{"base_model.model.", "diffusion_model."} {
		ts := map[string]*tensor.Tensor{}
		for m, l := range klein {
			add(ts, prefix+m, l)
		}
		if len(ts) != 176 {
			t.Fatalf("klein 9B try-on LoRA: %d tensors, the file has 176", len(ts))
		}
		ad, err := ParseFlux2LoRA(ts, nil)
		check("klein 9B "+prefix, ad, err, wantKlein)
	}
	ts := map[string]*tensor.Tensor{}
	for m, l := range qwen {
		add(ts, "diffusion_model."+m, l)
	}
	if len(ts) != 1680 {
		t.Fatalf("Qwen try-on LoRA: %d tensors, the file has 1680", len(ts))
	}
	ad, err := ParseQwenImageEditLoRA(ts, nil)
	check("Qwen-Image-Edit", ad, err, wantQwen)
}
