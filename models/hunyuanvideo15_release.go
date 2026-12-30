package models

import (
	"fmt"
	"strconv"

	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// hv15FromReleaseNames renames a release-layout HunyuanVideo 1.5
// transformer (HunyuanVideo_1_5_DiffusionTransformer: double_blocks,
// txt_in, final_layer, ...) to diffusers' names, as diffusers'
// convert_hunyuan_video1_5_to_diffusers.py does: the token refiner's fused
// qkv split in three and the final modulation's (shift, scale) halves
// swapped to (scale, shift).
func hv15FromReleaseNames(hf map[string]*tensor.Tensor, cfg HunyuanVideo15Config) (map[string]*tensor.Tensor, error) {
	out := make(map[string]*tensor.Tensor, len(hf)+8)
	D := cfg.Heads * cfg.HeadDim
	var err error
	mv := func(from, to string) {
		for _, s := range []string{".weight", ".bias"} {
			if t, ok := hf[from+s]; ok {
				out[to+s] = t
				delete(hf, from+s)
			}
		}
	}
	split := func(from string, to [3]string) {
		for _, s := range []string{".weight", ".bias"} {
			t, ok := hf[from+s]
			if !ok || err != nil {
				continue
			}
			if t.Dim(0) != 3*D {
				err = fmt.Errorf("hunyuanvideo15: %s%s of %v, want %d rows", from, s, t.Shape(), 3*D)
				return
			}
			for i, n := range to {
				if out[n+s], err = narrowContig(t, 0, i*D, D); err != nil {
					return
				}
			}
			delete(hf, from+s)
		}
	}
	mv("time_in.mlp.0", "time_embed.timestep_embedder.linear_1")
	mv("time_in.mlp.2", "time_embed.timestep_embedder.linear_2")
	mv("time_r_in.mlp.0", "time_embed.timestep_embedder_r.linear_1")
	mv("time_r_in.mlp.2", "time_embed.timestep_embedder_r.linear_2")
	mv("txt_in.t_embedder.mlp.0", "context_embedder.time_text_embed.timestep_embedder.linear_1")
	mv("txt_in.t_embedder.mlp.2", "context_embedder.time_text_embed.timestep_embedder.linear_2")
	mv("txt_in.c_embedder.linear_1", "context_embedder.time_text_embed.text_embedder.linear_1")
	mv("txt_in.c_embedder.linear_2", "context_embedder.time_text_embed.text_embedder.linear_2")
	mv("txt_in.input_embedder", "context_embedder.proj_in")
	for i := range cfg.RefinerLayers {
		o := "txt_in.individual_token_refiner.blocks." + strconv.Itoa(i) + "."
		n := "context_embedder.token_refiner.refiner_blocks." + strconv.Itoa(i) + "."
		mv(o+"norm1", n+"norm1")
		mv(o+"norm2", n+"norm2")
		split(o+"self_attn_qkv", [3]string{n + "attn.to_q", n + "attn.to_k", n + "attn.to_v"})
		mv(o+"self_attn_proj", n+"attn.to_out.0")
		mv(o+"mlp.fc1", n+"ff.net.0.proj")
		mv(o+"mlp.fc2", n+"ff.net.2")
		mv(o+"adaLN_modulation.1", n+"norm_out.linear")
	}
	mv("byt5_in.layernorm", "context_embedder_2.norm")
	mv("byt5_in.fc1", "context_embedder_2.linear_1")
	mv("byt5_in.fc2", "context_embedder_2.linear_2")
	mv("byt5_in.fc3", "context_embedder_2.linear_3")
	mv("vision_in.proj.0", "image_embedder.norm_in")
	mv("vision_in.proj.1", "image_embedder.linear_1")
	mv("vision_in.proj.3", "image_embedder.linear_2")
	mv("vision_in.proj.4", "image_embedder.norm_out")
	mv("img_in.proj", "x_embedder.proj")
	mv("cond_type_embedding", "cond_type_embed")
	for i := range cfg.Layers {
		o := "double_blocks." + strconv.Itoa(i) + "."
		n := "transformer_blocks." + strconv.Itoa(i) + "."
		for _, r := range [][2]string{
			{"img_mod.linear", "norm1.linear"}, {"txt_mod.linear", "norm1_context.linear"},
			{"img_attn_q", "attn.to_q"}, {"img_attn_k", "attn.to_k"}, {"img_attn_v", "attn.to_v"},
			{"img_attn_q_norm", "attn.norm_q"}, {"img_attn_k_norm", "attn.norm_k"}, {"img_attn_proj", "attn.to_out.0"},
			{"txt_attn_q", "attn.add_q_proj"}, {"txt_attn_k", "attn.add_k_proj"}, {"txt_attn_v", "attn.add_v_proj"},
			{"txt_attn_q_norm", "attn.norm_added_q"}, {"txt_attn_k_norm", "attn.norm_added_k"},
			{"txt_attn_proj", "attn.to_add_out"},
			{"img_mlp.fc1", "ff.net.0.proj"}, {"img_mlp.fc2", "ff.net.2"},
			{"txt_mlp.fc1", "ff_context.net.0.proj"}, {"txt_mlp.fc2", "ff_context.net.2"},
		} {
			mv(o+r[0], n+r[1])
		}
	}
	for _, s := range []string{".weight", ".bias"} {
		t, ok := hf["final_layer.adaLN_modulation.1"+s]
		if !ok || err != nil {
			continue
		}
		if t.Dim(0) != 2*D {
			return nil, fmt.Errorf("hunyuanvideo15: final_layer.adaLN_modulation.1%s of %v", s, t.Shape())
		}
		var shift, scale *tensor.Tensor
		if shift, err = narrowContig(t, 0, 0, D); err != nil {
			break
		}
		if scale, err = narrowContig(t, 0, D, D); err != nil {
			break
		}
		if out["norm_out.linear"+s], err = ops.Concat([]*tensor.Tensor{scale, shift}, 0); err != nil {
			break
		}
		delete(hf, "final_layer.adaLN_modulation.1"+s)
	}
	mv("final_layer.linear", "proj_out")
	if err != nil {
		return nil, err
	}
	for k := range hf {
		return nil, fmt.Errorf("hunyuanvideo15: release tensor %s has no diffusers name", k)
	}
	return out, nil
}
