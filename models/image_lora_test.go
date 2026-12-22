package models

import (
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Z-Image, FLUX 3 and Qwen-Image 2.1 LoRA key names in the layouts seen on
// the Hub map onto the diffusers linears (fused ones split, a redundant
// fused copy next to split keys dropped, the FLUX 3 final modulation's B
// halves swapped, weight-difference extracts refused).
func TestImageLoRAKeys(t *testing.T) {
	type tc struct {
		arch loraArch
		key  string
		want []string
	}
	cases := []tc{
		// Z-Image: ai-toolkit (tarn59/pixel_art_style_lora_z_image_turbo, ...)
		{zImageArch, "diffusion_model.layers.3.attention.to_out.0.lora_A.weight", []string{"layers.3.attention.to_out.0"}},
		{zImageArch, "diffusion_model.layers.0.adaLN_modulation.0.lora_B.weight", []string{"layers.0.adaLN_modulation.0"}},
		// kohya (bdsqlsz/qinglong_DetailedEyes_Z-Image)
		{zImageArch, "lora_unet_context_refiner_1_feed_forward_w2.lora_down.weight", []string{"context_refiner.1.feed_forward.w2"}},
		{zImageArch, "lora_unet_noise_refiner_0_attention_to_out_0.alpha", []string{"noise_refiner.0.attention.to_out.0"}},
		{zImageArch, "lora_unet_layers_29_adaLN_modulation_0.lora_up.weight", []string{"layers.29.adaLN_modulation.0"}},
		{zImageArch, "lora_unet_layers_2_attention_qkv.lora_down.weight", []string{"layers.2.attention.to_q", "layers.2.attention.to_k", "layers.2.attention.to_v"}},
		// ComfyUI / original names (…V2comfy), Anime-Z dots
		{zImageArch, "diffusion_model.layers.5.attention.out.lora_down.weight", []string{"layers.5.attention.to_out.0"}},
		{zImageArch, "diffusion_model.layers.5.attention.qkv.lora_A.weight", []string{"layers.5.attention.to_q", "layers.5.attention.to_k", "layers.5.attention.to_v"}},
		{zImageArch, "layers.1.attention.to.k.lora.down.weight", []string{"layers.1.attention.to_k"}},
		{zImageArch, "diffusion_model.x_embedder.lora_A.weight", []string{"all_x_embedder.2-1"}},
		{zImageArch, "lora_unet_all_final_layer_2-1_adaLN_modulation_1.lora_down.weight", []string{"all_final_layer.2-1.adaLN_modulation.1"}},
		{zImageArch, "transformer.cap_embedder.1.lora_A.weight", []string{"cap_embedder.1"}},
		// FLUX 3: SimpleTuner (diffusers / PEFT)
		{flux3Arch, "transformer.mode_blocks.image_cond.4.attn.to_out.0.lora_A.weight", []string{"mode_blocks.image_cond.4.attn.to_out.0"}},
		{flux3Arch, "transformer.txt_mode_blocks.0.ff.linear_in.lora_B.weight", []string{"txt_mode_blocks.0.ff.linear_in"}},
		// ai-toolkit / ComfyUI BFL names (DenRakEiw/Flux_3_klein_360_Degree)
		{flux3Arch, "diffusion_model.content_mode_blocks.image.2.q_proj.lora_A.weight", []string{"mode_blocks.image.2.attn.to_q"}},
		{flux3Arch, "diffusion_model.single_blocks.27.mlp_out.lora_B.weight", []string{"single_transformer_blocks.27.ff.linear_out"}},
		{flux3Arch, "diffusion_model.txt_mode_blocks.1.attn_out.lora_down.weight", []string{"txt_mode_blocks.1.attn.to_out.0"}},
		{flux3Arch, "diffusion_model.early_stream_modulations.image_cond.lin.lora_down.weight", []string{"early_stream_modulations.image_cond.linear"}},
		{flux3Arch, "diffusion_model.emb_in.image.lora_A.weight", []string{"x_embedders.image"}},
		{flux3Arch, "diffusion_model.ref_time_in.out_layer.lora_A.weight", []string{"target_timestep_embedder.linear_2"}},
		{flux3Arch, "diffusion_model.final_layer.image.linear.lora_A.weight", []string{"proj_out"}},
		// kohya spellings
		{flux3Arch, "lora_unet_content_mode_blocks_image_cond_0_mlp_in.lora_down.weight", []string{"mode_blocks.image_cond.0.ff.linear_in"}},
		{flux3Arch, "lora_unet_single_blocks_3_k_proj.lora_down.weight", []string{"single_transformer_blocks.3.attn.to_k"}},
		{flux3Arch, "lora_unet_single_stream_modulations_txt_lin.lora_down.weight", []string{"single_stream_modulations.txt.linear"}},
		// Qwen-Image 2.1: diffusers (Viggle, MicksHF), DiffSynth (.default.), lightx2v (lora.down)
		{qwenImage21Arch, "transformer.transformer_blocks.7.img_mlp.gate_layer.lora_A.weight", []string{"transformer_blocks.7.img_mlp.gate_layer"}},
		{qwenImage21Arch, "transformer.modulation.1.lora_A.weight", []string{"modulation.1"}},
		{qwenImage21Arch, "transformer_blocks.0.attn.to_out.0.lora_A.default.weight", []string{"transformer_blocks.0.attn.to_out.0"}},
		{qwenImage21Arch, "transformer.transformer_blocks.0.attn.to_k.lora.up.weight", []string{"transformer_blocks.0.attn.to_k"}},
		// ComfyUI / ai-toolkit (lilylilith/QI_2.1_AnyAngle): fused gate_up
		{qwenImage21Arch, "diffusion_model.transformer_blocks.31.img_mlp.gate_up.lora_A.weight", []string{"transformer_blocks.31.img_mlp.gate_layer", "transformer_blocks.31.img_mlp.proj"}},
		// kohya
		{qwenImage21Arch, "lora_unet_transformer_blocks_3_img_mlp_out.lora_down.weight", []string{"transformer_blocks.3.img_mlp.out"}},
		{qwenImage21Arch, "lora_unet_txt_in_out_layer.lora_down.weight", []string{"txt_in.out_layer"}},
		{qwenImage21Arch, "lora_unet_time_text_embed_timestep_embedder_linear_1.alpha", []string{"time_text_embed.timestep_embedder.linear_1"}},
	}
	for _, c := range cases {
		mod, _, kohya, ok := splitLoRAKeyRaw(c.key)
		if !ok {
			t.Errorf("%s: not a LoRA key", c.key)
			continue
		}
		if kohya {
			mod = c.arch.kohya(mod)
		}
		if got, _ := c.arch.targets(mod); !slices.Equal(got, c.want) {
			t.Errorf("%s %s: %v, want %v", c.arch.name, c.key, got, c.want)
		}
	}
	for _, c := range []tc{{zImageArch, "layers.0.attention.norm_q", nil}, {flux3Arch, "double_blocks.0.img_attn.qkv", nil},
		{qwenImage21Arch, "transformer_blocks.0.attn.add_q_proj", nil}, {qwenImage21Arch, "transformer_blocks.0.txt_mlp.net.0.proj", nil}} {
		if got, _ := c.arch.targets(c.key); got != nil {
			t.Errorf("%s %s: %v, want no target", c.arch.name, c.key, got)
		}
	}

	cpu := device.CPU()
	ramp := func(rows, cols int) *tensor.Tensor {
		v := make([]float32, rows*cols)
		for i := range v {
			v[i] = float32(i)
		}
		x, _ := tensor.New(v, []int{rows, cols}, cpu)
		return x
	}
	z := func(dims ...int) *tensor.Tensor {
		x, _ := tensor.Zeros(dtype.F32, dims, cpu)
		return x
	}
	// A fused qkv next to its split keys (Anime-Z) is dropped; on its own it
	// splits in thirds.
	ad, err := ParseZImageLoRA(map[string]*tensor.Tensor{
		"layers.0.attention.qkv.lora.down.weight": z(2, 4), "layers.0.attention.qkv.lora.up.weight": ramp(12, 2),
		"layers.0.attention.to.q.lora.down.weight": z(2, 4), "layers.0.attention.to.q.lora.up.weight": z(4, 2),
		"layers.1.attention.qkv.lora.down.weight": z(2, 4), "layers.1.attention.qkv.lora.up.weight": ramp(12, 2),
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if b := tensor.MustSlice[float32](ad.Modules["layers.0.attention.to_q"].B); b[1] != 0 {
		t.Errorf("layers.0 to_q took the fused copy: %v", b)
	}
	if ad.Modules["layers.0.attention.to_k"] != nil || !slices.Equal(ad.Redundant, []string{"layers.0.attention.qkv"}) {
		t.Errorf("redundant fused qkv applied: %v", ad.Redundant)
	}
	if b := tensor.MustSlice[float32](ad.Modules["layers.1.attention.to_v"].B); b[0] != 16 {
		t.Errorf("layers.1 to_v B starts %v, want the last third (16)", b[0])
	}
	// Qwen-Image gate_up: gate rows first.
	ad, err = ParseQwenImage21LoRA(map[string]*tensor.Tensor{
		"diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight": z(1, 4), "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight": ramp(8, 1),
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if g, p := tensor.MustSlice[float32](ad.Modules["transformer_blocks.0.img_mlp.gate_layer"].B), tensor.MustSlice[float32](ad.Modules["transformer_blocks.0.img_mlp.proj"].B); !slices.Equal(g, []float32{0, 1, 2, 3}) || !slices.Equal(p, []float32{4, 5, 6, 7}) {
		t.Errorf("gate_up split: gate %v, proj %v", g, p)
	}
	// FLUX 3 final modulation: [shift, scale] → [scale, shift].
	ad, err = ParseFlux3LoRA(map[string]*tensor.Tensor{
		"diffusion_model.final_layer.image.adaLN_modulation.1.lora_A.weight": z(1, 4), "diffusion_model.final_layer.image.adaLN_modulation.1.lora_B.weight": ramp(8, 1),
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := tensor.MustSlice[float32](ad.Modules["norm_out.linear"].B); !slices.Equal(got, []float32{4, 5, 6, 7, 0, 1, 2, 3}) {
		t.Errorf("final modulation B %v, want the halves swapped", got)
	}
	for _, key := range []string{"diffusion_model.content_mode_blocks.image.0.norm.key_norm.diff", "delta.single_blocks.0.norm.query_norm.scale",
		"diffusion_model.ref_time_in.in_layer.set_weight"} {
		if _, err := ParseFlux3LoRA(map[string]*tensor.Tensor{key: z(2)}, nil); err == nil || !strings.Contains(err.Error(), "weight-difference") {
			t.Errorf("%s: %v, want a weight-difference refusal", key, err)
		}
	}
	if _, err := ParseQwenImage21LoRA(map[string]*tensor.Tensor{"diffusion_model.transformer_blocks.0.attn.to_k.dora_scale": z(4, 1)}, nil); err == nil {
		t.Error("a DoRA file was accepted")
	}
}

// Each LoRA layout of scripts/verify/ref_image_lora.py on the tiny Z-Image,
// FLUX 3 and Qwen-Image 2.1 transformers at strength 0.7: every linear's
// output on two probe rows = diffusers' (lora_state_dict + load_lora_adapter
// + fuse_lora; hand-merged for the layouts diffusers does not convert),
// CPU and WebGPU. ClearLoRAs drops them all.
func TestImageLoRAMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("../diffusion/testdata/image-lora/")
	type model interface {
		ApplyLoRA(*FluxLoRA, float32) error
		ClearLoRAs()
		loraLinears() map[string]*nn.Linear
	}
	type lcase struct {
		model, file string
		load        func(string) (*FluxLoRA, error)
		tr          func(device.Device) (model, error)
	}
	var cases []lcase
	zi := func(d device.Device) (model, error) {
		return LoadZImageTransformer(testfix.Path("../diffusion/testdata/zimage-tiny-pipe/transformer"), d)
	}
	f3 := func(d device.Device) (model, error) {
		return LoadFlux3Transformer(testfix.Path("../diffusion/testdata/flux3-tiny-pipe/transformer"), d)
	}
	qi := func(d device.Device) (model, error) {
		return LoadQwenImage21Transformer(testfix.Path("../diffusion/testdata/qwenimage21-tiny-pipe/transformer"), d)
	}
	for _, c := range []string{"peft", "kohya", "comfy"} {
		cases = append(cases, lcase{"zimage", c, LoadZImageLoRA, zi}, lcase{"qwen", c, LoadQwenImage21LoRA, qi})
	}
	for _, c := range []string{"peft", "bfl"} {
		cases = append(cases, lcase{"flux3", c, LoadFlux3LoRA, f3})
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		for _, c := range cases {
			t.Run(dev.String()+"/"+c.model+"."+c.file, func(t *testing.T) {
				ad, err := c.load(dir + c.model + "." + c.file + ".safetensors")
				if err != nil {
					t.Fatal(err)
				}
				f, err := os.Open(dir + c.model + "." + c.file + ".ref.safetensors")
				if err != nil {
					t.Fatal(err)
				}
				defer f.Close()
				ref, _, err := safetensors.Load(f, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				m, err := c.tr(dev)
				if err != nil {
					t.Fatal(err)
				}
				if err := m.ApplyLoRA(ad, 0.7); err != nil {
					t.Fatal(err)
				}
				lins, worst, n := m.loraLinears(), 0.0, 0
				for name, l := range lins {
					x, y := ref[name+".x"], ref[name+".y"]
					if x == nil {
						t.Errorf("%s: no reference", name)
						continue
					}
					xd, err := x.To(dev)
					if err != nil {
						t.Fatal(err)
					}
					got, err := l.Forward(xd)
					if err != nil {
						t.Fatal(err)
					}
					if got, err = got.To(device.CPU()); err != nil {
						t.Fatal(err)
					}
					g, w := tensor.MustSlice[float32](got), tensor.MustSlice[float32](y)
					md, ma := 0.0, 1.0
					for i := range w {
						md, ma = max(md, math.Abs(float64(g[i]-w[i]))), max(ma, math.Abs(float64(w[i])))
					}
					if md/ma > 2e-6 {
						t.Errorf("%s: differs by %.3g (max |y| %.3g)", name, md, ma)
					}
					worst, n = max(worst, md/ma), n+1
				}
				t.Logf("%d modules adapted, %d linears within %.3g (relative) of diffusers", len(ad.Modules), n, worst)
				m.ClearLoRAs()
				for name, l := range m.loraLinears() {
					if l.LoRA != nil {
						t.Errorf("%s: LoRA left after ClearLoRAs", name)
					}
				}
			})
		}
	}
}

// TestParseQwenImageEditLoRANames maps Qwen-Image LoRA names (diffusers,
// ComfyUI's diffusion_model. prefix, kohya's lora_unet_) onto the
// FluxTransformer names the Edit transformer loads under.
func TestParseQwenImageEditLoRANames(t *testing.T) {
	w := func(r, c int) *tensor.Tensor { x, _ := tensor.Zeros(dtype.F32, []int{r, c}, device.CPU()); return x }
	ad, err := ParseQwenImageEditLoRA(map[string]*tensor.Tensor{
		"transformer_blocks.0.img_mlp.net.0.proj.lora_down.weight":         w(2, 4),
		"transformer_blocks.0.img_mlp.net.0.proj.lora_up.weight":           w(8, 2),
		"diffusion_model.transformer_blocks.1.txt_mlp.net.2.lora_A.weight": w(2, 8),
		"diffusion_model.transformer_blocks.1.txt_mlp.net.2.lora_B.weight": w(4, 2),
		"lora_unet_transformer_blocks_2_img_mod_1.lora_down.weight":        w(2, 4),
		"lora_unet_transformer_blocks_2_img_mod_1.lora_up.weight":          w(24, 2),
		"lora_unet_transformer_blocks_3_attn_to_add_out.lora_down.weight":  w(2, 4),
		"lora_unet_transformer_blocks_3_attn_to_add_out.lora_up.weight":    w(4, 2),
		"transformer.img_in.lora_A.weight":                                 w(2, 4),
		"transformer.img_in.lora_B.weight":                                 w(4, 2),
		"transformer_blocks.4.txt_mod.1.lora_down.weight":                  w(2, 4),
		"transformer_blocks.4.txt_mod.1.lora_up.weight":                    w(24, 2),
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range []string{"transformer_blocks.0.ff.net.0.proj", "transformer_blocks.1.ff_context.net.2",
		"transformer_blocks.2.norm1.linear", "transformer_blocks.3.attn.to_add_out", "x_embedder",
		"transformer_blocks.4.norm1_context.linear"} {
		if ad.Modules[m] == nil {
			var got []string
			for k := range ad.Modules {
				got = append(got, k)
			}
			t.Errorf("no module %s (got %v, skipped %v)", m, got, ad.Skipped)
		}
	}
}
