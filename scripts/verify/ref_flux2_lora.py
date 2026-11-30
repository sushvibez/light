#!/usr/bin/env python3
"""FLUX.2 LoRA references for diffusion/flux2_lora_test.go.

    python -I scripts/verify/ref_flux2_lora.py diffusion/testdata/flux2-tiny-pipe \\
        diffusion/testdata/flux2-tiny-lora diffusion/testdata/flux2-tiny-lora.json

On the tiny Flux2KleinPipeline (ref_flux2_pipe.py) writes random LoRAs in
the layouts that circulate for FLUX.2 klein / dev, and the images diffusers
makes with each (load_lora_weights + fuse_lora at the strength) on the same
latents, 32 x 32, 2 steps, CFG 3:
  peft.safetensors   diffusers / PEFT names, every linear kind, rank 2,
                     lora_alpha 3 + alpha_pattern {proj_out: 5} in the
                     lora_adapter_metadata header
  bfl.safetensors    ai-toolkit / ComfyUI: diffusion_model.double_blocks.0.
                     img_attn.qkv ... single_blocks.0.linear1, the top-level
                     BFL linears, rank 3, no alpha (the layout of e.g.
                     reverentelusarca/flux2-klein-9b-4b-scribbly-doodle-lora)
  kohya.safetensors  lora_unet_double_blocks_0_img_attn_qkv ... lora_down /
                     lora_up + alpha (rank 4, alpha 2)
plus PEFT on the transformer rounded to BF16 ("peft_bf16": what 16-bit
storage holds) and on an FP8 copy of it (transformer-fp8/, 2-D weights
float8_e4m3fn; "peft_fp8"), and PEFT at 0.7 stacked with kohya at 0.5
(set_adapters, unfused). final_layer.adaLN_modulation.1 is left out of the
BFL file: diffusers maps it without swapping [shift, scale], Light swaps
as the base checkpoint conversion does.
"""
import json, os, shutil, sys
import torch
from diffusers import Flux2KleinPipeline
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from safetensors.torch import save_file, load_file
from transformers import AutoTokenizer

pipe_dir, out_dir, out_json = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
tok = AutoTokenizer.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="tokenizer")
prompt, H, W, steps, max_len, layers, cfg = "a red cube on a blue table", 32, 32, 2, 40, (1, 2, 3), 3.0
S = 0.7  # strength
torch.manual_seed(21)
latents = torch.randn(1, 16, 8, 8)


def load():
    return Flux2KleinPipeline.from_pretrained(pipe_dir, tokenizer=tok, torch_dtype=torch.float32)


def run(pipe):
    with torch.no_grad():
        return pipe(prompt=prompt, height=H, width=W, num_inference_steps=steps, guidance_scale=cfg, latents=latents.clone(),
                    max_sequence_length=max_len, text_encoder_out_layers=layers, output_type="pt").images


pipe = load()
tr = pipe.transformer
D = tr.config.num_attention_heads * tr.config.attention_head_dim
M = int(D * tr.config.mlp_ratio)
r = lambda a: [round(v, 7) for v in a.flatten().tolist()]
out = {"prompt": prompt, "height": H, "width": W, "steps": steps, "max_seq_len": max_len, "layers": list(layers),
       "guidance": cfg, "strength": S, "latents": r(latents), "latents_shape": list(latents.shape), "base": r(run(pipe))}

# 1. diffusers / PEFT with metadata
target = (r".*(attn\.to_q|attn\.to_k|attn\.to_v|attn\.to_out\.0|add_[qkv]_proj|to_add_out|linear_in|linear_out|to_qkv_mlp_proj"
          r"|single_transformer_blocks\.\d+\.attn\.to_out|x_embedder|context_embedder|timestep_embedder\.linear_[12]"
          r"|modulation_img\.linear|modulation_txt\.linear|single_stream_modulation\.linear|norm_out\.linear|proj_out)$")
torch.manual_seed(22)
tr.add_adapter(LoraConfig(r=2, lora_alpha=3, alpha_pattern={"proj_out": 5}, init_lora_weights=True, target_modules=target))
with torch.no_grad():
    for n, p in tr.named_parameters():
        if "lora_" in n:
            p.copy_(0.3 * torch.randn_like(p))
sd = get_peft_model_state_dict(tr)
meta = tr.peft_config["default"].to_dict()
Flux2KleinPipeline.save_lora_weights(out_dir, transformer_lora_layers=sd, weight_name="peft.safetensors",
                                     transformer_lora_adapter_metadata=meta)
out["peft_modules"] = len(sd) // 2
del pipe, tr


def fused(path, base=None):
    pipe = load()
    if base is not None:
        base(pipe.transformer)
    pipe.load_lora_weights(path)
    pipe.fuse_lora(lora_scale=S)
    return r(run(pipe))


out["peft"] = fused(os.path.join(out_dir, "peft.safetensors"))

# 2. ai-toolkit / ComfyUI (BFL names), no alpha
torch.manual_seed(23)
rk = 3
bfl = {}
def lora(name, din, dout, store):
    store[f"{name}.lora_A.weight"] = 0.3 * torch.randn(rk, din)
    store[f"{name}.lora_B.weight"] = 0.3 * torch.randn(dout, rk)
for s in ("img", "txt"):
    lora(f"diffusion_model.double_blocks.0.{s}_attn.qkv", D, 3 * D, bfl)
    lora(f"diffusion_model.double_blocks.0.{s}_attn.proj", D, D, bfl)
    lora(f"diffusion_model.double_blocks.0.{s}_mlp.0", D, 2 * M, bfl)
    lora(f"diffusion_model.double_blocks.0.{s}_mlp.2", M, D, bfl)
lora("diffusion_model.single_blocks.0.linear1", D, 3 * D + 2 * M, bfl)
lora("diffusion_model.single_blocks.0.linear2", D + M, D, bfl)
cfgj = json.load(open(os.path.join(pipe_dir, "transformer", "config.json")))
lora("diffusion_model.img_in", cfgj["in_channels"], D, bfl)
lora("diffusion_model.txt_in", cfgj["joint_attention_dim"], D, bfl)
lora("diffusion_model.time_in.in_layer", 256, D, bfl)
lora("diffusion_model.time_in.out_layer", D, D, bfl)
lora("diffusion_model.double_stream_modulation_img.lin", D, 6 * D, bfl)
lora("diffusion_model.double_stream_modulation_txt.lin", D, 6 * D, bfl)
lora("diffusion_model.single_stream_modulation.lin", D, 3 * D, bfl)
lora("diffusion_model.final_layer.linear", D, cfgj["in_channels"], bfl)
save_file({k: v.contiguous() for k, v in bfl.items()}, os.path.join(out_dir, "bfl.safetensors"), metadata={"format": "pt"})
out["bfl"] = fused(os.path.join(out_dir, "bfl.safetensors"))

# 3. kohya: lora_down / lora_up + alpha
torch.manual_seed(24)
ko = {}
def klora(name, din, dout):
    ko[f"lora_unet_{name}.lora_down.weight"] = 0.3 * torch.randn(4, din)
    ko[f"lora_unet_{name}.lora_up.weight"] = 0.3 * torch.randn(dout, 4)
    ko[f"lora_unet_{name}.alpha"] = torch.tensor(2.0)
for s in ("img", "txt"):
    klora(f"double_blocks_0_{s}_attn_qkv", D, 3 * D)
    klora(f"double_blocks_0_{s}_attn_proj", D, D)
    klora(f"double_blocks_0_{s}_mlp_0", D, 2 * M)
    klora(f"double_blocks_0_{s}_mlp_2", M, D)
klora("single_blocks_0_linear1", D, 3 * D + 2 * M)
klora("single_blocks_0_linear2", D + M, D)
klora("img_in", cfgj["in_channels"], D)
klora("txt_in", cfgj["joint_attention_dim"], D)
klora("time_in_in_layer", 256, D)
klora("time_in_out_layer", D, D)
klora("final_layer_linear", D, cfgj["in_channels"])
save_file(ko, os.path.join(out_dir, "kohya.safetensors"))
out["kohya"] = fused(os.path.join(out_dir, "kohya.safetensors"))

# 4. PEFT on a BF16-rounded / FP8 transformer
def round_linears(dt):
    def f(tr):
        with torch.no_grad():
            for n, p in tr.named_parameters():
                if p.ndim == 2:
                    p.copy_(p.to(dt).to(torch.float32))
    return f
out["peft_bf16"] = fused(os.path.join(out_dir, "peft.safetensors"), round_linears(torch.bfloat16))
out["peft_fp8"] = fused(os.path.join(out_dir, "peft.safetensors"), round_linears(torch.float8_e4m3fn))
fdir = os.path.join(out_dir, "transformer-fp8")
os.makedirs(fdir, exist_ok=True)
src = load_file(os.path.join(pipe_dir, "transformer", "diffusion_pytorch_model.safetensors"))
save_file({k: (v.to(torch.float8_e4m3fn) if v.ndim == 2 else v) for k, v in src.items()},
          os.path.join(fdir, "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
shutil.copy(os.path.join(pipe_dir, "transformer", "config.json"), fdir)

# 5. two adapters: PEFT at 0.7 + kohya at 0.5
pipe = load()
pipe.load_lora_weights(os.path.join(out_dir, "peft.safetensors"), adapter_name="first")
pipe.load_lora_weights(os.path.join(out_dir, "kohya.safetensors"), adapter_name="second")
pipe.set_adapters(["first", "second"], [0.7, 0.5])
out["stack"] = r(run(pipe))

json.dump(out, open(out_json, "w"))
print("wrote", out_dir, out_json, {k: len(v) for k, v in out.items() if isinstance(v, list)})
