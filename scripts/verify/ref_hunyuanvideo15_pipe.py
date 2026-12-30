#!/usr/bin/env python3
"""diffusers' HunyuanVideo15Pipeline and HunyuanVideo15ImageToVideoPipeline
(0.42) built from tiny random parts, for diffusion/hunyuanvideo15_test.go.
The Qwen tokenizer is the cached real one (Qwen-Image-Edit-2509's
processor) with HunyuanVideo 1.5's chat template; the Qwen2.5-VL text model
(4 layers, F16 weights run at F32), ByT5, SigLIP, transformer and VAE are
tiny and random (the VAE is the models package's tiny one). The VAE tiles
at 64 pixels. Cases: text to video with
quoted glyph text (guidance 1); text to video with guidance 3 (negative
""); image to video with a meanflow transformer at the pipeline's own size
for the image. 3 steps, 9 frames, given noise.
    python scripts/verify/ref_hunyuanvideo15_pipe.py
"""
import glob, json, os, shutil
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import (ByT5Tokenizer, Qwen2_5_VLTextConfig, Qwen2_5_VLTextModel, Qwen2TokenizerFast,
                          SiglipImageProcessor, SiglipVisionConfig, SiglipVisionModel, T5Config, T5EncoderModel)
from diffusers import (AutoencoderKLHunyuanVideo15, ClassifierFreeGuidance, FlowMatchEulerDiscreteScheduler,
                       HunyuanVideo15ImageToVideoPipeline, HunyuanVideo15Pipeline, HunyuanVideo15Transformer3DModel)
from diffusers.models.transformers.transformer_hunyuan_video15 import HunyuanVideo15ByT5TextProjection

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..", "..")
out = os.path.join(root, "diffusion", "testdata", "hunyuanvideo15-tiny-pipe")
hub = os.path.expanduser("~/.cache/huggingface/hub")
qproc = glob.glob(os.path.join(hub, "models--Qwen--Qwen-Image-Edit-2509", "snapshots", "*", "processor"))[0]
shutil.rmtree(out, ignore_errors=True)
torch.manual_seed(0)
TEMPLATE = ("{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def rand(m, s=0.2):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * s)
    return m.float().eval()


qcfg = Qwen2_5_VLTextConfig(vocab_size=152064, hidden_size=8, intermediate_size=16, num_hidden_layers=4,
                            num_attention_heads=1, num_key_value_heads=1, max_position_embeddings=2048,
                            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0, "mrope_section": [2, 1, 1]})
qwen = rand(Qwen2_5_VLTextModel(qcfg), 0.5)
qwen.half().save_pretrained(os.path.join(out, "text_encoder"), safe_serialization=True)
qwen = Qwen2_5_VLTextModel.from_pretrained(os.path.join(out, "text_encoder"), torch_dtype=torch.float32).eval()
tok = Qwen2TokenizerFast.from_pretrained(qproc)
tok.chat_template = TEMPLATE
b5tok = ByT5Tokenizer()
b5 = rand(T5EncoderModel(T5Config(vocab_size=384, d_model=10, d_kv=4, d_ff=16, num_layers=2, num_heads=2,
                                  feed_forward_proj="gated-gelu", relative_attention_num_buckets=8,
                                  relative_attention_max_distance=16)), 0.3)
sig = rand(SiglipVisionModel(SiglipVisionConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                                num_attention_heads=2, image_size=384, patch_size=14)), 0.1)
fe = SiglipImageProcessor(size={"height": 384, "width": 384}, resample=3, image_mean=[0.5] * 3, image_std=[0.5] * 3)
cfg = dict(in_channels=9, out_channels=4, num_attention_heads=2, attention_head_dim=8, num_layers=2, num_refiner_layers=1,
           mlp_ratio=2.0, text_embed_dim=8, text_embed_2_dim=10, image_embed_dim=8, rope_axes_dim=(2, 2, 4), target_size=64)


def tiny(**kw):
    m = HunyuanVideo15Transformer3DModel(**cfg, **kw)
    m.context_embedder_2 = HunyuanVideo15ByT5TextProjection(10, 24, 16)
    return rand(m)


tr = tiny(task_type="t2v")
trm = tiny(task_type="i2v", use_meanflow=True)
# The VAE is models/testdata/hunyuanvideo15-tiny's (scripts/verify/ref_hunyuanvideo15_tiny.py).
vae = AutoencoderKLHunyuanVideo15.from_pretrained(os.path.join(root, "models", "testdata", "hunyuanvideo15-tiny", "vae")).float().eval()
vae.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64, tile_latent_min_height=4, tile_latent_min_width=4)
sched = FlowMatchEulerDiscreteScheduler(shift=5.0)
for name, m in [("transformer", tr), ("transformer_meanflow", trm), ("text_encoder_2", b5), ("image_encoder", sig)]:
    m.save_pretrained(os.path.join(out, name), safe_serialization=True)
# The release's image_encoder (transformers 4.57) names its tensors vision_model.*.
sf = os.path.join(out, "image_encoder", "model.safetensors")
save_file({"vision_model." + k: v.contiguous() for k, v in sig.state_dict().items()}, sf, metadata={"format": "pt"})
sched.save_pretrained(os.path.join(out, "scheduler"))
b5tok.save_pretrained(os.path.join(out, "tokenizer_2"))
fe.save_pretrained(os.path.join(out, "feature_extractor"))


def guider(g):
    return ClassifierFreeGuidance(guidance_scale=g)


refs, meta = {}, {"frames": 9, "steps": 3, "cases": []}
image = Image.open(os.path.join(root, "diffusion", "testdata", "edit-a.png")).convert("RGB")
cases = [("t2v_glyph", 'A neon sign reads "OPEN 24h" above a rainy street', None, 1.0, 64, 96),
         ("t2v_cfg", "a red fox walks through deep snow", None, 3.0, 64, 80),
         ("i2v", "the fox turns its head", image, 1.0, 0, 0)]
for name, prompt, img, g, H, W in cases:
    if img is None:
        pipe = HunyuanVideo15Pipeline(text_encoder=qwen, tokenizer=tok, transformer=tr, vae=vae, scheduler=sched,
                                      text_encoder_2=b5, tokenizer_2=b5tok, guider=guider(g))
    else:
        pipe = HunyuanVideo15ImageToVideoPipeline(text_encoder=qwen, tokenizer=tok, transformer=trm, vae=vae,
                                                  scheduler=sched, text_encoder_2=b5, tokenizer_2=b5tok, guider=guider(g),
                                                  image_encoder=sig, feature_extractor=fe)
        H, W = pipe.video_processor.calculate_default_height_width(img.size[1], img.size[0], 64)
    noise = torch.randn(1, 4, 3, H // 16, W // 16)
    with torch.no_grad():
        pe, pm, pe2, pm2 = pipe.encode_prompt(prompt, device="cpu", dtype=torch.float32)
        size = {} if img is not None else {"height": H, "width": W}
        lat = pipe(prompt=prompt, image=img, num_frames=9, num_inference_steps=3, latents=noise, output_type="latent",
                   return_dict=False, **size)[0] if img is not None else \
            pipe(prompt=prompt, num_frames=9, num_inference_steps=3, latents=noise, output_type="latent",
                 return_dict=False, **size)[0]
        video = vae.decode(lat / vae.config.scaling_factor).sample
    n = int(pm.sum())
    refs[name + "_text"] = pe[:, :n].contiguous()
    n2 = int(pm2.sum())
    if n2:
        refs[name + "_text2"] = pe2[:, :n2].contiguous()
    refs.update({name + "_noise": noise, name + "_latents": lat.contiguous(), name + "_video": video.contiguous()})
    meta["cases"].append({"name": name, "prompt": prompt, "image": img is not None, "guidance": g, "width": W, "height": H,
                          "text_tokens": n, "glyph_tokens": n2})
    print(name, tuple(lat.shape), tuple(video.shape), "tokens", n, n2)
save_file(refs, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"), indent=1)
json.dump({"_class_name": "HunyuanVideo15Pipeline"}, open(os.path.join(out, "model_index.json"), "w"))
os.makedirs(os.path.join(out, "i2v"))
json.dump({"_class_name": "HunyuanVideo15ImageToVideoPipeline"}, open(os.path.join(out, "i2v", "model_index.json"), "w"))
