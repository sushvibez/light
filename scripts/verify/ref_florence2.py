#!/usr/bin/env python3
"""Tiny Florence-2 reference (transformers' Florence2ForConditionalGeneration,
CPU, F32) for models/florence2_test.go.

    python -I scripts/verify/ref_florence2.py <out_dir>

Builds Florence-2 from transformers' own classes (models/florence2: the
DaViT vision tower, the projector and BART) with a small random config:
DaViT widths 16 / 32 / 48 / 64, depths 1 / 1 / 2 / 1, window 4 (the 6 x 6
stage is padded to 8 x 8), a 2 + 2 layer BART of width 32, 300 tokens.
Weights are seeded random with spread-out logits, rounded to F16 as the
released checkpoints are, and written in microsoft/Florence-2-base's
original layout (its remote code's names: vision_tower.convs.0.proj,
...window_attn.fn.qkv, image_projection as an (in, out) matrix,
language_model.model.*, final_logits_bias) with a config.json in that
repo's form; Light's loader also reads the transformers layout of
florence-community/Florence-2-*. The reference runs on the F16 values in
F32. Writes to <out_dir>:

  model.safetensors, config.json   the tiny model
  ref.safetensors                  rgb (a 40 x 50 image) and pixel_values
                                   (CLIPImageProcessor to 96 x 96, bicubic,
                                   ImageNet mean / std); image_features (the
                                   projector's 1 + 9 tokens); encoder (the
                                   BART encoder on [image tokens, <s> text
                                   </s>]); logits (the decoder on </s> <s>
                                   and three tokens)
  ref.json                         the prompt ids, the teacher-forced
                                   decoder ids and greedy generations (12 new
                                   tokens, forced <s> first, with and without
                                   no_repeat_ngram_size 3)
  beam.json                        beam search (generate with num_beams):
                                   per case the settings (beams,
                                   no_repeat_ngram_size, early_stopping,
                                   length_penalty, max_new_tokens, and
                                   eos_boost: a bias added to the </s> logit
                                   through an lm_head bias, so that beams
                                   finish before max_length) and the returned
                                   sequence with its score; models/testdata/
                                   florence2-beam holds it (the tiny model is
                                   rebuilt bit for bit: same seed)
"""
import json, os, re, sys

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import BartConfig, CLIPImageProcessor
from transformers.models.florence2 import Florence2Config, Florence2ForConditionalGeneration
from transformers.models.florence2.configuration_florence2 import Florence2VisionConfig

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)

V, D, IMG_TOK = 300, 32, 299
vision = dict(in_channels=3, depths=[1, 1, 2, 1], patch_size=[7, 3, 3, 3], patch_stride=[4, 2, 2, 2],
              patch_padding=[3, 1, 1, 1], patch_prenorm=[False, True, True, True], embed_dim=[16, 32, 48, 64],
              num_heads=[1, 2, 3, 4], num_groups=[1, 2, 3, 4], window_size=4, drop_path_rate=0.0,
              mlp_ratio=4.0, qkv_bias=True, projection_dim=D, max_temporal_embeddings=4,
              max_position_embeddings=8)
text = dict(vocab_size=V, d_model=D, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4,
            decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=64,
            activation_function="gelu", dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
            scale_embedding=False, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2,
            forced_bos_token_id=0, forced_eos_token_id=2, add_final_layer_norm=False, normalize_before=False)
cfg = Florence2Config(vision_config=Florence2VisionConfig(**vision), text_config=BartConfig(**text),
                      image_token_id=IMG_TOK)

torch.manual_seed(0)
model = Florence2ForConditionalGeneration(cfg).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "shared" in name or "embed" in name or "position" in name:
            p.normal_(0, 0.5)
        elif re.search(r"norm\w*\.weight$", name):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif p.dim() == 1:
            p.normal_(0, 0.1)
        elif p.dim() == 2:
            p.normal_(0, 0.15)
        # depthwise / patch convolutions keep PyTorch's default init


def to_microsoft(sd):
    """transformers' Florence-2 names -> microsoft/Florence-2's remote code."""
    out = {}
    for k, v in sd.items():
        if k == "lm_head.weight" or k.endswith("embed_tokens.weight"):
            continue  # tied to language_model.model.shared
        k = k.removeprefix("model.")
        if k.startswith("vision_tower."):
            k = re.sub(r"(convs\.\d+)\.conv\.", r"\1.proj.", k)
            k = re.sub(r"\.(conv[12])\.", r".\1.fn.dw.", k)
            k = re.sub(r"spatial_block\.norm1\.", "spatial_block.window_attn.norm.", k)
            k = re.sub(r"channel_block\.norm1\.", "channel_block.channel_attn.norm.", k)
            k = re.sub(r"\.(window_attn|channel_attn)\.(qkv|proj)\.", r".\1.fn.\2.", k)
            k = re.sub(r"\.norm2\.", ".ffn.norm.", k)
            k = re.sub(r"\.ffn\.(fc[12])\.", r".ffn.fn.net.\1.", k)
        elif k.startswith("multi_modal_projector."):
            k = k.removeprefix("multi_modal_projector.")
            k = k.replace("image_position_embed.", "image_pos_embed.")
            if k == "image_projection.weight":
                k, v = "image_projection", v.t()
        elif k.startswith("language_model."):
            k = "language_model.model." + k.removeprefix("language_model.")
        out[k] = v.contiguous()
    out["language_model.final_logits_bias"] = torch.zeros(1, V)
    return out


# Round to F16 (the released dtype) and run the reference on those values.
sd = {k: v.half().float() if v.is_floating_point() else v for k, v in model.state_dict().items()}
model.load_state_dict(sd)
ms = {k: v.half() for k, v in to_microsoft(sd).items()}
save_file(ms, os.path.join(out_dir, "model.safetensors"))

v = cfg.vision_config
json.dump({
    "architectures": ["Florence2ForConditionalGeneration"], "model_type": "florence2",
    "bos_token_id": 0, "eos_token_id": 2, "pad_token_id": 1, "projection_dim": D, "vocab_size": V,
    "text_config": dict(text, model_type="bart"),
    "vision_config": {"model_type": "davit", "drop_path_rate": 0.0, "patch_size": vision["patch_size"],
                      "patch_stride": vision["patch_stride"], "patch_padding": vision["patch_padding"],
                      "patch_prenorm": vision["patch_prenorm"], "dim_embed": vision["embed_dim"],
                      "num_heads": vision["num_heads"], "num_groups": vision["num_groups"],
                      "depths": vision["depths"], "window_size": vision["window_size"], "projection_dim": D,
                      "visual_temporal_embedding": {"type": "COSINE", "max_temporal_embeddings": 4},
                      "image_pos_embed": {"type": "learned_abs_2d", "max_pos_embeddings": 8},
                      "image_feature_source": ["spatial_avg_pool", "temporal_avg_pool"]},
}, open(os.path.join(out_dir, "config.json"), "w"), indent=1)

g = torch.Generator().manual_seed(1)
rgb = (torch.rand(40, 50, 3, generator=g) * 255).to(torch.uint8)
proc = CLIPImageProcessor(do_resize=True, size={"height": 96, "width": 96}, resample=3, do_center_crop=False,
                          do_rescale=True, rescale_factor=1 / 255, do_normalize=True,
                          image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
pixel_values = proc(images=rgb.numpy(), return_tensors="pt")["pixel_values"]

prompt = [0] + torch.randint(3, 250, (8,), generator=g).tolist() + [2]
n_img = 1 + 3 * 3
input_ids = torch.tensor([[IMG_TOK] * n_img + prompt])
dec_ids = [2, 0] + torch.randint(3, 250, (3,), generator=g).tolist()

with torch.no_grad():
    feats = model.get_image_features(pixel_values).pooler_output
    out = model(input_ids=input_ids, pixel_values=pixel_values, decoder_input_ids=torch.tensor([dec_ids]))
    enc = out.encoder_last_hidden_state
    logits = out.logits
    gen = {}
    for ngram in (0, 3):
        seq = model.generate(input_ids=input_ids, pixel_values=pixel_values, max_new_tokens=12, num_beams=1,
                             do_sample=False, no_repeat_ngram_size=ngram, forced_bos_token_id=0,
                             forced_eos_token_id=2, eos_token_id=2, decoder_start_token_id=2,
                             output_scores=True, return_dict_in_generate=True)
        margins = []
        for s in seq.scores:
            top = s[0].topk(2).values
            if torch.isfinite(top).all():
                margins.append(float(top[0] - top[1]))
        gen[ngram] = seq.sequences[0].tolist()
        print("greedy (no_repeat %d):" % ngram, gen[ngram], "smallest top-2 margin %.4f" % min(margins))

# Beam search: transformers' _beam_search through generate(num_beams=...).
BEAM = [  # beams, no_repeat, early_stopping, length_penalty, max_new_tokens, eos_boost
    (3, 3, False, 1.0, 12, 0.0),
    (3, 3, True, 1.0, 12, 0.0),
    (3, 0, "never", 1.0, 12, 0.0),
    (4, 3, False, 0.5, 10, 0.0),
    (3, 3, False, 1.0, 24, 12.0),
    (3, 3, True, 1.0, 24, 12.0),
    (3, 3, "never", 2.0, 24, 12.0),
    (3, 3, False, 1.0, 24, 8.0),
    (3, 3, True, 0.8, 24, 8.0),
    (5, 2, False, 1.5, 24, 7.0),
    (3, 3, False, 1.0, 24, 9.0),
    (3, 3, True, 1.0, 24, 10.0),
    (3, 3, "never", 1.0, 24, 9.0),
    (3, 3, False, 1.0, 24, 6.0),
    (4, 3, "never", 0.5, 24, 10.0),
]
beam = []
with torch.no_grad():
    for nb, ngram, es, lp, mx, boost in BEAM:
        bias = torch.zeros(V)
        bias[2] = boost
        model.lm_head.bias = torch.nn.Parameter(bias) if boost else None
        out = model.generate(input_ids=input_ids, pixel_values=pixel_values, max_new_tokens=mx, num_beams=nb,
                             do_sample=False, no_repeat_ngram_size=ngram, early_stopping=es, length_penalty=lp,
                             forced_bos_token_id=0, forced_eos_token_id=2, eos_token_id=2, decoder_start_token_id=2,
                             output_scores=True, return_dict_in_generate=True)
        seq = out.sequences[0].tolist()
        beam.append({"num_beams": nb, "no_repeat_ngram_size": ngram, "early_stopping": es, "length_penalty": lp,
                     "max_new_tokens": mx, "eos_boost": boost, "sequence": seq,
                     "score": float(out.sequences_scores[0]), "steps": len(out.scores)})
        print(f"beam {nb} no_repeat {ngram} early {es} lp {lp} max {mx} boost {boost}: {len(seq) - 1} tokens "
              f"after {len(out.scores)} steps, score {float(out.sequences_scores[0]):.4f}: {seq}")
    model.lm_head.bias = None
json.dump(beam, open(os.path.join(out_dir, "beam.json"), "w"), indent=1)

print("image_features", tuple(feats.shape), "encoder", tuple(enc.shape), "logits", tuple(logits.shape),
      "logit std %.3f" % logits.std())
save_file({"rgb": rgb.float().contiguous(), "pixel_values": pixel_values.contiguous(), "image_features": feats,
           "encoder": enc.contiguous(), "logits": logits.contiguous()}, os.path.join(out_dir, "ref.safetensors"))
json.dump({"prompt": prompt, "image_tokens": n_img, "decoder_ids": dec_ids, "max_new_tokens": 12,
           "greedy": gen[0], "greedy_no_repeat3": gen[3]}, open(os.path.join(out_dir, "ref.json"), "w"))
print("wrote", out_dir)
