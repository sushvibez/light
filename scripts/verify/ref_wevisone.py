"""Tiny-weight reference for WeVisOne-VL (Tencent/WeVisOne-VL).

Usage: python -I ref_wevisone.py <light models/testdata dir> <WeVisOne-VL checkout>

Builds a seeded tiny Qwen3VLForConditionalGeneration (vision: 4 blocks,
deepstack after blocks 0, 1 and 2, so the pixel decoder's four pre-merge
taps are blocks 0..3; text: 4 Qwen3 layers) and the official
WeVisOneMaskDecoder with a small random config (every weight random, the
zero-initialised heads included), then runs the official inference path on
CPU in F32: a teacher-forced forward with the package's VisualFeatureCapture
and LastHiddenCapture hooks, extract_t_seg, per_sample_premerge_feature_maps,
parse_seg_boxes, the decoder and the engine's sigmoid + bilinear resize to the
photo size. Writes <testdata>/wevisone-tiny/: the LM checkpoint
(config.json, model.safetensors), mask_decoder.pt in the release's sidecar
layout ({"state_dict", "cfg", "seg_token_id", "spatial_merge_size"}),
photo.png, ref.safetensors (inputs, features, hidden states, mask logits) and
ref.json (ids, grid, boxes, prompts and parses from the official helpers).
"""
import importlib.util
import json
import os
import sys
import types

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration


def load_pkg(root):
    pkg = types.ModuleType("wevisone_vl")
    pkg.__path__ = [os.path.join(root, "wevisone_vl")]
    sys.modules["wevisone_vl"] = pkg
    if "supervision" not in sys.modules:  # visualization imports it for drawing only
        sv = types.ModuleType("supervision")

        class _Palette:
            @staticmethod
            def from_hex(_):
                return None

        sv.ColorPalette = _Palette
        sys.modules["supervision"] = sv
    mods = {}
    for name in ("config", "msda", "mask_decoder", "feature_bridge", "prompts", "decoder", "engine", "visualization"):
        spec = importlib.util.spec_from_file_location("wevisone_vl." + name, os.path.join(root, "wevisone_vl", name + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["wevisone_vl." + name] = m
        spec.loader.exec_module(m)
        mods[name] = m
    return mods


IMG, VS, VE, SEG = 500, 498, 499, 490


def main():
    out = os.path.join(sys.argv[1], "wevisone-tiny")
    os.makedirs(out, exist_ok=True)
    mods = load_pkg(sys.argv[2])
    cfgmod, md, fb, eng, pr, vis = (mods["config"], mods["mask_decoder"], mods["feature_bridge"],
                                    mods["engine"], mods["prompts"], mods["visualization"])

    text = dict(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=1024,
                rms_norm_eps=1e-6, tie_word_embeddings=False,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                 "mrope_section": [6, 5, 5], "mrope_interleaved": True})
    qcfg = Qwen3VLConfig(
        text_config=text,
        vision_config=dict(depth=4, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=16, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=64,
                           deepstack_visual_indexes=[0, 1, 2], hidden_act="gelu_pytorch_tanh"),
        image_token_id=IMG, video_token_id=501, vision_start_token_id=VS, vision_end_token_id=VE,
        tie_word_embeddings=False)
    qcfg._attn_implementation = "eager"
    torch.manual_seed(0)
    qwen = Qwen3VLForConditionalGeneration(qcfg).eval()
    with torch.no_grad():
        for name, p in qwen.named_parameters():
            if "norm" in name:
                p.add_(0.2 * torch.randn_like(p))
            elif p.dim() >= 2:
                p.normal_(0, 0.08)
            else:
                p.normal_(0, 0.02)
    qwen.save_pretrained(out, safe_serialization=True)

    dcfg = cfgmod.Qwen3VLSegConfig(
        vision_feature_layers=(0, 1, 2, 3), hidden_dim=32, mask_feature_dim=16, num_fourier_freqs=32,
        msda_encoder_layers=2, msda_num_levels=4, msda_num_points=2, transformer_layers=2,
        transformer_heads=4, transformer_ffn_dim=64, group_norm_groups=8, stem_mid_dim=16,
        alpha_cascade_dim=8, alpha_cascade_blocks=1, cnn_image_size=96)
    torch.manual_seed(1)
    dec = mods["decoder"].build_mask_decoder_from_qwen(qwen, dcfg).float().eval()
    with torch.no_grad():
        for name, p in dec.named_parameters():
            if p.dim() >= 2:
                fan = p[0].numel()
                p.copy_(torch.randn_like(p) / fan ** 0.5)
            else:
                p.copy_(0.1 * torch.randn_like(p))
        for mod in dec.modules():
            if isinstance(mod, (torch.nn.GroupNorm, torch.nn.LayerNorm)):
                mod.weight.copy_(1 + 0.2 * torch.randn_like(mod.weight))
        for layer in dec.transformer.layers:  # offsets of a few cells, as trained ones are
            layer.cross_attn.sampling_offsets.weight.mul_(0.5)
            layer.cross_attn.sampling_offsets.bias.mul_(10)
    torch.save({"state_dict": dec.state_dict(), "cfg": dcfg.to_dict(), "seg_token_id": SEG,
                "spatial_merge_size": 2}, os.path.join(out, "mask_decoder.pt"))

    # Inputs: a 4 x 10 pre-merge grid (10 merged image tokens), a teacher-forced
    # reply with two boxes, each followed by <OBJ>.
    grid = torch.tensor([[1, 4, 10]])
    torch.manual_seed(2)
    pv = torch.randn(40, 3 * 2 * 16 * 16)
    n_img = 10
    # num_fourier_freqs is the release's 32, so the box phases reach 2^31. The
    # boxes' widths and heights are ones where torch's F32 log (MKL on the CPU)
    # equals the correctly rounded log Light uses; on about 3.5% of widths they
    # differ by an ulp and the high-frequency width / height features with them.
    reply = "<ref>cat</ref><box><120><200><640><880><OBJ>,<505><92><980><941><OBJ></box>"
    # ids: system / user text, the image, the prompt, then the reply's tokens with
    # SEG at the two <OBJ> positions (the tokenizer is not part of the reference).
    ids = [3, 17, 42, VS] + [IMG] * n_img + [VE, 77, 120, 9, 250, 11, 12, 300, 301, 302, 303, SEG, 5,
                                               304, 305, 306, 307, SEG, 13, 2]
    input_ids = torch.tensor([ids])
    mm = (input_ids == IMG).int()

    # The decoder's RGB canvas: the photo resized to cnn_image_size with PIL
    # bicubic (engine.decode_masks), in [0, 1].
    H, W = 56, 80
    yy, xx = np.mgrid[0:H, 0:W]
    rgb = np.stack([(xx * 255 // (W - 1)), (yy * 255 // (H - 1)), ((xx // 9 + yy // 7) % 2) * 180 + 40], -1).astype(np.uint8)
    photo = Image.fromarray(rgb, "RGB")
    photo.save(os.path.join(out, "photo.png"))
    canvas = photo.resize((dcfg.cnn_image_size, dcfg.cnn_image_size), resample=Image.Resampling.BICUBIC)
    image = eng._pil_to_float_rgb(canvas)[None]

    with torch.no_grad():
        with fb.VisualFeatureCapture(qwen, feature_layers=dcfg.vision_feature_layers) as vc:
            with fb.LastHiddenCapture(qwen) as hc:
                qwen(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), pixel_values=pv,
                     image_grid_thw=grid, mm_token_type_ids=mm, use_cache=False)
        hidden = hc.hidden
        t_seg = fb.extract_t_seg(hidden, input_ids, SEG)[0]
        maps = fb.per_sample_premerge_feature_maps(vc.premerge_features, dcfg.vision_feature_layers, grid, 2)[0]
        boxes = eng.parse_seg_boxes(reply)
        bt = torch.tensor(boxes, dtype=torch.float32)
        res = dec(image=image, visual_features_2d=maps, t_seg=t_seg, boxes01=bt, grid_hw=(4, 10))
        # Intermediates for debugging.
        enc, memory, shapes, starts = dec.visual_encoder(maps)
        content, qpos = dec.query_builder(t_seg, bt)
        queries = dec.transformer(content[None], qpos[None], bt, memory, shapes, starts)[0]
        pixel = dec.pixel_fusion(image, enc)
        probs = eng.WeVisOneVL._masks_from_logits(None, res["mask_logits"], H, W)

    tensors = {
        "pixel_values": pv, "image": image.contiguous(), "hidden": hidden[0].contiguous(), "t_seg": t_seg.contiguous(),
        "memory": memory[0].contiguous(), "content": content.contiguous(), "query_pos": qpos.contiguous(),
        "queries": queries.contiguous(), "pixel_feature": pixel.contiguous(),
        "mask_logits": res["mask_logits"].contiguous(), "mask_logits_aux": res["mask_logits_aux"].contiguous(),
        "mask_logits_coarse": res["mask_logits_coarse"].contiguous(),
        "probs": torch.from_numpy(np.stack(probs)).contiguous(),
    }
    for i, m in enumerate(maps):
        tensors[f"premerge.{i}"] = m.contiguous()
    save_file(tensors, os.path.join(out, "ref.safetensors"))

    prompts = []
    for task, query in [("detection", "person\ncar"), ("detection", ["dog", "frisbee"]), ("referring", "the man in red"),
                        ("referring", "left cup?"), ("point", "eyes"), ("count_box", "apples"), ("count_point", ""),
                        ("segmentation", "the cat"), ("matting", "hair"), ("ocr", ""), ("ocr_grounding", "OPEN"),
                        ("freeform", "  describe  ")]:
        prompts.append({"task": task, "query": query if isinstance(query, str) else "\n".join(query),
                        "prompt": pr.build_prompt(task, query)})
    prompts.append({"task": "visual_prompt", "query": "", "boxes": [[10, 20, 110, 220], [0, 0, 640, 480]],
                    "size": [640, 480],
                    "prompt": pr.build_prompt("visual_prompt", "", reference_boxes=[[10, 20, 110, 220], [0, 0, 640, 480]],
                                              image_size=(640, 480))})
    texts = [
        reply,
        "<ref>person</ref><box><10><20><300><400>,<500><510><990><1000></box><ref>car</ref><box><1><2><3><4></box>",
        "<ref>eye</ref><point><250><300>,<700><310></point>",
        "<ref>x</ref><box><10><20><5><400><OBJ>,<0><0><1000><1000><OBJ></box><|im_end|><box><1><1><9><9><OBJ></box>",
        "None",
        "<ref>OPEN</ref><box><100><100><200><150></box><ref>bad</ref><box><900><900><100><100></box>",
    ]
    parses = []
    for t in texts:
        parses.append({"text": t, "seg_boxes": eng.parse_seg_boxes(t), "predictions": vis.parse_predictions(t, 640, 480)})
    meta = {"ids": ids, "seg_token_id": SEG, "grid_thw": grid.tolist(), "grid_hw": [4, 10], "reply": reply,
            "boxes": boxes, "photo_size": [W, H], "prompts": prompts, "parses": parses,
            "decoder_params": dec.num_parameters()}
    with open(os.path.join(out, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print("wevisone tiny: decoder params", dec.num_parameters(), "mask logits", tuple(res["mask_logits"].shape),
          "abs mean", float(res["mask_logits"].abs().mean()), "boxes", boxes)


if __name__ == "__main__":
    main()
