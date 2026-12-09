#!/usr/bin/env python3
"""The first Qwen-Image-Edit's pipeline (diffusers' QwenImageEditPipeline:
one image, no "Picture 1:" label, the vision tower reading the VAE's image):
reference for diffusion/qwenimage_edit_single_test.go.

    python scripts/verify/ref_qwenimage_edit_single.py <tiny pipe dir> <out.json>

Loads the tiny pipeline ref_qwenimage_edit_pipe.py wrote (the same
components: QwenImageEditPipeline and QwenImageEditPlusPipeline share the
transformer, VAE, text encoder and processor), builds a
QwenImageEditPipeline from them and edits edit-a.png (beside out.json) for
3 steps at 128 x 96 with true CFG 2.5 from explicit packed latents. The
pipeline's hard-coded 1024² image area is shrunk to 128² (the VAE's and the
vision tower's image: 160 x 96 for edit-a.png's 4:3) so the test runs in
seconds; Light takes it as -VAEArea, the vision area following it.

Records both prompt states (vision tokens included), the image grid, the
sigmas, the latents after every step and the decoded image. The text
encoder's forward is wrapped to pass mm_token_type_ids, as in
ref_qwenimage_edit_pipe.py (transformers 5 builds MRoPE's 3-axis positions
only with it).
"""
import json, os, sys

import torch
from PIL import Image
import diffusers.pipelines.qwenimage.pipeline_qwenimage_edit as pe
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImageTransformer2DModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

pipe_dir, out_json = sys.argv[1], sys.argv[2]
td = os.path.dirname(out_json)
AREA = 128 * 128
calc = pe.calculate_dimensions
pe.calculate_dimensions = lambda area, ratio: calc(AREA, ratio)  # the pipeline asks for 1024²

proc = AutoProcessor.from_pretrained("Qwen/Qwen-Image-Edit-2509", subfolder="processor")
pipe = pe.QwenImageEditPipeline(
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(pipe_dir, "scheduler")),
    vae=AutoencoderKLQwenImage.from_pretrained(os.path.join(pipe_dir, "vae")).eval(),
    text_encoder=Qwen2_5_VLForConditionalGeneration.from_pretrained(os.path.join(pipe_dir, "text_encoder"),
                                                                    torch_dtype=torch.float32).eval(),
    tokenizer=proc.tokenizer, processor=proc,
    transformer=QwenImageTransformer2DModel.from_pretrained(os.path.join(pipe_dir, "transformer")).eval())
te_forward = pipe.text_encoder.forward
def with_mm_types(*a, **k):
    if k.get("pixel_values") is not None and k.get("mm_token_type_ids") is None:
        k["mm_token_type_ids"] = (k["input_ids"] == pipe.text_encoder.config.image_token_id).int()
    return te_forward(*a, **k)
pipe.text_encoder.forward = with_mm_types

img = Image.open(os.path.join(td, "edit-a.png")).convert("RGB")
Z = pipe.transformer.config.in_channels // 4
H, W = 96, 128
prompt, negative = "Style the woman in the top of the image, with every article of clothing on the bottom", " "
torch.manual_seed(401)
noise = torch.randn(1, Z, 1, H // 8, W // 8)
latents = pipe._pack_latents(noise[:, :, 0], 1, Z, H // 8, W // 8)

encodes, grids = [], []
orig_encode = pipe.encode_prompt
def spy_encode(*a, **k):
    e, m = orig_encode(*a, **k)
    encodes.append(e.detach().clone())
    return e, m
pipe.encode_prompt = spy_encode
orig_proc = pipe.processor.__call__
class Spy:  # the processor's image grid (vision tokens = t*h*w / merge²)
    def __init__(s, p): s.p = p
    def __call__(s, *a, **k):
        r = s.p(*a, **k)
        grids.append(r["image_grid_thw"].tolist())
        return r
    def __getattr__(s, n): return getattr(s.p, n)
pipe.processor = Spy(proc)
shapes, steps = [], []
orig = pipe.transformer.forward
def spy(*a, **k):
    shapes.append(k["img_shapes"])
    return orig(*a, **k)
pipe.transformer.forward = spy
def on_step(p, i, t, kw):
    steps.append(kw["latents"].detach().clone())
    return kw
with torch.no_grad():
    out = pipe(image=img, prompt=prompt, negative_prompt=negative, true_cfg_scale=2.5, height=H, width=W,
               num_inference_steps=3, latents=latents, output_type="pt", callback_on_step_end=on_step,
               callback_on_step_end_tensor_inputs=["latents"]).images
r = lambda a: [round(v, 7) for v in a.detach().flatten().tolist()]
print("embeds", [tuple(e.shape) for e in encodes], "grids", grids, "shapes", shapes[0], "image", tuple(out.shape),
      out.mean().item())
json.dump({"prompt": prompt, "negative": negative, "width": W, "height": H, "steps": 3, "true_cfg": 2.5,
           "vae_area": AREA, "grid": grids[0][0], "img_shapes": shapes[0][0],
           "latents": r(latents), "latents_shape": list(latents.shape),
           "embeds": r(encodes[0][0]), "embeds_shape": list(encodes[0][0].shape),
           "neg_embeds": r(encodes[1][0]), "neg_embeds_shape": list(encodes[1][0].shape),
           "sigmas": pipe.scheduler.sigmas.tolist(),
           "step_latents": [r(s[0]) for s in steps],
           "image": r(out[0]), "image_shape": list(out[0].shape)}, open(out_json, "w"))
