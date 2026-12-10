#!/usr/bin/env python3
"""Real-weight RMBG-2.0 reference for models/rmbg2_real_test.go: the model
card's pipeline on briaai/RMBG-2.0 (gated, CC BY-NC 4.0: accept its terms
on the Hub with HF_TOKEN's account; 885 MB) with its own birefnet.py
(AutoModelForImageSegmentation, trust_remote_code; needs timm and kornia
installed), F32 with matmul precision "highest" (no TF32).

    python -I scripts/verify/ref_rmbg2_real.py <out_dir> [repo]

Environment:
  IMAGES   comma-separated photos (default: the repo's t4.png and the car
           photo of huggingface/documentation-images, fetched into
           <out_dir>)
  DEVICE   cpu (default) or cuda

For every image <name> it writes, as the card runs it (torchvision Resize
to 1024 x 1024 on the PIL image, ToTensor, ImageNet Normalize; the last
output's sigmoid; ToPILImage; resized back with Pillow's default):

  <name>_rgb.png             the image as RGB (what Light reads)
  <name>_alpha.png           the matte
  and in ref.safetensors     <name>.input (1, 3, 1024, 1024) and
                             <name>.map (1, 1, 1024, 1024)

with ref.json: repo, images, seconds per image, versions.
"""
import json, os, sys, time, urllib.request

import torch
from PIL import Image
from safetensors.torch import save_file
from torchvision import transforms

CAR = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "briaai/RMBG-2.0"
dev = os.environ.get("DEVICE", "cpu")
os.makedirs(out_dir, exist_ok=True)
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False

paths = [p for p in os.environ.get("IMAGES", "").split(",") if p]
if not paths:
    from huggingface_hub import hf_hub_download
    paths.append(hf_hub_download(repo, "t4.png"))
    car = os.path.join(out_dir, "car.jpg")
    if not os.path.exists(car):
        urllib.request.urlretrieve(CAR, car)
    paths.append(car)

from transformers import AutoModelForImageSegmentation  # noqa: E402

t0 = time.time()
try:
    model = AutoModelForImageSegmentation.from_pretrained(repo, trust_remote_code=True)
except RuntimeError as e:
    # transformers >= 4.5x builds models on the meta device, where remote
    # code calling .item() at construction (BiRefNet's drop-path rates in
    # some revisions) fails: build on the CPU instead and load again.
    if "meta" not in str(e):
        raise
    from transformers import modeling_utils
    print("building on the CPU, not the meta device:", e, flush=True)
    modeling_utils.PreTrainedModel.get_init_context = classmethod(lambda cls, *a, **k: [modeling_utils.no_init_weights()])
    model = AutoModelForImageSegmentation.from_pretrained(repo, trust_remote_code=True)
model = model.float().to(dev).eval()
load_s = time.time() - t0
transform = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

tensors, images = {}, []
for p in paths:
    name = os.path.splitext(os.path.basename(p))[0]
    image = Image.open(p).convert("RGB")
    image.save(os.path.join(out_dir, name + "_rgb.png"))
    x = transform(image).unsqueeze(0)
    t1 = time.time()
    with torch.no_grad():
        pred = model(x.to(dev))[-1].sigmoid().float().cpu()
    if dev == "cuda":
        torch.cuda.synchronize()
    sec = time.time() - t1
    mask = transforms.ToPILImage()(pred[0].squeeze()).resize(image.size)
    mask.save(os.path.join(out_dir, name + "_alpha.png"))
    tensors[name + ".input"] = x.contiguous()
    tensors[name + ".map"] = pred.contiguous()
    images.append(dict(name=name, width=image.size[0], height=image.size[1], forward_s=sec))
    print(f"{name}: {image.size}, map mean {pred.mean():.4f}, {sec:.1f} s", flush=True)

save_file(tensors, os.path.join(out_dir, "ref.safetensors"))
json.dump(dict(model="rmbg2", repo=repo, device=dev, images=images, load_s=load_s, torch=torch.__version__,
               transformers=__import__("transformers").__version__),
          open(os.path.join(out_dir, "ref.json"), "w"), indent=1)
print("wrote", out_dir)
