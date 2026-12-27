#!/usr/bin/env python3
"""Real-weight Florence-2 reference for cli/florence_real_test.go:
transformers' own Florence2ForConditionalGeneration (transformers >= 4.56)
on florence-community/Florence-2-base or -large (the microsoft/Florence-2-*
weights converted to transformers' layout; MIT), F32, greedy or beam
search.

    python -I scripts/verify/ref_florence2_real.py <out_dir> [repo]

repo: florence-community/Florence-2-base (default) or -large. The Go test
runs Light on that repo and on the microsoft/ original (its remote-code
layout, the one `light vision` downloads by default), which hold the same
weights. Environment:

  IMAGE    the image (default: the car photo of the model cards,
           huggingface/documentation-images transformers/tasks/car.jpg,
           fetched once into <out_dir>)
  DEVICE   cpu (default: F32 without TF32, the closest reference) or cuda
           (TF32 off for matmuls and convolutions)
  MAX_NEW  most new tokens per task (default 256)
  BEAMS    1 (default): generate(num_beams=1, do_sample=False,
           no_repeat_ngram_size=3); n > 1: generate(num_beams=n,
           do_sample=False) as the model cards call it, the rest
           (no_repeat_ngram_size, early_stopping, length_penalty) from the
           checkpoint's generation config, recorded in ref.json

For every task (captions, OD, dense captions, proposals, grounding, OCR,
OCR with regions, referring segmentation, region to category) it runs
the processor and generate, and writes <out_dir>/ref.safetensors:

  pixel_values      (1, 3, 768, 768) from Florence2's image processor
  image_features    the projector's output (1, 577, D)
  ids.<i>           task i's prompt ids without the image tokens
  enc.<i>           the BART encoder's output on [image tokens, prompt]
  gen.<i>           the generated sequence (decoder start first)
  margin.<i>        the top-2 logit margin at every generated position
                    (after the n-gram ban), to tell near ties (greedy
                    only)
  logits.<i>        the decoder's logits teacher-forced on the first (up
                    to) 16 tokens of gen.<i>

and ref.json: repo, light_repos, the tasks (token, input, the decoded
answer with special tokens, transformers' post_process_generation), the
ids of a few added tokens (<loc_0>, <od>, <poly>, ...), the image size,
seconds per task and versions. image.png is the image Light reads.
"""
import json, os, sys, time, urllib.request

import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor, Florence2ForConditionalGeneration

CAR = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
TASKS = [
    ("<CAPTION>", ""),
    ("<DETAILED_CAPTION>", ""),
    ("<MORE_DETAILED_CAPTION>", ""),
    ("<OD>", ""),
    ("<DENSE_REGION_CAPTION>", ""),
    ("<REGION_PROPOSAL>", ""),
    ("<CAPTION_TO_PHRASE_GROUNDING>", "A green car parked in front of a yellow building."),
    ("<OCR>", ""),
    ("<OCR_WITH_REGION>", ""),
    ("<REFERRING_EXPRESSION_SEGMENTATION>", "a green car"),
    ("<REGION_TO_CATEGORY>", "<loc_52><loc_332><loc_932><loc_774>"),
]
PROBE = ["<s>", "</s>", "<pad>", "<loc_0>", "<loc_1>", "<loc_500>", "<loc_999>", "<od>", "</od>", "<ocr>", "</ocr>",
         "<poly>", "</poly>", "<sep>", "<cap>", "<dcap>", "<grounding>", "<seg>", "<region_cap>", "<and>"]

out_dir = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "florence-community/Florence-2-base"
dev = os.environ.get("DEVICE", "cpu")
max_new = int(os.environ.get("MAX_NEW", "256"))
beams = int(os.environ.get("BEAMS", "1"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.makedirs(out_dir, exist_ok=True)

path = os.environ.get("IMAGE")
if not path:
    path = os.path.join(out_dir, "car.jpg")
    if not os.path.exists(path):
        urllib.request.urlretrieve(CAR, path)
image = Image.open(path).convert("RGB")
image.save(os.path.join(out_dir, "image.png"))
W, H = image.size

t0 = time.time()
proc = AutoProcessor.from_pretrained(repo)
model = Florence2ForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float32).to(dev).eval()
load_s = time.time() - t0
img_tok = model.config.image_token_id
tok = proc.tokenizer

tensors, tasks = {}, []
with torch.no_grad():
    for i, (task, text) in enumerate(TASKS):
        inputs = proc(text=task + text, images=image, return_tensors="pt").to(dev)
        px = inputs["pixel_values"].float()
        if i == 0:
            tensors["pixel_values"] = px.cpu()
            feats = model.get_image_features(px)
            feats = getattr(feats, "pooler_output", feats)
            tensors["image_features"] = feats.float().cpu()
        ids = inputs["input_ids"]
        t1 = time.time()
        if beams > 1:
            g = model.generate(**inputs, max_new_tokens=max_new, num_beams=beams, do_sample=False,
                               output_scores=True, return_dict_in_generate=True)
        else:
            g = model.generate(**inputs, max_new_tokens=max_new, num_beams=1, do_sample=False, no_repeat_ngram_size=3,
                               output_scores=True, return_dict_in_generate=True)
        gen_s = time.time() - t1
        seq = g.sequences[0]
        margins = []
        for s in g.scores if beams == 1 else ():
            top = s[0].float().topk(2).values
            margins.append(float(top[0] - top[1]) if torch.isfinite(top).all() else float("inf"))
        n = min(16, len(seq) - 1)
        out = model(input_ids=ids, pixel_values=px, attention_mask=inputs.get("attention_mask"),
                    decoder_input_ids=seq[None, :n])
        answer = proc.batch_decode(seq[None], skip_special_tokens=False)[0]
        try:
            parsed = proc.post_process_generation(answer, task=task, image_size=(W, H))
        except Exception as e:  # the parse is only compared loosely
            parsed = {"error": str(e)}
        text_ids = ids[0][ids[0] != img_tok]
        tensors[f"ids.{i}"] = text_ids.long().cpu()
        tensors[f"enc.{i}"] = out.encoder_last_hidden_state.float().cpu()
        tensors[f"gen.{i}"] = seq.long().cpu()
        if margins:
            tensors[f"margin.{i}"] = torch.tensor(margins, dtype=torch.float32).clamp(max=1e6)
        tensors[f"logits.{i}"] = out.logits.float().cpu()
        tasks.append(dict(token=task, input=text, answer=answer, parsed=parsed, tokens=len(seq) - 1,
                          min_margin=min(margins) if margins else None, generate_s=gen_s,
                          score=float(g.sequences_scores[0]) if beams > 1 else None))
        print(f"{task}: {len(seq) - 1} tokens in {gen_s:.1f} s, smallest margin "
              f"{min(margins) if margins else float('nan'):.4f}: {answer[:120]!r}", flush=True)

meta = dict(model="florence2", repo=repo, light_repos=[repo, repo.replace("florence-community/", "microsoft/")],
            image=os.path.basename(path), width=W, height=H, device=dev, max_new_tokens=max_new,
            no_repeat_ngram=3 if beams == 1 else model.generation_config.no_repeat_ngram_size, num_beams=beams,
            early_stopping=model.generation_config.early_stopping, length_penalty=model.generation_config.length_penalty,
            generation_config=model.generation_config.to_diff_dict(),
            tasks=tasks, token_ids={t: tok.convert_tokens_to_ids(t) for t in PROBE}, load_s=load_s,
            torch=torch.__version__, transformers=__import__("transformers").__version__)
save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(out_dir, "ref.safetensors"))
json.dump(meta, open(os.path.join(out_dir, "ref.json"), "w"), indent=1, default=str)
print("wrote", out_dir)
