"""RWKV v6 Finch 1.6B greedy reference from BlinkDL's own inference code
(pip rwkv: RWKV-LM / ChatRWKV's model.py, fp32) on the released .pth,
written as llm_greedy_check.py's ref.json for TestLLMRealGreedy with
repo RWKV/v6-Finch-1B6-HF (the same weights converted).

usage: python -I scripts/verify/ref_rwkv_real.py <out dir> [cuda|cpu]
"""
import json, os, sys

os.environ.setdefault("RWKV_JIT_ON", "1")
os.environ.setdefault("RWKV_CUDA_ON", "0")
import torch
from huggingface_hub import hf_hub_download

out = sys.argv[1]
dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
pth = hf_hub_download("BlinkDL/rwkv-6-world", "RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth")
from rwkv.model import RWKV
from rwkv.utils import PIPELINE

model = RWKV(model=pth[:-4], strategy=f"{dev} fp32")
pipe = PIPELINE(model, "rwkv_vocab_v20230424")
prompt = "The history of the printing press begins"
ids = pipe.encode(prompt)
logits, state = model.forward(ids, None)
top5 = torch.topk(logits.float(), 5).indices.tolist()
new = []
for _ in range(32):
    t = int(torch.argmax(logits))
    new.append(t)
    logits, state = model.forward([t], state)
text = pipe.decode(new)
ref = {"repo": "RWKV/v6-Finch-1B6-HF", "prompt": prompt, "ids": ids, "top5_ids": top5, "greedy": new,
       "greedy_text": text, "device": dev, "reference": "pip rwkv " + __import__("rwkv").__version__ if hasattr(__import__("rwkv"), "__version__") else "pip rwkv"}
json.dump(ref, open(os.path.join(out, "ref.json"), "w"), indent=1)
print("rwkv", len(ids), "prompt ids; top5", top5, "greedy:", repr(text), flush=True)
