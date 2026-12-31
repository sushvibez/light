"""RWKV v6 Finch 1.6B greedy reference from BlinkDL's own inference code
(pip rwkv: RWKV-LM / ChatRWKV's model.py, fp32) on the released .pth,
written as llm_greedy_check.py's ref.json for TestLLMRealGreedy with
repo RWKV/v6-Finch-1B6-HF (the same weights converted).

usage: python -I scripts/verify/ref_rwkv_real.py <out dir> [cuda|cpu] [chat]

chat: the prompt is a conversation (MESSAGES='<json list of {"role",
"content"}>', default one user turn) in the RWKV World chat format of
BlinkDL's model card and ChatRWKV ("User: ...", "Assistant: ...",
"System: ..." turns, each ending in a blank line, then "Assistant:"), and
the reply ends as ChatRWKV's does: at token 0 or once its text holds a blank
line (that token is kept in "greedy", as generate() keeps an EOS). ref.json
gets "messages" and "pth" (the downloaded file), so the engine's chat path
can be checked on the .pth itself:

    LIGHT_LLM_REF=<out dir> LIGHT_LLM_REPO=<pth> go test ./engine -run TestLLMRealGreedy -v
"""
import json, os, sys

os.environ.setdefault("RWKV_JIT_ON", "1")
os.environ.setdefault("RWKV_CUDA_ON", "0")
import torch
from huggingface_hub import hf_hub_download

out = sys.argv[1]
dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"
chat = len(sys.argv) > 3 and sys.argv[3] == "chat"
os.makedirs(out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
pth = hf_hub_download("BlinkDL/rwkv-6-world", "RWKV-x060-World-1B6-v2.1-20240328-ctx4096.pth")
from rwkv.model import RWKV
from rwkv.utils import PIPELINE

model = RWKV(model=pth[:-4], strategy=f"{dev} fp32")
pipe = PIPELINE(model, "rwkv_vocab_v20230424")
prompt = "The history of the printing press begins"
messages = None
if chat:
    messages = json.loads(os.environ["MESSAGES"]) if os.environ.get("MESSAGES") else [
        {"role": "user", "content": "What is the capital of France, and what is it famous for?"}]
    names = {"system": "System", "user": "User", "assistant": "Assistant"}
    prompt = "".join(f"{names[m['role']]}: {m['content'].strip()}\n\n" for m in messages) + "Assistant:"
ids = pipe.encode(prompt)
logits, state = model.forward(ids, None)
top5 = torch.topk(logits.float(), 5).indices.tolist()
N = int(os.environ.get("N", 64 if chat else 32))
new = []
for _ in range(N):
    t = int(torch.argmax(logits))
    new.append(t)
    if chat and (t == 0 or "\n\n" in pipe.decode(new)):
        break
    logits, state = model.forward([t], state)
text = pipe.decode(new)
ref = {"repo": "RWKV/v6-Finch-1B6-HF", "prompt": prompt, "ids": ids, "top5_ids": top5, "greedy": new,
       "greedy_text": text, "device": dev, "reference": "pip rwkv " + __import__("rwkv").__version__ if hasattr(__import__("rwkv"), "__version__") else "pip rwkv"}
if chat:
    ref["messages"], ref["chat_text"], ref["pth"] = messages, prompt, pth
json.dump(ref, open(os.path.join(out, "ref.json"), "w"), indent=1)
print("rwkv", len(ids), "prompt ids; top5", top5, "greedy:", repr(text), flush=True)
