#!/usr/bin/env python3
"""Real-weight text-embedder references for engine/embed_real_test.go:
transformers' AutoModel (F32, CPU) with the sentence-transformers recipe
of each checkpoint (its prompt joined to the text, the tokenizer's
specials, Pooling from 1_Pooling/config.json, Normalize when modules.json
has it; a bare encoder is mean-pooled and normalised, as Light does), and,
when sentence-transformers is installed, its own encode() as a check of
that recipe.

    python -I scripts/verify/ref_embeddings_real.py <out_dir> [repo ...]

Default repos (6.3 GB of safetensors): Qwen/Qwen3-Embedding-0.6B (1.2 GB),
answerdotai/ModernBERT-base and nomic-ai/modernbert-embed-base (0.6 GB
each), FacebookAI/roberta-base (0.5 GB), sentence-transformers/
all-distilroberta-v1 (0.3 GB), nvidia/Nemotron-3.5-Embed-1B-BF16 (3.1 GB;
its text path: the processor's retrieval chat template, a system prefix
and the user text with a zero-width non-joiner after every "[" and "<").

Writes <out_dir>/<org>--<name>/ref.safetensors (per case i: ids.<i>, the
token ids; hidden.<i>, the last hidden state (T, D); emb.<i>, the pooled
embedding) and ref.json (repo, pooling, normalize, the cases: text,
prefix; the largest gap to sentence-transformers' encode when it ran).
DEVICE=cuda runs the reference on the GPU instead (TF32 off).

Nemotron-3.5-Embed needs transformers 5 (its text model is ministral3 and
its tokenizer_config names TokenizersBackend; the checkpoint was saved by
5.12.1): with transformers 4.x it is skipped with a note. Give it a folder
holding transformers 5.12.1 and its dependencies (pip install --target
<dir> transformers==5.12.1) as TRANSFORMERS_PACKAGES, in a run of its own:

    TRANSFORMERS_PACKAGES=<dir> python -I scripts/verify/ref_embeddings_real.py <out_dir> nvidia/Nemotron-3.5-Embed-1B-BF16
"""
import json, os, sys, time

if os.environ.get("TRANSFORMERS_PACKAGES"):
    sys.path.insert(0, os.path.abspath(os.environ["TRANSFORMERS_PACKAGES"]))

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer

REPOS = ["Qwen/Qwen3-Embedding-0.6B", "answerdotai/ModernBERT-base", "nomic-ai/modernbert-embed-base",
         "FacebookAI/roberta-base", "sentence-transformers/all-distilroberta-v1", "nvidia/Nemotron-3.5-Embed-1B-BF16"]
TEXTS = [
    "What is the capital of France?",
    "Paris is the capital and most populous city of France, with an estimated population of 2,102,650 residents "
    "in January 2023 in an area of more than 105 km2.",
    "Light is a pure-Go inference runtime: it loads <safetensors> checkpoints and runs them on [CPU, CUDA, WebGPU].",
    "Der schnelle braune Fuchs springt über den faulen Hund. 東京は日本の首都です。",
    "  leading and trailing spaces, tabs\tand a newline\nhere  ",
]
PATTERNS = ["*.json", "*.txt", "*.jinja", "*.model", "tokenizer*", "model*.safetensors", "1_Pooling/*"]

out_root = sys.argv[1]
repos = sys.argv[2:] or REPOS
dev = os.environ.get("DEVICE", "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)


def read_json(d, name, default=None):
    p = os.path.join(d, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else default


def prefixes(repo, d):
    if "Nemotron" in repo:
        return ["", "query: ", "passage: "]
    if "modernbert-embed" in repo:
        return ["search_query: ", "search_document: "]
    prompts = (read_json(d, "config_sentence_transformers.json", {}) or {}).get("prompts") or {}
    return [""] + [p for p in prompts.values() if p]


TF_MAJOR = int(__import__("transformers").__version__.split(".")[0])
for repo in repos:
    if "Nemotron" in repo and TF_MAJOR < 5:
        print(f"{repo}: skipped, it needs transformers >= 5 (this is {__import__('transformers').__version__}); "
              "run it alone with TRANSFORMERS_PACKAGES", flush=True)
        continue
    t0 = time.time()
    d = snapshot_download(repo, allow_patterns=PATTERNS)
    cfg = read_json(d, "config.json")
    mt = cfg["model_type"]
    modules = json.dumps(read_json(d, "modules.json", []))
    pcfg = read_json(d, "1_Pooling/config.json")
    if pcfg:
        pool = ("lasttoken" if pcfg.get("pooling_mode_lasttoken") else "cls" if pcfg.get("pooling_mode_cls_token")
                else "max" if pcfg.get("pooling_mode_max_tokens") else "mean")
        norm = "Normalize" in modules
    else:
        pool, norm = ("lasttoken" if mt == "qwen3" else "mean"), True
    nemotron = "Nemotron" in repo
    if nemotron:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(d)
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModel.from_pretrained(d, dtype=torch.float32).to(dev).eval()
    load_s = time.time() - t0

    tensors, cases, embs = {}, [], []
    for prefix in prefixes(repo, d):
        for text in TEXTS:
            if nemotron:
                msgs = ([{"role": "system", "content": prefix}] if prefix else []) + \
                       [{"role": "user", "content": [{"type": "text", "text": text}]}]
                ids = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt")["input_ids"]
            else:
                ids = tok(prefix + text, return_tensors="pt")["input_ids"]
            h = model(input_ids=ids.to(dev), attention_mask=torch.ones_like(ids).to(dev)).last_hidden_state[0].float().cpu()
            if pool == "mean":
                v = h.mean(0)
            elif pool == "lasttoken":
                v = h[-1]
            elif pool == "cls":
                v = h[0]
            else:
                v = h.max(0).values
            if norm:
                v = F.normalize(v, dim=0)
            i = len(cases)
            tensors[f"ids.{i}"], tensors[f"hidden.{i}"], tensors[f"emb.{i}"] = ids[0].long(), h.contiguous(), v.contiguous()
            cases.append(dict(text=text, prefix=prefix, tokens=int(ids.shape[1])))
            embs.append(v)

    st_gap = None
    if "sentence_transformers.models.Pooling" in modules and not nemotron:
        try:
            from sentence_transformers import SentenceTransformer
            st = SentenceTransformer(d, device=dev, model_kwargs={"dtype": torch.float32})
            got = st.encode([c["prefix"] + c["text"] for c in cases], convert_to_tensor=True,
                            normalize_embeddings=False).float().cpu()
            st_gap = float((got - torch.stack(embs)).abs().max())
            print(f"  sentence-transformers encode vs this recipe: max diff {st_gap:.3g}")
        except Exception as e:
            print("  sentence-transformers check skipped:", e)

    od = os.path.join(out_root, repo.replace("/", "--"))
    os.makedirs(od, exist_ok=True)
    save_file(tensors, os.path.join(od, "ref.safetensors"))
    json.dump(dict(repo=repo, model_type=mt, pooling=pool, normalize=norm, cases=cases, st_max_diff=st_gap,
                   device=dev, load_s=load_s, torch=torch.__version__,
                   transformers=__import__("transformers").__version__),
              open(os.path.join(od, "ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{repo}: {mt}, {pool} pooling, normalize {norm}, {len(cases)} cases, dim {embs[0].numel()}", flush=True)
    del model
