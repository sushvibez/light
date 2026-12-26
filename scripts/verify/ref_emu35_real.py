#!/usr/bin/env python3
"""Emu3.5-Image on real weights: references for diffusion/emu35_real_test.go.

    python -I scripts/verify/ref_emu35_real.py <Emu3.5 checkout> <BAAI/Emu3.5-Image folder> \
        <BAAI/Emu3.5-VisionTokenizer folder> <out> [grid] [seed]

Runs the release's own code (github.com/baaivision/Emu3.5: build_emu3p5,
generate with its CFG logits processor, multimodal_decode) at BF16 on one
CUDA card, transformers 4.48.2 as the release pins. flash_attn is used
when installed, else eager (the release's named fallback; its SDPA class
fails on this model). Text to image at a forced grid x grid token size
(default 32: 512 x 512 pixels; the release's presets are about 64 x 64),
the release's sampling (guidance 5, image top-k 5120) from torch seed
<seed> (default 6666, the release's). Writes <out>/emu35.ref.safetensors
and emu35.ref.json:

  ids, uids, tokens       the prompt, the unconditional prompt, the run
  step.*                  every step's processed scores (after guidance and
                          the per-modality top-k / top-p): the number kept,
                          and the 64 largest (index, value)
  hid.{bf16,f32}.L<k>     teacher-forced hidden states (ids + tokens in one
                          pass) after k layers (64: after the final norm) at
                          the positions in json "positions"
  logits.{bf16,f32}       the logits there
                          bf16 is the release's model; f32 is a yardstick:
                          the same weights cast to F32 one layer at a time
                          (136 GB at F32 does not fit the card)
  vq.codes, vq.image      the release's grid and decode_code's output (F32)
  png                     the uint8 image multimodal_decode returns
"""
import copy, json, math, os, sys, tempfile, time, types

src, mdir, vqdir, out = sys.argv[1:5]
G = int(sys.argv[5]) if len(sys.argv) > 5 else 32
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 6666
sys.path.insert(1, src)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
import transformers  # noqa: E402

print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)
from src.emu3p5 import Emu3ForCausalLM  # noqa: E402
from src.emu3p5 import modeling_emu3 as me  # noqa: E402
from src.utils import generation_utils as gu  # noqa: E402
from src.utils.model_utils import build_emu3p5  # noqa: E402

try:
    import flash_attn  # noqa: F401
    ATTN = "flash_attention_2"
except Exception:
    ATTN = "eager"  # the release's SDPA class reshapes to hidden_size (5120 != 64 x 128) and fails
_fp = Emu3ForCausalLM.from_pretrained.__func__


def _from_pretrained(cls, *a, **k):
    k["attn_implementation"] = ATTN
    return _fp(cls, *a, **k)


Emu3ForCausalLM.from_pretrained = classmethod(_from_pretrained)
os.makedirs(out, exist_ok=True)
dev = torch.device("cuda:0")
t0 = time.time()
model, tokenizer, vq_model = build_emu3p5(mdir, os.path.join(src, "src", "tokenizer_emu3_ibq"), vqdir,
                                          vq_type="ibq", model_device="cuda:0", vq_device="cuda:0")
torch.cuda.synchronize()
load_s = time.time() - t0
mem_load = torch.cuda.max_memory_allocated()
print(f"loaded in {load_s:.1f} s ({ATTN}), {mem_load / 2**30:.1f} GiB", flush=True)

# the release's t2i config (imported from a scratch folder: it sets up a log folder)
cwd = os.getcwd()
os.chdir(tempfile.mkdtemp())
sys.path.insert(0, os.path.join(src, "configs"))
import builtins  # noqa: E402
_print = builtins.print
import example_config_t2i as c_t2i  # noqa: E402
builtins.print = _print  # its logger replaces print with one writing to a relative path
os.chdir(cwd)
special_ids = {k: tokenizer.encode(v)[0] for k, v in c_t2i.special_tokens.items()}

cfg = types.SimpleNamespace()
for k in ("unconditional_type", "classifier_free_guidance", "special_tokens", "image_area"):
    setattr(cfg, k, getattr(c_t2i, k))
cfg.sampling_params = dict(c_t2i.sampling_params)
cfg.sampling_params["max_new_tokens"] = G * (G + 1) + 48
cfg.special_token_ids = special_ids
cfg.streaming = False
cfg.target_height = cfg.target_width = G

question = ("A red fox sitting in fresh snow beside a small pine tree, soft golden morning light, "
            "a detailed photograph.")
prompt = c_t2i.template.format(question=question)
ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
if ids[0, 0] != special_ids["BOS"]:
    ids = torch.cat([torch.tensor([[special_ids["BOS"]]], device=dev, dtype=ids.dtype), ids], dim=1)
uids = tokenizer.encode(c_t2i.unc_prompt, return_tensors="pt", add_special_tokens=False).to(dev)

# record each step's processed scores
steps = []
_build = gu.build_logits_processor


def _recording(*a, **k):
    p = _build(*a, **k)

    class Rec:
        def __call__(self, input_ids, scores):
            s = p(input_ids, scores)
            r = s[0].float()
            v, i = torch.topk(r, 64)
            steps.append((int(torch.isfinite(r).sum()), i.cpu(), v.cpu()))
            return s
    return Rec()


gu.build_logits_processor = _recording
torch.manual_seed(SEED)
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.time()
toks = next(gu.generate(cfg, model, tokenizer, ids, uids, None, True))
torch.cuda.synchronize()
gen_s = time.time() - t0
mem_gen = torch.cuda.max_memory_allocated()
toks = torch.as_tensor(np.asarray(toks)).long()
assert len(steps) == len(toks), (len(steps), len(toks))
print(f"generated {len(toks)} tokens in {gen_s:.1f} s ({gen_s / len(toks):.4f} s/token), peak {mem_gen / 2**30:.1f} GiB",
      flush=True)

ref = {"ids": ids[0].cpu().long(), "uids": uids[0].cpu().long(), "tokens": toks}
ref["step.kept"] = torch.tensor([s[0] for s in steps]).long()
ref["step.idx"] = torch.stack([s[1] for s in steps]).long()
ref["step.val"] = torch.stack([s[2] for s in steps]).float()

# the image
text = tokenizer.decode(toks.tolist(), skip_special_tokens=False)
mm = gu.multimodal_decode(text, tokenizer, vq_model)
ims = [p for k, p in mm if k == "image"]
assert len(ims) == 1, [k for k, _ in mm]
ims[0].save(os.path.join(out, "emu35_release.png"))
ref["png"] = torch.from_numpy(np.asarray(ims[0]).copy())
tl = toks.tolist()
i0 = tl.index(special_ids["IMG"]) + 1
i1 = tl.index(special_ids["EOI"])
rows = [[]]
for t in tl[i0:i1]:
    if t == special_ids["EOL"]:
        rows.append([])
    else:
        rows[-1].append(t - 151854)
grid = torch.tensor([r for r in rows if r], device=dev)
with torch.no_grad():
    ref["vq.image"] = vq_model.decode_code(grid[None], shape=(1, *grid.shape, 256)).float().cpu()
ref["vq.codes"] = grid.flatten().cpu().long()

# teacher-forced positions: a few in the prompt, the steps that write the
# image start, its size and the first visual tokens, and some later ones
L = ids.shape[1]
seq = torch.cat([ids[0], toks.to(dev)])[None]
steps_at = sorted(set([0, 1, 2, i0 - 1] + list(range(i0, i0 + 8)) + [i0 + G, i0 + G + 1, i0 + G + 2]
                      + [i0 + (j * (i1 - i0)) // 6 for j in range(1, 6)] + [i1 - 1]))
pos = sorted(set([1, L // 2] + [L - 1 + k for k in steps_at]))
LAYERS = [1, 16, 32, 48, 64]
P = torch.tensor(pos, device=dev)
with torch.no_grad():
    o = model.model(seq, use_cache=False, output_hidden_states=True)
    for k in LAYERS:
        ref[f"hid.bf16.L{k}"] = o.hidden_states[k][0, P].float().cpu()
    ref["logits.bf16"] = model.lm_head(o.last_hidden_state[0, P]).float().cpu()
    del o
    torch.cuda.empty_cache()

    # F32 yardstick, one layer at a time
    def f32_pass(seq, keep=None):
        """the decoder at F32 on seq (1, T): the final hidden states (T, D);
        keep: put the hidden states after LAYERS at P into ref"""
        h = model.model.embed_tokens(seq).float()
        T = seq.shape[1]
        pids = torch.arange(T, device=dev)[None]
        mask = None
        if ATTN != "flash_attention_2":
            mask = me._prepare_4d_causal_attention_mask(None, (1, T), h, 0)  # eager: an explicit causal mask
        nl = len(model.model.layers)
        for i, layer in enumerate(model.model.layers):
            l32 = copy.deepcopy(layer).float()
            re_ = l32.self_attn.rotary_emb  # the release's tables are in the default dtype (BF16): F32 here
            re_.inv_freq = 1.0 / (re_.base ** (torch.arange(0, re_.dim, 2, device=dev).float() / re_.dim))
            re_._set_cos_sin_cache(seq_len=T, device=dev, dtype=torch.float32)
            h = l32(h, attention_mask=mask, position_ids=pids, use_cache=False)[0]
            del l32
            if i + 1 == nl:
                h = copy.deepcopy(model.model.norm).float()(h)
            if keep and i + 1 in LAYERS:
                ref[f"hid.f32.L{i + 1}"] = h[0, P].cpu()
        return h[0]

    W = model.lm_head.weight

    def logits32(hrows):
        return torch.cat([hrows @ W[j:j + 32768].float().T for j in range(0, W.shape[0], 32768)], dim=1)

    t0 = time.time()
    r0 = model.model.layers[0].self_attn.rotary_emb
    print("release rotary tables", r0.cos_cached.dtype, "inv_freq", r0.inv_freq.dtype)
    hc = f32_pass(seq, keep=True)
    ref["logits.f32"] = logits32(hc[P]).cpu()
    # every guided step's processed scores at F32: the unconditional
    # sequence is uids + the tokens from <|image start|> on, as the
    # release's processor feeds it
    kept = ref["step.kept"]
    b0 = tl.index(special_ids["BOI"])
    useq = torch.cat([uids[0], toks[b0:].to(dev)])[None]
    hu = f32_pass(useq)
    Lu = uids.shape[1]
    guided = [k for k in range(i0, i1) if kept[k] > 1]
    gi, gv = [], []
    for c in range(0, len(guided), 64):
        ks = guided[c:c + 64]
        lc = torch.log_softmax(logits32(hc[[L - 1 + k for k in ks]]), dim=-1)
        lu = torch.log_softmax(logits32(hu[[Lu + k - 1 - b0 for k in ks]]), dim=-1)
        sc = cfg.classifier_free_guidance * (lc - lu) + lu
        sc[:, :151854] = -math.inf
        v, i = torch.topk(sc, 64)
        gi.append(i.cpu())
        gv.append(v.cpu())
    ref["f32step.steps"] = torch.tensor(guided).long()
    ref["f32step.idx"] = torch.cat(gi).long()
    ref["f32step.val"] = torch.cat(gv).float()
    rel_arg = (ref["step.idx"][guided, 0] == ref["f32step.idx"][:, 0]).float().mean().item()
    print(f"f32 yardstick in {time.time() - t0:.1f} s; release argmax as F32 on {len(guided)} guided steps: {rel_arg:.3f}", flush=True)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


for k in LAYERS:
    print(f"hidden L{k}: release bf16 vs f32 rel {rel(ref[f'hid.bf16.L{k}'], ref[f'hid.f32.L{k}']):.4g}")
lb, lf = ref["logits.bf16"], ref["logits.f32"]
print(f"logits: release bf16 vs f32 rel {rel(lb, lf):.4g}, argmax agree {(lb.argmax(1) == lf.argmax(1)).float().mean().item():.3f}")

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "emu35.ref.safetensors"))
meta = {"question": question, "prompt": prompt, "grid": G, "seed": SEED, "attn": ATTN,
        "guidance": cfg.classifier_free_guidance, "max_new_tokens": cfg.sampling_params["max_new_tokens"],
        "positions": pos, "steps_at": steps_at, "layers": LAYERS, "image_start": i0, "image_end": i1,
        "load_s": load_s, "gen_s": gen_s, "gen_tokens": len(toks), "mem_load_gib": mem_load / 2**30,
        "mem_gen_gib": mem_gen / 2**30, "text": [p for k, p in mm if k == "text"]}
json.dump(meta, open(os.path.join(out, "emu35.ref.json"), "w"), indent=1)
print("wrote", out, json.dumps({k: meta[k] for k in ("gen_tokens", "gen_s", "mem_gen_gib", "image_start", "image_end")}))
