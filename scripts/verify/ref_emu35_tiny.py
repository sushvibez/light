#!/usr/bin/env python3
"""Emu3.5 tiny references (torch, CPU, F32) for diffusion/emu35_test.go.

    python -I scripts/verify/ref_emu35_tiny.py <Emu3.5 checkout> <VQ code folder> <out> [<transformers 4.48.2 site dir>]

<Emu3.5 checkout> is github.com/baaivision/Emu3.5 (8fcf1da) with its
src/tokenizer_emu3_ibq/ holding emu3.tiktoken and emu3_vision_tokens.txt (as
in the repo; the same files as BAAI/Emu3.5-Image's). <VQ code folder> holds
BAAI/Emu3.5-VisionTokenizer's configuration_emu3p5visionvq.py and
modeling_emu3p5visionvq.py. The release pins transformers 4.48.2: give its
site folder (pip install --target <dir> --no-deps transformers==4.48.2
tokenizers==0.21.0 huggingface_hub==0.27.1 omegaconf==2.3.0
antlr4-python3-runtime==4.9.3) when the installed one is newer.

Writes a seeded tiny release to <out>:

  config.json, lm.safetensors   an Emu3 decoder (2 layers, width 32, the real
                                vocabulary of 151918 = 151854 text and marker
                                ids + 64 codes) without its embedding and LM
                                head: both come from emu35Table (also in the
                                Go test), too large to keep
  vq/config.json, vq/model.safetensors
                                the vision tokenizer (16x, 64 codes), BF16

and ref.safetensors / ref.json from the release's own code: the VQ (IBQ
and the Hub's Emu3p5VisionVQModel, which agree) on a random image, and
four runs of its generate() (HF generate with its CFG logits processor,
torch's CPU generator) with every step's processed scores kept where
finite (<run>.fidx / .fval, offsets .fptr):

  text  the t2i prompt, 4 text tokens (text top-k 1024, top-p 0.9)
  t2i   the t2i prompt + <|image start|>, size 3*4 given, guidance 5:
        the image and 2 text tokens after it; <run>.image is decode_code's
        output and <run>.png the uint8 image multimodal_decode returns
  auto  no size: the size digits are drawn, then 12 visual tokens
  x2i   one reference image (ref.src, 70 x 50) through build_image, the
        x2i template and unconditional prompt with it, guidance 3
"""
import json, os, shutil, sys, tempfile, types

src, vqcode, out = sys.argv[1], sys.argv[2], sys.argv[3]
if len(sys.argv) > 4:
    sys.path.insert(0, sys.argv[4])
sys.path.insert(1, src)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file, load_file  # noqa: E402
import transformers  # noqa: E402

assert transformers.__version__ == "4.48.2", transformers.__version__
from src.emu3p5 import Emu3ForCausalLM, Emu3Config  # noqa: E402
from src.utils import generation_utils as gu  # noqa: E402
from src.utils.model_utils import build_emu3p5  # noqa: E402
from src.utils.input_utils import build_image  # noqa: E402

torch.manual_seed(0)
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(os.path.join(out, "vq"))
tmp = tempfile.mkdtemp()

# --- the vision tokenizer ------------------------------------------------------
vq_cfg = {
    "architectures": ["Emu3p5VisionVQModel"], "model_type": "Emu3p5VisionVQ",
    "attn_resolutions": [16], "ch": 32, "ch_mult": [2, 1, 1, 1, 1], "codebook_size": 64,
    "double_z": False, "dropout": 0.0, "embed_dim": 256, "in_channels": 3, "num_res_blocks": 1,
    "out_ch": 3, "resolution": 256, "z_channels": 8, "torch_dtype": "float32",
}
json.dump(vq_cfg, open(os.path.join(out, "vq", "config.json"), "w"), indent=2)
# the Hub files import each other relatively: load the folder as a package
import importlib  # noqa: E402
sys.path.insert(2, os.path.dirname(os.path.abspath(vqcode)))
_pkg = os.path.basename(os.path.abspath(vqcode))
Emu3p5VisionVQConfig = importlib.import_module(_pkg + ".configuration_emu3p5visionvq").Emu3p5VisionVQConfig
Emu3p5VisionVQModel = importlib.import_module(_pkg + ".modeling_emu3p5visionvq").Emu3p5VisionVQModel

hfvq = Emu3p5VisionVQModel(Emu3p5VisionVQConfig(**{k: v for k, v in vq_cfg.items() if k not in ("architectures", "model_type")}))
sd = {}
for k, v in hfvq.state_dict().items():  # random weights with norms and biases away from 1 / 0
    if k.endswith("embedding.weight"):
        sd[k] = torch.randn_like(v)
    elif v.ndim == 1:
        sd[k] = (1.0 if "norm" in k and k.endswith("weight") else 0.0) + 0.1 * torch.randn_like(v)
    else:
        fan = v[0].numel()
        sd[k] = torch.randn_like(v) / fan ** 0.5
sd = {k: v.bfloat16().contiguous() for k, v in sd.items()}
save_file(sd, os.path.join(out, "vq", "model.safetensors"))
sd = {k: v.float() for k, v in sd.items()}
hfvq.load_state_dict(sd)
hfvq.eval()
# the release's local-folder path: IBQ from config.yaml + model.ckpt
vqdir = os.path.join(tmp, "vq")
os.makedirs(vqdir)
dd = {k: vq_cfg[k] for k in ("double_z", "z_channels", "resolution", "in_channels", "out_ch", "ch", "ch_mult", "num_res_blocks", "attn_resolutions", "dropout")}
import yaml  # noqa: E402
yaml.safe_dump({"ddconfig": dd, "n_embed": vq_cfg["codebook_size"], "embed_dim": vq_cfg["embed_dim"]}, open(os.path.join(vqdir, "config.yaml"), "w"))
torch.save(sd, os.path.join(vqdir, "model.ckpt"))

ref = {}
meta = {}
with torch.no_grad():
    img = torch.rand(1, 3, 48, 80) * 2 - 1
    ref["vq.image"] = img
    from src.vision_tokenizer import build_vision_tokenizer
    ibq = build_vision_tokenizer("ibq", vqdir, device="cpu")
    z = ibq.quant_conv(ibq.encoder(img))
    _, _, (_, _, codes) = ibq.encode(img)
    _, _, (_, _, codes_hf) = hfvq.encode(img)
    assert torch.equal(codes.flatten(), codes_hf.flatten())
    ref["vq.z"] = z
    ref["vq.codes"] = codes.flatten().long()
    dec = ibq.decode_code(codes.flatten(), shape=(1, 3, 5, 256))
    dec_hf = hfvq.decode_code(codes.flatten(), shape=(1, 3, 5, 256))
    print("vq decode ibq vs hub class", (dec - dec_hf).abs().max().item())
    ref["vq.decoded"] = dec

# --- the decoder -------------------------------------------------------------------
V = 151854 + vq_cfg["codebook_size"]
D = 32
lm_cfg = {
    "architectures": ["Emu3ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "boi_token_id": 151852, "bos_token_id": 151849, "eof_token_id": 151847, "eoi_token_id": 151853,
    "eol_token_id": 151846, "eos_token_id": 151850, "head_dim": 8, "hidden_act": "silu", "hidden_size": D,
    "image_area": 518400, "img_token_id": 151851, "initializer_range": 0.02, "intermediate_size": 64,
    "max_position_embeddings": 4096, "max_window_layers": 28, "model_type": "Emu3", "num_attention_heads": 4,
    "num_hidden_layers": 2, "num_key_value_heads": 2, "pad_token_id": 151643, "pretraining_tp": 1,
    "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000, "sliding_window": 4096,
    "tie_word_embeddings": False, "torch_dtype": "float32", "transformers_version": "4.52.0",
    "use_cache": True, "use_sliding_window": False, "vocab_size": V,
}
json.dump(lm_cfg, open(os.path.join(out, "config.json"), "w"), indent=2)


def emu35_table(rows, cols, salt):
    """emu35Table in diffusion/emu35_test.go: a hash of (row, col) in [-0.5, 0.5) x scale."""
    r = np.arange(rows, dtype=np.uint64)[:, None]
    c = np.arange(cols, dtype=np.uint64)[None, :]
    h = (r * np.uint64(2654435761) + c * np.uint64(40503) + np.uint64(salt)) % np.uint64(1 << 32)
    h = (h * np.uint64(2246822519)) % np.uint64(1 << 32)
    h ^= h >> np.uint64(13)
    return ((h.astype(np.float64) / 4294967296.0 - 0.5)).astype(np.float32)


lm = {}
model_cfg = Emu3Config(**{k: v for k, v in lm_cfg.items() if k not in ("architectures",)})
model_cfg._attn_implementation = "eager"
tmpl_model = Emu3ForCausalLM(model_cfg)
for k, v in tmpl_model.state_dict().items():
    if k in ("model.embed_tokens.weight", "lm_head.weight"):
        continue
    if v.ndim == 1:
        lm[k] = 1.0 + 0.2 * torch.randn_like(v)
    else:
        lm[k] = torch.randn_like(v) / v.shape[1] ** 0.5
save_file({k: v.contiguous() for k, v in lm.items()}, os.path.join(out, "lm.safetensors"))
lm["model.embed_tokens.weight"] = torch.from_numpy(emu35_table(V, D, 1))
lm["lm_head.weight"] = torch.from_numpy(emu35_table(V, D, 2)) * 4
mdir = os.path.join(tmp, "model")
os.makedirs(mdir)
json.dump(lm_cfg, open(os.path.join(mdir, "config.json"), "w"))
save_file({k: v.contiguous() for k, v in lm.items()}, os.path.join(mdir, "model.safetensors"))

# build_emu3p5 as the release calls it, on the CPU in F32 with eager attention
# (flash_attn is CUDA only; eager runs the same q/k norms)
_fp = Emu3ForCausalLM.from_pretrained.__func__


def _from_pretrained(cls, *a, **k):
    k.update(attn_implementation="eager", torch_dtype=torch.float32)
    k.pop("device_map", None)
    return _fp(cls, *a, **k)


Emu3ForCausalLM.from_pretrained = classmethod(_from_pretrained)
model, tokenizer, vq_model = build_emu3p5(mdir, os.path.join(src, "src", "tokenizer_emu3_ibq"), vqdir,
                                          vq_type="ibq", model_device="cpu", vq_device="cpu")

# The release's t2i / x2i configs (imported from a scratch folder: they set up a log file).
cwd = os.getcwd()
os.chdir(tmp)
sys.path.insert(0, os.path.join(src, "configs"))
import builtins  # noqa: E402
_print = builtins.print
import example_config_t2i as c_t2i  # noqa: E402
import example_config_x2i as c_x2i  # noqa: E402
builtins.print = _print
os.chdir(cwd)

special_ids = {k: tokenizer.encode(v)[0] for k, v in c_t2i.special_tokens.items()}
BOI = special_ids["BOI"]
meta["special"] = special_ids

# Record what the release's logits processor returns at every step.
steps = []
_build = gu.build_logits_processor


def _recording(*a, **k):
    p = _build(*a, **k)

    class Rec:
        def __call__(self, input_ids, scores):
            s = p(input_ids, scores)
            steps.append(s[0].detach().clone())
            return s
    return Rec()


gu.build_logits_processor = _recording


def cfg_of(base, **over):
    c = types.SimpleNamespace()
    for k in ("unconditional_type", "classifier_free_guidance", "special_tokens", "image_area"):
        setattr(c, k, getattr(base, k))
    c.sampling_params = dict(base.sampling_params)
    c.special_token_ids = special_ids
    c.streaming = False
    for k, v in over.items():
        if k == "max_new_tokens":
            c.sampling_params[k] = v
        else:
            setattr(c, k, v)
    return c


def run(name, cfg, prompt, unc_prompt, add_boi, seed, decode):
    steps.clear()
    ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False)
    if add_boi:
        ids = torch.cat([ids, torch.tensor([[BOI]])], dim=1)
    uids = tokenizer.encode(unc_prompt, return_tensors="pt", add_special_tokens=False)
    torch.manual_seed(seed)
    toks = next(gu.generate(cfg, model, tokenizer, ids, uids, None, True))
    toks = torch.as_tensor(np.asarray(toks)).long()
    assert len(steps) == len(toks), (len(steps), len(toks))
    ref[f"{name}.ids"] = ids[0].long()
    ref[f"{name}.uids"] = uids[0].long()
    ref[f"{name}.tokens"] = toks
    idx, val, ptr = [], [], [0]
    for s in steps:
        f = torch.isfinite(s).nonzero().flatten()
        idx.append(f)
        val.append(s[f].float())
        ptr.append(ptr[-1] + len(f))
    ref[f"{name}.fidx"] = torch.cat(idx).long()
    ref[f"{name}.fval"] = torch.cat(val)
    ref[f"{name}.fptr"] = torch.tensor(ptr).long()
    meta.setdefault("runs", {})[name] = {"prompt": prompt, "unc_prompt": unc_prompt, "add_boi": add_boi, "seed": seed,
                                         "guidance": cfg.classifier_free_guidance,
                                         "height": getattr(cfg, "target_height", None), "width": getattr(cfg, "target_width", None),
                                         "max_new_tokens": cfg.sampling_params["max_new_tokens"]}
    print(name, "steps", len(steps), "finite per step", [len(i) for i in idx][:24])
    if decode:
        text = tokenizer.decode([BOI] + toks.tolist(), skip_special_tokens=False)  # the generated image only
        mm = gu.multimodal_decode(text, tokenizer, vq_model)
        ims = [p for k, p in mm if k == "image"]
        assert len(ims) == 1, mm
        ref[f"{name}.png"] = torch.from_numpy(np.asarray(ims[0]).copy())
        # the grid decode_image builds, through decode_code (before the uint8 step)
        i0 = toks.tolist().index(tokenizer.encode(tokenizer.img_token)[0]) + 1
        i1 = toks.tolist().index(special_ids["EOI"])
        rows = [[]]
        for t in toks[i0:i1].tolist():
            if t == special_ids["EOL"]:
                rows.append([])
            else:
                rows[-1].append(t - 151854)
        grid = torch.tensor(rows)
        with torch.no_grad():
            ref[f"{name}.image"] = vq_model.decode_code(grid[None], shape=(1, *grid.shape, vq_cfg["embed_dim"])).float()


question = "a red fox in the snow, 2 trees"
unc_t2i, tmpl_t2i = c_t2i.build_unc_and_template("t2i", False)
p_t2i = tmpl_t2i.format(question=question)
run("text", cfg_of(c_t2i, max_new_tokens=4, target_height=None, target_width=None), p_t2i, unc_t2i, False, 1, False)
run("t2i", cfg_of(c_t2i, max_new_tokens=21, target_height=3, target_width=4), p_t2i, unc_t2i, True, 2, True)
run("auto", cfg_of(c_t2i, max_new_tokens=18, classifier_free_guidance=3.0, target_height=None, target_width=None),
    p_t2i, unc_t2i, True, 3, False)

# x2i: one reference image through build_image (smart_resize to image_area, the VQ)
yy, xx = np.mgrid[0:50, 0:70]
src_img = np.stack([xx * 255 // 69, yy * 255 // 49, (xx * yy) % 256], axis=-1).astype(np.uint8)
ref["ref.src"] = torch.from_numpy(src_img)
cx = cfg_of(c_x2i, max_new_tokens=20, image_area=48 * 64)
image_str = build_image(Image.fromarray(src_img), cx, tokenizer, vq_model)
unc_x2i, tmpl_x2i = c_x2i.build_unc_and_template("x2i", True)
p_x2i = tmpl_x2i.format(question="make it blue").replace("<|IMAGE|>", image_str)
u_x2i = unc_x2i.replace("<|IMAGE|>", image_str)
run("x2i", cx, p_x2i, u_x2i, True, 4, True)
meta["runs"]["x2i"]["image_area"] = 48 * 64
meta["runs"]["x2i"]["question"] = "make it blue"
meta["runs"]["t2i"]["question"] = question

# Tokenizer cases for the Go tokenizer test (needs the real files).
cases = [p_t2i, unc_t2i, "55*73", "Hello, world! 123 4567 it's  two  spaces\n\nnew line",
         "<|image start|>3*4<|image token|><|visual token 000005|><|extra_200|><|image end|>",
         "\u4f60\u597d\uff0c\u4e16\u754c caf\u00e9 \U0001F600"]
meta["tokenizer"] = [{"text": t, "ids": tokenizer.encode(t, add_special_tokens=False)} for t in cases]

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
json.dump(meta, open(os.path.join(out, "ref.json"), "w"), indent=1)
shutil.rmtree(tmp, ignore_errors=True)
print("wrote", out)
