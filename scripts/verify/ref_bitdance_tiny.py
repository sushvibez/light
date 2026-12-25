#!/usr/bin/env python3
"""BitDance tiny references (torch, CPU, F32) for diffusion/bitdance_test.go.

    python -I scripts/verify/ref_bitdance_tiny.py <BitDance checkout> diffusion/testdata/bitdance-tiny

<BitDance checkout> is github.com/shallowdream204/BitDance (59f56e6): its
modeling/ and utils/ folders are imported as they are (flash_attn is
stubbed; the head only calls it past 32 parallel tokens).

Writes a seeded tiny release folder with shallowdream204/BitDance-14B-64x's
layout: a Qwen3 decoder (model.safetensors, config.json), the binary
autoencoder (ae.safetensors, ae_config.json), the diffusion head
(vision_head.safetensors, vision_head_config.json, 4 tokens per step), the
projector (projector.safetensors) and a cut-down byte-level BPE tokenizer
with the release's special tokens. Weights are BF16 (the release's dtype);
the reference casts them to F32 and runs the release's own
BitDanceT2IPipeline.gen_image on them. Then ref.safetensors:

  ae.z / ae.image     a random bit map (1, 32, 4, 6) and the decoder's image
  head.x/t/c/out      one call of the head's network (2, 4, 32 / 2 / 2, 4, 64)
  head.sample         DiffHead.sample(head.c, cfg 4, 3 steps), torch seed 7
  <run>.ids / .uids   the prompt's and the unconditional prompt's tokens
  <run>.cond<i>       the head's condition at step i (LM state + 2-D position)
  <run>.pred<i>       the head's output at step i (before the sign)
  <run>.tokens        the bits (1, 24, 32), patch-major
  <run>.image         the decoded image (1, 3, 8, 12) in [-1, 1]

for run cfg (guidance 4, 3 head steps, seed 11) and nocfg (guidance 1, 2
steps, seed 5). The prompts and settings are in ref.json.
"""
import json, os, shutil, sys, types

import torch
from safetensors.torch import save_file

src, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, normalizers, Regex  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM, set_seed  # noqa: E402

from transformers.cache_utils import DynamicCache  # noqa: E402

# The release targets transformers 4.57, whose caches index as pkv[layer][0]
# (keys); the installed 5.x needs this to read the cached length.
if not hasattr(DynamicCache, "__getitem__"):
    DynamicCache.__getitem__ = lambda self, i: (self.layers[i].keys, self.layers[i].values)
fa = types.ModuleType("flash_attn")  # after transformers, which probes for the real package
fa.flash_attn_func = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("flash_attn stub"))
sys.modules["flash_attn"] = fa

from modeling.vision_encoder.autoencoder import VQModel  # noqa: E402
from modeling.vision_head.flow_head_parallel_x import DiffHead  # noqa: E402
from modeling.utils import MLPconnector  # noqa: E402
from modeling.t2i_pipeline import BitDanceT2IPipeline  # noqa: E402

if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(out)
torch.manual_seed(0)
P = 4  # tokens per step
D = 64  # LLM width
Z = 32  # bits per token
GH, GW = 4, 6  # latent grid; patch 2 -> 8 x 12 images

# --- tokenizer: Qwen's pre-tokenizer, bytes + a few merges, the specials ---
QWEN_SPLIT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
tok = Tokenizer(models.BPE())
tok.normalizer = normalizers.NFC()
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated", invert=False),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
])
tok.decoder = decoders.ByteLevel()
corpus = ["a red fox in the snow", "a photo of a cat on a sofa", "user", "assistant", "the sun over the sea"] * 20
tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>"]
specials += [f"<|res_{i}|>" for i in range(1, 9)] + [f"<|query_{i}|>" for i in range(1, P)]
tok.add_special_tokens(specials)
tok.save(os.path.join(out, "tokenizer.json"))
json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"},
          open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)
V = tok.get_vocab_size()

# --- decoder ---
cfg = Qwen3Config(vocab_size=V, hidden_size=D, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=512, rope_theta=1e6, rms_norm_eps=1e-6,
                  tie_word_embeddings=False, bos_token_id=None, eos_token_id=None, pad_token_id=None)
lm = Qwen3ForCausalLM(cfg)
with torch.no_grad():
    for n, p in lm.named_parameters():
        if "norm" in n:
            p.copy_(1 + 0.1 * torch.randn_like(p))
        else:
            p.copy_(0.08 * torch.randn_like(p))
lm.to(torch.bfloat16).save_pretrained(out)
c = json.load(open(os.path.join(out, "config.json")))
c["architectures"] = ["Qwen3FlexWrapper"]
json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=1)


def randomize(m, scale):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("norm.weight") or ".norm1.weight" in n or ".norm2.weight" in n:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(scale * torch.randn_like(p))


def save_bf16(m, name):
    save_file({k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(out, name))


# --- autoencoder, head, projector ---
ae_cfg = {"gan_decoder": False, "ddconfig": {"double_z": False, "z_channels": Z, "in_channels": 3, "out_ch": 3, "ch": 32, "ch_mult": [1, 2], "num_res_blocks": 1}}
json.dump(ae_cfg, open(os.path.join(out, "ae_config.json"), "w"), indent=4)
ae = VQModel(**ae_cfg)
randomize(ae, 0.06)
save_bf16(ae, "ae.safetensors")
head_cfg = {"ch_target": Z, "ch_cond": D, "ch_latent": 128, "depth_latent": 2, "depth_adanln": 1, "parallel_num": P, "use_swiglu": True}
json.dump(head_cfg, open(os.path.join(out, "vision_head_config.json"), "w"), indent=4)
head = DiffHead(**head_cfg)
randomize(head, 0.06)
save_bf16(head, "vision_head.safetensors")
proj = MLPconnector(Z, D, "gelu_pytorch_tanh")
randomize(proj, 0.15)
save_bf16(proj, "projector.safetensors")

# --- the release's pipeline on the folder, at F32 ---
pipe = BitDanceT2IPipeline(model_path=out, device="cpu")
for m in (pipe.llm_model, pipe.ae, pipe.vision_head, pipe.embed_vision_mlp):
    m.float()
ref = {}
# transformers 4.57's SDPA cut a 4D mask to the key length; gen_image relies
# on it (the unconditional pass reuses the conditional pass's all-true
# mask). 5.x does not, so the cut happens here.
base = pipe.llm_model.model
fwd = base.forward


def cut_mask(*a, attention_mask=None, past_key_values=None, inputs_embeds=None, **k):
    if attention_mask is not None and attention_mask.dim() == 4:
        kv = past_key_values.get_seq_length() + inputs_embeds.shape[1]
        assert bool(attention_mask.all())
        attention_mask = attention_mask[..., :kv]
    return fwd(*a, attention_mask=attention_mask, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **k)


base.forward = cut_mask

g = torch.Generator().manual_seed(3)
z = torch.where(torch.randn(1, Z, GH, GW, generator=g) > 0, 1.0, -1.0)
with torch.no_grad():
    ref["ae.z"], ref["ae.image"] = z, pipe.ae.decode(z)
    hx = torch.randn(2, P, Z, generator=g)
    ht = torch.tensor([0.0, 0.37])
    hc = torch.randn(2, P, D, generator=g)
    ref["head.x"], ref["head.t"], ref["head.c"] = hx, ht, hc
    ref["head.out"] = pipe.vision_head.net(hx, ht, hc)
    torch.manual_seed(7)
    ref["head.sample"] = pipe.vision_head.sample(hc, cfg=4.0, num_sampling_steps=3)

runs = {"cfg": dict(prompt="a red fox in the snow", guidance=4.0, steps=3, seed=11),
        "nocfg": dict(prompt="a cat on a sofa", guidance=1.0, steps=2, seed=5)}
orig_sample = pipe.vision_head.sample
for name, r in runs.items():
    rec = []

    def sample(z, cfg, num_sampling_steps):
        y = orig_sample(z, cfg=cfg, num_sampling_steps=num_sampling_steps)
        rec.append((z.clone(), y.clone()))
        return y

    pipe.vision_head.sample = sample
    cond = f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n"
    ref[name + ".ids"] = torch.tensor(pipe.tokenizer.encode(cond), dtype=torch.int64)
    ref[name + ".uids"] = torch.tensor(pipe.tokenizer.encode("<|im_start|>assistant\n"), dtype=torch.int64)
    toks = []
    orig_decode = pipe.decode_image

    def decode(lat, image_size=None, ps=1):
        toks.append(lat.clone())
        return orig_decode(lat, image_size, ps)

    pipe.decode_image = decode
    set_seed(r["seed"])
    with torch.no_grad():
        img = pipe.gen_image(cond_prompt=cond, uncond_prompt="<|im_start|>assistant\n", guidance_scale=r["guidance"],
                             num_sampling_steps=r["steps"], max_length=GH * GW, num_images=1, image_size=[GH * 2, GW * 2])
    pipe.decode_image = orig_decode
    for i, (zc, y) in enumerate(rec):
        ref[f"{name}.cond{i}"], ref[f"{name}.pred{i}"] = zc, y
    ref[name + ".tokens"], ref[name + ".image"] = toks[0], img
pipe.vision_head.sample = orig_sample

save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
json.dump({"height": GH * 2, "width": GW * 2, "head_sample": {"cfg": 4.0, "steps": 3, "seed": 7}, "runs": runs},
          open(os.path.join(out, "ref.json"), "w"), indent=1)
print({k: tuple(v.shape) for k, v in ref.items()})
for name in runs:
    print(name, "tokens", ref[name + ".ids"].tolist(), "bits+", int((ref[name + ".tokens"] > 0).sum()))
