#!/usr/bin/env python3
"""Qwen4 (qwen4_moe) reference for models/qwen4_test.go.

    python -I scripts/verify/ref_qwen4.py models/testdata/qwen4 [transformers_dir]

needs transformers 5.26 or newer (transformers_dir: where a separate one is
installed). Writes a seeded random tiny checkpoint to <root>/tiny, named and
laid out as Qwen/Qwen4-35B-A3B (BF16, fused experts, the n-gram table in
shards, a vision tower, the MTP layer), and the same one quantized as
Qwen/Qwen4-35B-A3B-FP8 to <root>/tiny-fp8 (routed experts and the n-gram table
in FP8). <root>/ref.safetensors has, per checkpoint ("bf16." / "fp8."):

  ids, logits           one forward of a prompt with twice the indexer budget
                        in complete blocks, end-of-text tokens inside
  drift_bf16            mean and largest difference from them of the reference
                        in BF16
  mtp.streams           the residual streams before the last mixer
  mtp.hidden/logits     the MTP layer over (streams[t], embedding of ids[t+1])
  vl.*                  an image prompt: ids, pixels, grid, positions, logits

and n-gram ids of hand-made token lists (ngram.*). It also prints how far the
reference is from itself when the prompt comes in pieces, and the narrowest gap
between the last block the indexer takes and the first it leaves.
"""
import json, os, sys

if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
import torch
from safetensors.torch import load_file, save_file
from transformers.modeling_layers import MtpLayerHC
from transformers.models.qwen4_moe import modeling_qwen4_moe as mod
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

root = sys.argv[1]
EOS, IMG, PARTS = 5, 100, 4
TEXT = dict(
    vocab_size=128, hidden_size=64, num_hidden_layers=6,
    layer_types=["linear_attention", "linear_attention", "full_attention"] * 2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32, attention_bias=False, hidden_act="silu",
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
    linear_conv_kernel_dim=4, output_gate_type="sigmoid", max_position_embeddings=512, rms_norm_eps=1e-6,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    hc_count=4, hc_lowrank=16, ple_layer_ids=[2, 5], ple_embed_dim=32, ple_conv_kernel_size=4, ngram_size=3,
    heads_per_ngram=2, ngram_vocab_size_base=40, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=PARTS,
    indexer_n_heads=8, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=24, indexer_compress_ratio=4,
    bos_token_id=EOS, eos_token_id=EOS, pad_token_id=None, tie_word_embeddings=False, partial_rotary_factor=0.25,
    rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                     "mrope_section": [2, 1, 1], "mrope_interleaved": True})
VISION = dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=2, in_channels=3, patch_size=4, temporal_patch_size=2,
              spatial_merge_size=2, num_position_embeddings=16, out_hidden_size=64, hidden_act="gelu_pytorch_tanh",
              deepstack_visual_indexes=[])
TOP = dict(image_token_id=IMG, video_token_id=101, vision_start_token_id=102, vision_end_token_id=103, tie_word_embeddings=False)


def config():
    c = Qwen4MoeConfig(text_config=dict(TEXT), vision_config=dict(VISION), **TOP)
    for x in (c, c.text_config, c.vision_config):
        x._attn_implementation = "eager"
    return c


def randomize(m):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "ngram_embedding" in n:
                p.normal_(0, 1)
            elif n.endswith("conv1d.weight"):
                p.normal_(0, 0.5)
            elif "norm" in n or "A_log" in n or "dt_bias" in n:
                p.add_(0.3 * torch.randn_like(p))
            elif "index_qk_proj" in n:
                p.normal_(0, 4 * p.shape[-1] ** -0.5)
            elif p.dim() >= 2:
                p.normal_(0, 0.8 * p.shape[-1] ** -0.5)


# mod.select_compression_indices, with the gap at the cut recorded.
gaps = []
select = mod.select_compression_indices


def watched(scores, mask, budget, group_size):
    n = budget // group_size
    S = scores.shape[-2]
    counts = mask[:, -S:]
    for q in range(S):
        c = int(counts[0, q]) // group_size
        if c > n:
            s = scores[0, q, :c].double().sort(descending=True).values
            gaps.append(float(s[n - 1] - s[n]))
    return select(scores, mask, budget, group_size=group_size)


mod.select_compression_indices = watched


def feed(m, ids, pieces):
    cache, out, off = None, [], 0
    for n in pieces:
        r = m(input_ids=ids[:, off:off + n], cache=cache, use_cache=True)
        cache = r.cache
        out.append(r.logits)
        off += n
    assert off == ids.shape[1]
    return torch.cat(out, 1).float()


class MTP(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layer = MtpLayerHC(cfg, mod.Qwen4MoeTextDecoderLayer, mod.Qwen4MoeTextRMSNorm, mod.Qwen4MoeTextGatedResidual, 2)

    # The checkpoint's names for it.
    NAMES = [("layer.enorm.", "mtp.pre_fc_norm_embedding."), ("layer.hnorm.", "mtp.pre_fc_norm_hidden."),
             ("layer.e_proj.", "mtp.fc_embedding."), ("layer.h_proj.", "mtp.fc_hidden."),
             ("layer.mtp_block.", "mtp.layers.0."), ("layer.hyper_connection_mixer.", "mtp.hyper_connection_mixer.")]


def fp8(w, block):
    """w as F8E4M3 with one scale per block, as Qwen's FP8 repos store it."""
    R, C = w.shape[0] // block, w.shape[1] // block
    b = w.float().reshape(R, block, C, block)
    s = b.abs().amax(dim=(1, 3)) / 448.0
    q = (b / s[:, None, :, None]).reshape(w.shape).to(torch.float8_e4m3fn)
    return q, s


def goldens(tag, m, head, out):
    """What the F32 model m and its MTP layer compute."""
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(6, 100, (1, 71), generator=g)
    ids[0, [0, 9, 10, 33]] = EOS  # a first token, two in a row and one later
    ids[0, 50:56] = ids[0, 20:26]
    with torch.no_grad():
        gaps.clear()
        m.model.rope_deltas = None  # an image prompt leaves its offset here, and cached text steps would add it
        full = feed(m, ids, [71])
        print(tag, "pieces:", float((feed(m, ids, [3, 1, 13, 8, 2, 30, 14]) - full).abs().max()),
              "steps:", float((feed(m, ids, [37] + [1] * 34) - full).abs().max()))
        out[tag + ".ids"], out[tag + ".logits"] = ids[0], full[0]

        text = m.model.language_model
        streams = []
        hook = text.hyper_connection_mixer.register_forward_pre_hook(lambda mod_, a: streams.append(a[0]))
        m(input_ids=ids)
        hook.remove()
        T = ids.shape[1] - 1
        pos = torch.arange(T).view(1, 1, -1).expand(3, 1, -1)
        emb = text.embed_tokens(ids[:, 1:])
        rotary = text.rotary_emb(emb, pos)
        mask = mod.create_compression_mask(config=text.config, inputs_embeds=emb, attention_mask=None, cache=None)
        h = head.layer(emb, streams[0][:, :T], rotary, mask, pos[0], None)
        out[tag + ".mtp.streams"], out[tag + ".mtp.hidden"], out[tag + ".mtp.logits"] = streams[0][0], h[0], m.lm_head(h)[0]

        # Two images between text, then steps after them.
        grid = torch.tensor([[1, 8, 12], [1, 4, 4]])
        px = torch.randn((int(grid.prod(1).sum()), 3 * 2 * 4 * 4), generator=g)
        txt = lambda n: torch.randint(6, 100, (n,), generator=g)
        vl = torch.cat([txt(7), torch.tensor([102]), torch.full((24,), IMG), torch.tensor([103]), txt(5),
                        torch.tensor([102]), torch.full((4,), IMG), torch.tensor([103]), txt(6)])[None]
        more = txt(4)
        mm = (vl == IMG).int()
        r = m(input_ids=vl, pixel_values=px, image_grid_thw=grid, mm_token_type_ids=mm, use_cache=True)
        pos3, delta = m.model.get_rope_index(vl, mm_token_type_ids=mm, image_grid_thw=grid)
        logits, cache = [r.logits], r.cache
        for i, t in enumerate(more):
            p = (vl.shape[1] + i + int(delta.flatten()[0]))
            r = m(input_ids=t.view(1, 1), position_ids=torch.full((3, 1, 1), p), cache=cache, use_cache=True)
            logits, cache = logits + [r.logits], r.cache
        merged = m.model.visual(px, grid_thw=grid)
        merged = merged.pooler_output if hasattr(merged, "pooler_output") else merged[1]
        for k, v in dict(ids=torch.cat([vl[0], more]), prompt=torch.tensor([vl.shape[1]]), pixels=px, grid=grid, pos=pos3[:, 0],
                         delta=delta.flatten(), merged=merged, logits=torch.cat(logits, 1)[0]).items():
            out[f"{tag}.vl.{k}"] = v
        print(tag, "narrowest gap at the indexer's cut:", min(gaps), "over", len(gaps), "queries; largest logit", float(full.abs().max()))


def main(seed):
    torch.manual_seed(seed)
    cfg = config()
    m, head = mod.Qwen4MoeForConditionalGeneration(cfg).eval(), MTP(cfg.text_config).eval()
    for x in (m, head):
        randomize(x)
        x.to(torch.bfloat16)
    tiny = os.path.join(root, "tiny")
    m.save_pretrained(tiny, safe_serialization=True)
    path = os.path.join(tiny, "model.safetensors")
    W = load_file(path)
    for n, p in head.state_dict().items():
        for a, b in MTP.NAMES:
            if n.startswith(a):
                W[b + n[len(a):]] = p.contiguous().clone()
    for stem in sorted({n.split(".experts.")[0] for n in W if ".experts.0." in n}):  # one tensor per kind, as published
        take = lambda k: [W.pop(f"{stem}.experts.{e}.{k}.weight") for e in range(TEXT["num_experts"])]
        W[stem + ".experts.gate_up_proj"] = torch.stack([torch.cat(x) for x in zip(take("gate_proj"), take("up_proj"))])
        W[stem + ".experts.down_proj"] = torch.stack(take("down_proj"))
    save_file(W, path, metadata={"format": "pt"})

    def write_config(d, extra):
        c = dict(architectures=["Qwen4MoeForConditionalGeneration"], model_type="qwen4_moe",
                 text_config=dict(TEXT, model_type="qwen4_moe_text", dtype="bfloat16", full_attention_interval=3, mtp_num_hidden_layers=1,
                                  mtp_use_dedicated_embeddings=False, mtp=dict(hybrid=True, layer_types=["full_attention"], num_hidden_layers=1)),
                 vision_config=dict(VISION, model_type="qwen4_moe_vision"), **TOP, **extra)
        json.dump(c, open(os.path.join(d, "config.json"), "w", newline="\n"), indent=1, sort_keys=True)
        gc = os.path.join(d, "generation_config.json")
        if os.path.exists(gc):
            os.remove(gc)

    write_config(tiny, {})
    out = {}
    load = lambda dt: mod.Qwen4MoeForConditionalGeneration.from_pretrained(tiny, dtype=dt, attn_implementation="eager", use_kernels=False).eval()
    m, head = load(torch.float32), head.float()
    goldens("bf16", m, head, out)
    mb = load(torch.bfloat16)  # and its drift: the test's tolerance at BF16

    def drift(tag):
        with torch.no_grad():
            d = torch.stack([(feed(mb, out[tag + ".ids"][None], p) - out[tag + ".logits"])[0].abs() for p in ([71], [37] + [1] * 34)])
        out[tag + ".drift_bf16"] = torch.stack([d.mean(dim=(1, 2)).max(), d.max()])
        print(tag, "BF16 drift: mean, largest", out[tag + ".drift_bf16"].tolist())

    drift("bf16")

    # The FP8 repo: each expert's three matrices and the n-gram shards.
    Q, dense = {}, {}
    block = 16
    for n, w in W.items():
        if ".experts." in n:
            stem, kind = n.split(".experts.")
            if kind.startswith("gate_up_proj"):
                h = w.shape[1] // 2
                for e in range(w.shape[0]):
                    for name, t in (("gate_proj", w[e, :h]), ("up_proj", w[e, h:])):
                        Q[f"{stem}.experts.{e}.{name}.weight"] = t
            elif kind.startswith("down_proj"):
                for e in range(w.shape[0]):
                    Q[f"{stem}.experts.{e}.down_proj.weight"] = w[e]
            else:
                raise ValueError(n)
        else:
            Q[n] = w
    for n in [n for n in Q if ".experts." in n]:
        q, s = fp8(Q[n], block)
        Q[n], Q[n + "_scale_inv"] = q.contiguous(), s.contiguous()
        dense[n] = q.float() * s.repeat_interleave(block, 0).repeat_interleave(block, 1)
    for stem in sorted({n.rsplit(".shard_", 1)[0] for n in Q if ".shard_" in n}):
        shards = [f"{stem}.shard_{i}.weight" for i in range(PARTS)]
        # one BF16 scale for the table; the product is rounded to BF16
        s = (max(Q[n].float().abs().max() for n in shards) / 448.0).to(torch.bfloat16).reshape(1)
        Q[stem + ".weight_scale"] = s.clone()
        for n in shards:
            Q[n] = (Q[n].float() / s.float()).to(torch.float8_e4m3fn).contiguous()
            dense[n] = Q[n].to(torch.bfloat16) * s
    d = os.path.join(root, "tiny-fp8")
    os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in Q.items()}, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    write_config(d, {"quantization_config": dict(quant_method="fp8", weight_block_size=[block, block],
                                                  modules_to_convert=["ple.ple_embedding.ngram_embedding"])})
    with torch.no_grad():
        sd = {**m.state_dict(), **{"head." + k: v for k, v in head.state_dict().items()}}
        for n, t in sd.items():
            if ".experts." in n:
                src = n.replace("head.layer.mtp_block.", "mtp.layers.0.")
                stem, kind = src.split(".experts.")
                for e in range(t.shape[0]):
                    get = lambda k: dense[f"{stem}.experts.{e}.{k}.weight"]
                    t[e].copy_(torch.cat([get("gate_proj"), get("up_proj")]) if kind == "gate_up_proj" else get("down_proj"))
            elif n.endswith("ngram_embedding.weight"):
                stem = n[:-len(".weight")]
                t.copy_(torch.cat([dense[f"{stem}.shard_{i}.weight"] for i in range(PARTS)]).float())
        mb.load_state_dict(m.state_dict())
    goldens("fp8", m, head, out)
    drift("fp8")

    # N-gram ids by themselves.
    emb = m.model.language_model.layers[4].ple.ple_embedding
    toks = torch.tensor([[7, 9, EOS, 11, 127, EOS, EOS, 3, 0, 2, 64]])
    got = []
    emb.ngram_embedding.register_forward_pre_hook(lambda _, a: got.append(a[0]))
    emb(toks, None)
    out["ngram.tokens"], out["ngram.ids"] = toks[0], got[0][0]
    out = {k: v.detach().contiguous().clone() for k, v in out.items()}
    save_file(out, os.path.join(root, "ref.safetensors"))


# A seed whose prompts leave no near ties at the indexer's cut (relu makes many
# scores 0, and which of those torch.topk takes is not defined).
main(int(os.environ.get("SEED", "14")))
