#!/usr/bin/env python3
"""Qwen3.5's MTP draft head: fixtures for models/qwen3_5_mtp_test.go.

    python -I scripts/verify/ref_qwen35_mtp.py models/testdata/qwen35

writes tiny-mtp/ (dense) and tiny-mtp-moe/ (qwen3_5_moe, the head's experts
one tensor each as Qwen3.5-35B-A3B ships them): seeded random checkpoints in
BF16 with mtp.* tensors named and shaped as the published ones, and
tiny-mtp*.ref.safetensors, what the head computes on them.

transformers drops mtp.*, so the head is written out here after vLLM's
vllm/model_executor/models/qwen3_5_mtp.py (Qwen3_5MultiTokenPredictor) and
SGLang's sglang/srt/models/qwen3_5_mtp.py, read and not run:

    e = pre_fc_norm_embedding(embed(t+1))
    h = pre_fc_norm_hidden(h_t)            h_t after the main model's norm
    x = fc(cat([e, h]))
    x = decoder layer, layer_type full_attention, position t
    h' = norm(x); logits = lm_head(h')     (token t+2)

The norms are the zero-centred Qwen3_5RMSNorm and the layer is transformers'
own Qwen3_5DecoderLayer, the class vLLM's is written after. Further drafts
feed h' back with the drafted token at the next position (vLLM's
target_dependent_ar speculator).
"""
import copy, json, os, sys
import torch
from safetensors.torch import load_file, save_file
from transformers import (Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig, Qwen3_5TextConfig)
from transformers.models.qwen3_5 import modeling_qwen3_5 as dense
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

root = sys.argv[1]
common = dict(
    vocab_size=128, hidden_size=64, num_hidden_layers=4,
    layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
    num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
    linear_conv_kernel_dim=4, max_position_embeddings=512,
    rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [2, 1, 1], "mrope_interleaved": True})


class MTP(torch.nn.Module):
    def __init__(self, mod, pre, cfg):
        super().__init__()
        cfg = copy.deepcopy(cfg)
        cfg.layer_types, cfg.num_hidden_layers = ["full_attention"], 1
        Norm = getattr(mod, pre + "RMSNorm")
        self.pre_fc_norm_embedding = Norm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Norm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.fc = torch.nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.layers = torch.nn.ModuleList([getattr(mod, pre + "DecoderLayer")(cfg, 0)])
        self.norm = Norm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, emb, hidden, rotary):  # one causal sequence from position 0
        x = self.fc(torch.cat([self.pre_fc_norm_embedding(emb), self.pre_fc_norm_hidden(hidden)], -1))
        T = x.shape[1]
        pos = torch.arange(T)[None]
        mask = torch.full((T, T), float("-inf"), dtype=x.dtype).triu(1)[None, None]
        x = self.layers[0](x, position_embeddings=rotary(x, pos[None].expand(3, 1, T)), attention_mask=mask,
                           position_ids=pos)
        return self.norm(x[0] if isinstance(x, tuple) else x)


def build(name, cls, cfg, mod, pre, seed):
    out = os.path.join(root, name)
    torch.manual_seed(seed)
    cfg._attn_implementation = "eager"
    main, head = cls(cfg).eval(), MTP(mod, pre, cfg).eval()
    with torch.no_grad():
        for m in (main, head):
            for n, p in m.named_parameters():
                if "norm" in n or "A_log" in n or "dt_bias" in n:
                    p.add_(0.2 * torch.randn_like(p))
                elif p.dim() >= 2 and "conv1d" not in n:
                    p.normal_(0, 1.5 * p.shape[-1] ** -0.5)
    main, head = main.to(torch.bfloat16), head.to(torch.bfloat16)
    main.save_pretrained(out, safe_serialization=True)
    path = os.path.join(out, "model.safetensors")
    W = load_file(path)
    for n, p in head.state_dict().items():
        if ".experts." not in n:
            W["mtp." + n] = p.contiguous().clone()
            continue
        # transformers stacks the routed experts; the checkpoints ship the
        # head's one by one, gate and up apart.
        stem, proj = n.split(".experts.")
        for e in range(p.shape[0]):
            parts = zip(("gate_proj", "up_proj"), p[e].chunk(2, 0)) if proj == "gate_up_proj" else [(proj, p[e])]
            for q, t in parts:
                W[f"mtp.{stem}.experts.{e}.{q}.weight"] = t.contiguous().clone()
    save_file(W, path, metadata={"format": "pt"})
    c = json.load(open(os.path.join(out, "config.json")))
    c["mtp_num_hidden_layers"], c["mtp_use_dedicated_embeddings"] = 1, False
    json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=1, sort_keys=True)
    gc = os.path.join(out, "generation_config.json")
    if os.path.exists(gc):
        os.remove(gc)

    ids = [(37 * i + 11) % cfg.vocab_size for i in range(21)]
    ref = {"ids": torch.tensor(ids)}
    for tag, dt in (("f32", torch.float32), ("bf16", torch.bfloat16)):
        m = cls.from_pretrained(out, dtype=dt, attn_implementation="eager").eval()
        h = head.to(dt)
        with torch.no_grad():
            hs = m.model(input_ids=torch.tensor([ids])).last_hidden_state  # after the final norm
            T = len(ids) - 1
            ref[tag + ".main"] = hs[0].float().contiguous().clone()
            hid, toks = hs[:, :T], ids[1:]
            draft = []
            for step in range(3):
                o = h(m.model.embed_tokens(torch.tensor([toks])), hid, m.model.rotary_emb)
                logits = m.lm_head(o)[0].float()
                if step == 0:
                    ref[tag + ".hidden"], ref[tag + ".logits"] = o[0].float().contiguous(), logits.contiguous()
                draft.append(int(logits[-1].argmax()))
                ref[f"{tag}.last{step}"] = logits[-1].contiguous().clone()
                hid, toks = torch.cat([hid, o[:, -1:]], 1), toks + [draft[-1]]
            ref[tag + ".draft"] = torch.tensor(draft)
            print(name, tag, "drafts", draft)
    save_file(ref, os.path.join(root, name + ".ref.safetensors"))
    print(sorted(k for k in W if k.startswith("mtp."))[:20], sum(t.numel() for t in W.values()))


build("tiny-mtp", Qwen3_5ForCausalLM, Qwen3_5TextConfig(**common, intermediate_size=96, tie_word_embeddings=True), dense, "Qwen3_5", 3)
build("tiny-mtp-moe", Qwen3_5MoeForCausalLM,
      Qwen3_5MoeTextConfig(**common, moe_intermediate_size=32, shared_expert_intermediate_size=48, num_experts=4,
                           num_experts_per_tok=2, tie_word_embeddings=False), moe, "Qwen3_5Moe", 4)
