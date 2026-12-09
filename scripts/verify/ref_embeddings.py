"""Tiny-weight references for Light's text embedders (models/text_embed.go).

Usage: python -I ref_embeddings.py <light>/models/testdata/embed-tiny

Builds four small random models from the transformers classes (F32, CPU,
eager attention) and saves, per model, a Hugging Face style folder
(config.json, model.safetensors, modules.json, 1_Pooling/config.json) and
ref.safetensors with the token rows, the last hidden states and the
sentence-transformers pipeline output (pool, then L2-normalise):

  roberta/     RobertaModel (positions from padding_idx + 1, pooler kept),
               a right-padded batch of two rows, mean pooling
  modernbert/  ModernBertModel (layers 0 and 3 global, 1 and 2 local with a
               4-token half window, RoPE 160000 / 10000, GeGLU, no biases),
               a padded batch, mean pooling
  qwen3/       Qwen3Model (Qwen3-Embedding: bare keys, tied embeddings),
               two rows run alone, last-token pooling
  nemotron/    Mistral3Model with a ministral3 text model made bidirectional
               (text_config.is_causal false, as nvidia/Nemotron-3.5-Embed),
               YaRN RoPE and Llama 4 query scaling from position 8, a tiny
               Pixtral tower (skipped by Light), mean pooling

sentence-transformers is not needed: its Pooling and Normalize modules are a
few lines, written out below as in its source (mean over the attention mask;
last token = the last unmasked position).
"""
import json
import os
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import (
    ModernBertConfig, ModernBertModel, Qwen3Config, Qwen3Model, RobertaConfig, RobertaModel,
)
from transformers.models.mistral3 import Mistral3Config, Mistral3Model


def randomize(m, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() == 1 and ("norm" in name.lower() or "LayerNorm" in name) and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))


def pool(hidden, mask, mode):
    m = mask.unsqueeze(-1).to(hidden.dtype)
    if mode == "mean":
        v = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    elif mode == "lasttoken":
        last = mask.sum(1) - 1
        v = hidden[torch.arange(hidden.shape[0]), last]
    else:
        v = hidden[:, 0]
    return F.normalize(v, p=2, dim=1)


def save_folder(d, model, pooling, dim):
    os.makedirs(os.path.join(d, "1_Pooling"), exist_ok=True)
    model.config.save_pretrained(d)
    sd = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(d, "modules.json"), "w") as f:
        json.dump([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
            {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
        ], f, indent=2)
    with open(os.path.join(d, "1_Pooling", "config.json"), "w") as f:
        json.dump({"word_embedding_dimension": dim,
                   "pooling_mode_cls_token": pooling == "cls",
                   "pooling_mode_mean_tokens": pooling == "mean",
                   "pooling_mode_max_tokens": False,
                   "pooling_mode_mean_sqrt_len_tokens": False,
                   "pooling_mode_weightedmean_tokens": False,
                   "pooling_mode_lasttoken": pooling == "lasttoken",
                   "include_prompt": True}, f, indent=2)


def encoder_case(d, model, ids, mask, pooling):
    model.eval()
    with torch.no_grad():
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    emb = pool(h, mask, pooling)
    save_folder(d, model, pooling, h.shape[-1])
    save_file({"input_ids": ids.contiguous(), "attention_mask": mask.contiguous(),
               "hidden": h.contiguous(), "embeddings": emb.contiguous()}, os.path.join(d, "ref.safetensors"))
    print(d, "hidden", tuple(h.shape), "emb[0][:4]", emb[0, :4].tolist())


def decoder_case(d, model, rows, pooling, check_bidirectional=False):
    """Each row runs alone (no padding), as Light's decoder embedders do."""
    model.eval()
    out = {}
    embs = []
    for i, r in enumerate(rows):
        ids = torch.tensor([r])
        mask = torch.ones_like(ids)
        with torch.no_grad():
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
        embs.append(pool(h, mask, pooling)[0])
        out[f"ids_{i}"] = ids[0].contiguous()
        out[f"hidden_{i}"] = h[0].contiguous()
        if check_bidirectional and i == 0:
            # The first position must see the later ones (not causal).
            with torch.no_grad():
                h2 = model(input_ids=ids[:, :1], attention_mask=mask[:, :1]).last_hidden_state
            assert (h2[0, 0] - h[0, 0]).abs().max() > 1e-3, "text model is causal"
    out["embeddings"] = torch.stack(embs).contiguous()
    save_folder(d, model, pooling, out["embeddings"].shape[-1])
    save_file(out, os.path.join(d, "ref.safetensors"))
    print(d, "rows", [len(r) for r in rows], "emb[0][:4]", out["embeddings"][0, :4].tolist())


def main(root):
    torch.set_grad_enabled(False)
    g = torch.Generator().manual_seed(0)

    # RoBERTa: <s>=0, <pad>=1, </s>=2; positions start at padding_idx + 1.
    cfg = RobertaConfig(vocab_size=96, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=64, max_position_embeddings=24, type_vocab_size=1,
                        layer_norm_eps=1e-5, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    cfg._attn_implementation = "eager"
    m = RobertaModel(cfg, add_pooling_layer=True)
    randomize(m, 1)
    ids = torch.full((2, 12), 1, dtype=torch.long)
    mask = torch.zeros(2, 12, dtype=torch.long)
    for b, n in enumerate((12, 7)):
        ids[b, 0], ids[b, n - 1] = 0, 2
        ids[b, 1:n - 1] = torch.randint(3, 96, (n - 2,), generator=g)
        mask[b, :n] = 1
    encoder_case(os.path.join(root, "roberta"), m, ids, mask, "mean")

    # ModernBERT: global every 3 layers, local half window 4 (local_attention 8).
    cfg = ModernBertConfig(vocab_size=96, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                           intermediate_size=48, max_position_embeddings=64, global_attn_every_n_layers=3,
                           local_attention=8, global_rope_theta=160000.0, local_rope_theta=10000.0,
                           pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1, sep_token_id=2,
                           norm_eps=1e-5, hidden_activation="gelu")
    cfg._attn_implementation = "eager"
    m = ModernBertModel(cfg)
    randomize(m, 2)
    ids = torch.zeros(2, 14, dtype=torch.long)
    mask = torch.zeros(2, 14, dtype=torch.long)
    for b, n in enumerate((14, 9)):
        ids[b, 0], ids[b, n - 1] = 1, 2
        ids[b, 1:n - 1] = torch.randint(3, 96, (n - 2,), generator=g)
        mask[b, :n] = 1
    encoder_case(os.path.join(root, "modernbert"), m, ids, mask, "mean")

    # Qwen3-Embedding: causal decoder, last-token pooling (the appended <|endoftext|>).
    cfg = Qwen3Config(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
                      rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True,
                      bos_token_id=95, eos_token_id=95, pad_token_id=95)
    cfg._attn_implementation = "eager"
    m = Qwen3Model(cfg)
    randomize(m, 3)
    rows = [torch.randint(0, 95, (10,), generator=g).tolist() + [95],
            torch.randint(0, 95, (5,), generator=g).tolist() + [95]]
    decoder_case(os.path.join(root, "qwen3"), m, rows, "lasttoken")

    # Nemotron 3.5 Embed: Mistral3Model, bidirectional ministral3 text model.
    text = dict(model_type="ministral3", vocab_size=96, hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                max_position_embeddings=128, rms_norm_eps=1e-5, tie_word_embeddings=True,
                is_causal=False, pad_token_id=11, bos_token_id=1, eos_token_id=2,
                rope_parameters={"rope_type": "yarn", "type": "yarn", "rope_theta": 1000000.0, "factor": 16.0,
                                 "original_max_position_embeddings": 8, "beta_fast": 32.0, "beta_slow": 1.0,
                                 "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1,
                                 "apply_yarn_scaling": False})
    vision = dict(model_type="pixtral", hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                  num_attention_heads=2, head_dim=8, image_size=28, patch_size=14, num_channels=3)
    cfg = Mistral3Config(text_config=text, vision_config=vision, image_token_index=10, spatial_merge_size=2,
                         tie_word_embeddings=True)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    m = Mistral3Model(cfg)
    assert m.language_model.config.is_causal is False
    randomize(m, 4)
    rows = [torch.randint(12, 96, (18,), generator=g).tolist(), torch.randint(12, 96, (6,), generator=g).tolist()]
    decoder_case(os.path.join(root, "nemotron"), m, rows, "mean", check_bidirectional=True)


if __name__ == "__main__":
    main(sys.argv[1])
