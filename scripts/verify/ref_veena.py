"""Tiny-weight reference for Veena (maya-research/Veena, Apache 2.0).

Usage: python -I ref_veena.py <light testdata dir> <snac checkout>
       python -I ref_veena.py <out dir> --tokenizer <Veena folder>

Veena is a Llama-3.2-3B decoder that writes SNAC 24 kHz codes as tokens.
Its token contract (the model card's generate_speech / decode_snac_tokens):

  prompt  [START_OF_HUMAN] tok("<spk_NAME> text") [END_OF_HUMAN]
          [START_OF_AI] [START_OF_SPEECH]
  reply   7 tokens per SNAC frame, token i of a frame in its own range:
          AUDIO_CODE_BASE_OFFSET + i*4096 + code; stops at END_OF_SPEECH or
          END_OF_AI. Tokens outside the audio ranges are dropped.
  frame   [l0, l1a, l2a, l2b, l1b, l2c, l2d] -> SNAC level 0 gets l0,
          level 1 l1a l1b, level 2 l2a l2b l2c l2d.

with the special tokens at fixed offsets above the Llama-3 text vocabulary
(128256): START_OF_SPEECH +1, END_OF_SPEECH +2, START_OF_HUMAN +3,
END_OF_HUMAN +4, START_OF_AI +5, END_OF_AI +6, audio codes from +10.

The tiny reference scales that layout down (text vocabulary 256, codebook
32) and saves to <testdata>/veena-tiny/:
  - a tiny random LlamaForCausalLM (tied embeddings, llama3 RoPE scaling)
    and its greedy generate() with a repetition penalty (REP) and the card's
    stop tokens, from a prompt built as the card builds it;
  - the card's decode_snac_tokens on a synthetic reply (with non-audio
    tokens mixed in) through the tiny SNAC in testdata/snac-tiny/dw, with
    the decoder noise recorded.

With --tokenizer it encodes a few prompts with the released tokenizer
(transformers AutoTokenizer, add_special_tokens=False, as the card does)
into <out dir>/tokens.json for models/veena_test.go.
"""
import importlib.util
import json
import os
import sys
import types

import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

TEXT_VOCAB = 256
CODEBOOK = 32
# The card samples with 1.05; greedy decoding of a tiny random model repeats
# one token, so the test penalizes harder to exercise the penalty.
REP = 1.6


def contract(base, codebook):
    return dict(START_OF_SPEECH=base + 1, END_OF_SPEECH=base + 2, START_OF_HUMAN=base + 3,
                END_OF_HUMAN=base + 4, START_OF_AI=base + 5, END_OF_AI=base + 6,
                AUDIO_CODE_BASE_OFFSET=base + 10, CODEBOOK=codebook)


def decode_snac_tokens(snac_tokens, snac_model, c):
    """The model card's function with its constants parameterized."""
    if not snac_tokens or len(snac_tokens) % 7 != 0:
        return None
    off = c["AUDIO_CODE_BASE_OFFSET"]
    cb = c["CODEBOOK"]
    codes_lvl = [[] for _ in range(3)]
    llm_codebook_offsets = [off + i * cb for i in range(7)]
    for i in range(0, len(snac_tokens), 7):
        codes_lvl[0].append(snac_tokens[i] - llm_codebook_offsets[0])
        codes_lvl[1].append(snac_tokens[i + 1] - llm_codebook_offsets[1])
        codes_lvl[1].append(snac_tokens[i + 4] - llm_codebook_offsets[4])
        codes_lvl[2].append(snac_tokens[i + 2] - llm_codebook_offsets[2])
        codes_lvl[2].append(snac_tokens[i + 3] - llm_codebook_offsets[3])
        codes_lvl[2].append(snac_tokens[i + 5] - llm_codebook_offsets[5])
        codes_lvl[2].append(snac_tokens[i + 6] - llm_codebook_offsets[6])
    hierarchical_codes = []
    for lvl_codes in codes_lvl:
        tensor = torch.tensor(lvl_codes, dtype=torch.int32).unsqueeze(0)
        if torch.any((tensor < 0) | (tensor > cb - 1)):
            raise ValueError("Invalid SNAC token values")
        hierarchical_codes.append(tensor)
    with torch.no_grad():
        audio_hat = snac_model.decode(hierarchical_codes)
    return audio_hat.squeeze().clamp(-1, 1).cpu().numpy(), codes_lvl


def load_snac(root, folder):
    pkg = types.ModuleType("snac")
    pkg.__path__ = [os.path.join(root, "snac")]
    sys.modules["snac"] = pkg
    for name in ("attention", "layers", "vq", "snac"):
        spec = importlib.util.spec_from_file_location("snac." + name, os.path.join(root, "snac", name + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["snac." + name] = m
        spec.loader.exec_module(m)
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    m = sys.modules["snac.snac"].SNAC(**cfg).float().eval()
    from safetensors.torch import load_file
    m.load_state_dict(load_file(os.path.join(folder, "model.safetensors")))
    return m, sys.modules["snac.layers"]


def tokenizer_ref(out_dir, folder):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    prompts = [
        "<spk_kavya> आज मैंने एक नई तकनीक के बारे में सीखा।",
        "<spk_agastya> Today I learned about a new technology.",
        "<spk_maitri> मैं तो पूरा presentation prepare कर चुका हूं!",
    ]
    out = [{"text": p, "ids": tok.encode(p, add_special_tokens=False)} for p in prompts]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tokens.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for o in out:
        print(len(o["ids"]), o["ids"][:8])


def main():
    if len(sys.argv) > 3 and sys.argv[2] == "--tokenizer":
        return tokenizer_ref(sys.argv[1], sys.argv[3])
    testdata = sys.argv[1]
    d = os.path.join(testdata, "veena-tiny")
    os.makedirs(d, exist_ok=True)
    c = contract(TEXT_VOCAB, CODEBOOK)
    vocab = c["AUDIO_CODE_BASE_OFFSET"] + 7 * CODEBOOK + 5  # a few spare ids, as Veena has
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                      rms_norm_eps=1e-5, rope_theta=500000.0, tie_word_embeddings=True,
                      rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                                    "high_freq_factor": 4.0, "original_max_position_embeddings": 64},
                      bos_token_id=0, eos_token_id=1)
    torch.manual_seed(1)
    m = LlamaForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "embed_tokens" in name:
                p.copy_(torch.randn_like(p))
            elif "norm" in name:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.2 * torch.randn_like(p))
    m.save_pretrained(d)
    g = torch.Generator().manual_seed(2)
    text = torch.randint(0, TEXT_VOCAB, (9,), generator=g).tolist()
    prompt = [c["START_OF_HUMAN"], *text, c["END_OF_HUMAN"], c["START_OF_AI"], c["START_OF_SPEECH"]]
    with torch.no_grad():
        out = m.generate(torch.tensor([prompt]), max_new_tokens=40, do_sample=False, repetition_penalty=REP,
                         eos_token_id=[c["END_OF_SPEECH"], c["END_OF_AI"]], pad_token_id=1)
        logits0 = m(torch.tensor([prompt])).logits[0, -1]
    generated = out[0, len(prompt):].tolist()

    # The contract on a synthetic reply: 3 frames of valid codes with
    # text and control tokens mixed in (dropped by the card's filter).
    snac, layers = load_snac(sys.argv[2], os.path.join(testdata, "snac-tiny", "dw"))
    gen = torch.Generator().manual_seed(4)
    reply = []
    for f in range(4):
        for i in range(7):
            reply.append(c["AUDIO_CODE_BASE_OFFSET"] + i * CODEBOOK + int(torch.randint(0, CODEBOOK, (1,), generator=gen)))
            if (f * 7 + i) % 5 == 2:
                reply.append(int(torch.randint(0, TEXT_VOCAB, (1,), generator=gen)))
    reply.append(c["END_OF_SPEECH"])
    snac_tokens = [t for t in reply if c["AUDIO_CODE_BASE_OFFSET"] <= t < c["AUDIO_CODE_BASE_OFFSET"] + 7 * CODEBOOK]
    noise = []
    ng = torch.Generator().manual_seed(5)

    def forward(blk, x):
        n = torch.randn((x.shape[0], 1, x.shape[2]), generator=ng)
        noise.append(n[0, 0].clone())
        return x + n * blk.linear(x)

    layers.NoiseBlock.forward = forward
    audio, levels = decode_snac_tokens(snac_tokens, snac, c)
    t = {"prompt": torch.tensor(prompt), "generated": torch.tensor(generated, dtype=torch.int64),
         "logits0": logits0.contiguous(), "reply": torch.tensor(reply), "audio": torch.from_numpy(audio).contiguous()}
    for i, n in enumerate(noise):
        t["noise.%d" % i] = n.contiguous()
    for i, lv in enumerate(levels):
        t["codes.%d" % i] = torch.tensor(lv, dtype=torch.int64)
    save_file(t, os.path.join(d, "ref.safetensors"))
    with open(os.path.join(d, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(dict(c, TEXT_VOCAB=TEXT_VOCAB, repetition_penalty=REP), f, indent=1)
    print("generated", generated)
    print("levels", levels)


if __name__ == "__main__":
    main()
