"""Tiny-weight reference for indic-speak (bodhan-ai/indic-speak, Indic Open
Model License).

Usage: python -I ref_indicspeak.py <light testdata dir> <indic-speak folder> <snac checkout>
       python -I ref_indicspeak.py <out dir> <indic-speak folder> --tokenizer

<indic-speak folder> holds the gated repo's inference.py and vocos/ (model.py,
load.py; the weights are not needed); <snac checkout> the snac package
(hubertsiuzdak/snac or its wheel unpacked).

indic-speak is a Llama-3.2-3B decoder writing SNAC 24 kHz codes; only SNAC's
quantizer is used, and a fine-tuned Vocos (ConvNeXt-1D on SNAC's latent,
nearest upsampling, an iSTFT head) turns the latent into audio. Its token
contract (inference.py, token_contract.md):

  prompt  <|start_of_human|> <|begin_of_text|> [<|speaker>NAME<speaker|>]
          [\\n <|style>LABEL<style|>] [\\n] TEXT <|eot_id|> <|end_of_human|>
          <|start_of_ai|> <|start_of_speech|>  (each piece encoded alone)
  reply   7 tokens per SNAC frame, position i of a frame in its own band
          <|snac_0|> + i*4096 + code; stops at <|end_of_speech|> or
          <|end_of_text|>; ids_to_codes reads audio tokens up to the first
          other token, keeps whole frames and drops frames with a code
          outside its band.
  frame   [c0, c1a, c2a, c2b, c1b, c2c, c2d]
  audio   quantizer.from_codes -> z_q (768, T) -> Vocos -> clamp(-1, 1)

The tiny reference scales the ids down (text vocabulary 256 with the
special tokens at its top, the 10 control tokens above it, codebook 32)
and saves to <testdata>/indicspeak-tiny/:
  - a tiny random LlamaForCausalLM (tied embeddings, llama3 RoPE) with the
    prompt built by inference.py's build_prompt over a stand-in tokenizer
    (encode: one id per character, (ord(c) * 7) % 200 + 20), its prompt
    logits and greedy generate() with the card's stop tokens;
  - ids_to_codes on a synthetic reply (a frame with a code from the wrong
    band, a partial frame, then a stop token) through the quantizer of
    testdata/snac-tiny/dw and a tiny VocosDecoder (vocos/model.py), saved as
    vocos/best.pt (config + EMA weights, as released) and vocos/config.yaml.

With --tokenizer it builds the prompts of a few texts and speakers with the
released tokenizer (transformers AutoTokenizer, inference.py's build_prompt)
into <out dir>/tokens.json for models/indicspeak_test.go.
"""
import importlib.util
import json
import math
import os
import sys
import types

import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

TEXT_VOCAB = 256
CODEBOOK = 32
# inference.py samples without a penalty; the voices.md production config
# uses 1.2. Greedy decoding of a tiny random model repeats one token, so
# the test penalizes to vary the reply.
REP = 1.3
SPECIALS = {"<|begin_of_text|>": 250, "<|end_of_text|>": 251, "<|eot_id|>": 252}
CONTROL = ["<|reserved_0|>", "<|start_of_speech|>", "<|end_of_speech|>", "<|start_of_human|>", "<|end_of_human|>",
           "<|start_of_ai|>", "<|end_of_ai|>", "<|pad|>", "<|reserved_8|>", "<|reserved_9|>"]
COND = ["<|speaker>", "<speaker|>", "<|style>", "<style|>", "<|env>", "<env|>"]


def load_inference(folder):
    spec = importlib.util.spec_from_file_location("indic_speak_inference", os.path.join(folder, "inference.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    pkg = types.ModuleType("indic_speak_vocos")
    pkg.__path__ = [os.path.join(folder, "vocos")]
    sys.modules["indic_speak_vocos"] = pkg
    spec = importlib.util.spec_from_file_location("indic_speak_vocos.model", os.path.join(folder, "vocos", "model.py"))
    vm = importlib.util.module_from_spec(spec)
    sys.modules["indic_speak_vocos.model"] = vm
    spec.loader.exec_module(vm)
    return m, vm


class TinyTok:
    """The tokenizer interface build_prompt uses, over the tiny id layout."""

    def __init__(self):
        self.ids = dict(SPECIALS)
        for i, n in enumerate(CONTROL):
            self.ids[n] = TEXT_VOCAB + i
        self.ids["<|snac_0|>"] = TEXT_VOCAB + 10
        for i, n in enumerate(COND):
            self.ids[n] = TEXT_VOCAB + 10 + 7 * CODEBOOK + i
        self.bos_token_id = self.ids["<|begin_of_text|>"]
        self.eos_token_id = self.ids["<|end_of_text|>"]

    def convert_tokens_to_ids(self, s):
        return self.ids[s]

    def encode(self, s, add_special_tokens=False):
        assert not add_special_tokens
        return [(ord(c) * 7) % 200 + 20 for c in s]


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
    return m


def tokenizer_ref(out_dir, folder):
    from transformers import AutoTokenizer
    inf, _ = load_inference(folder)
    tok = AutoTokenizer.from_pretrained(folder)
    cases = [("प्रकाश की चाल लगभग तीन लाख किलोमीटर प्रति सेकंड होती है।", "Amit", ""),
             ("নমস্কার, আজ আমরা বিজ্ঞান পড়ব।", "Ishita", "ANGER"),
             ("Today we read science, ठीक है?", "", "calm and slow"),
             ("வணக்கம்!\nஇரண்டாம் வரி.", "Anitha", "")]
    names = ["<|start_of_human|>", "<|end_of_human|>", "<|start_of_ai|>", "<|end_of_ai|>", "<|start_of_speech|>",
             "<|end_of_speech|>", "<|eot_id|>", "<|begin_of_text|>", "<|end_of_text|>", "<|snac_0|>", "<|speaker>",
             "<speaker|>", "<|style>", "<style|>"]
    out = {"ids": {n: tok.convert_tokens_to_ids(n) for n in names}, "eos_token_id": tok.eos_token_id,
           "bos_token_id": tok.bos_token_id, "vocab": len(tok), "prompts": []}
    for text, spk, style in cases:
        out["prompts"].append({"text": text, "speaker": spk, "style": style, "ids": inf.build_prompt(tok, text, spk, style)})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tokens.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(out["ids"], [len(p["ids"]) for p in out["prompts"]])


def main():
    if len(sys.argv) > 3 and sys.argv[3] == "--tokenizer":
        return tokenizer_ref(sys.argv[1], sys.argv[2])
    testdata, folder, snac_root = sys.argv[1:4]
    inf, vm = load_inference(folder)
    d = os.path.join(testdata, "indicspeak-tiny")
    os.makedirs(os.path.join(d, "vocos"), exist_ok=True)
    tok = TinyTok()
    vocab = TEXT_VOCAB + 10 + 7 * CODEBOOK + 22
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                      rms_norm_eps=1e-5, rope_theta=500000.0, tie_word_embeddings=True,
                      rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                                    "high_freq_factor": 4.0, "original_max_position_embeddings": 64},
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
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
    eos = [tok.convert_tokens_to_ids("<|end_of_speech|>"), tok.eos_token_id]
    prompts = [("नमस्ते, आज हम पढ़ेंगे।", "Amit", ""), ("Hi there", "Kavya", "ANGER"), ("बस", "", "")]

    def generate(prompt):
        with torch.no_grad():
            out = m.generate(torch.tensor([prompt]), attention_mask=torch.ones((1, len(prompt)), dtype=torch.long),
                             max_new_tokens=40, do_sample=False, repetition_penalty=REP, eos_token_id=eos,
                             pad_token_id=tok.eos_token_id)
        return out[0, len(prompt):].tolist()

    # Make prompt 1 stop: <|end_of_speech|>'s (tied) embedding becomes a
    # slightly larger copy of the token its reply repeats from step 4 on.
    x = generate(inf.build_prompt(tok, *prompts[1]))[3]
    with torch.no_grad():
        m.model.embed_tokens.weight[eos[0]] = 1.05 * m.model.embed_tokens.weight[x]
    m.save_pretrained(d)
    t = {}
    for i, (text, spk, style) in enumerate(prompts):
        prompt = inf.build_prompt(tok, text, spk, style)
        gen = generate(prompt)
        with torch.no_grad():
            logits = m(torch.tensor([prompt])).logits[0, -1]
        t[f"prompt.{i}"] = torch.tensor(prompt, dtype=torch.int64)
        t[f"generated.{i}"] = torch.tensor(gen, dtype=torch.int64)
        t[f"logits.{i}"] = logits.contiguous()
        print("prompt", i, len(prompt), "generated", gen)

    # ids_to_codes on a synthetic reply, then the quantizer and the Vocos.
    base = tok.convert_tokens_to_ids("<|snac_0|>")
    gen = torch.Generator().manual_seed(4)
    reply = []
    for f in range(5):
        for j in range(7):
            code = int(torch.randint(0, CODEBOOK, (1,), generator=gen))
            band = j if f != 2 or j != 3 else 1  # frame 2: a level-1 code where a level-2 one belongs
            reply.append(base + band * CODEBOOK + code)
    reply += reply[:3]  # a partial frame
    reply += [eos[0], base + 5]  # stop token, then audio that ids_to_codes no longer reads
    inf.NUM_CODEBOOKS, inf.CODEBOOK_SIZE = 7, CODEBOOK
    codes = inf.ids_to_codes(reply, base, "cpu")
    snac = load_snac(snac_root, os.path.join(testdata, "snac-tiny", "dw"))
    vcfg = dict(dim=16, intermediate_dim=32, num_blocks_pre=2, num_blocks_post=3, upsample=4, n_fft=512, hop=128,
                head_type="istft", noise_inject=False)
    torch.manual_seed(5)
    voc = vm.VocosDecoder(latent_dim=snac.latent_dim, **vcfg).eval()
    with torch.no_grad():
        for name, p in voc.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif "norm" in name:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("gamma"):
                p.copy_(0.5 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p[0].numel()))
        z_q = snac.quantizer.from_codes(codes)
        wav = voc(z_q.float())[0, 0].clamp(-1, 1)
    ema = {k: v.contiguous() for k, v in voc.state_dict().items()}
    torch.save({"config": {"model": vcfg}, "ema": ema, "step": 0}, os.path.join(d, "vocos", "best.pt"))
    with open(os.path.join(d, "vocos", "config.yaml"), "w", encoding="utf-8") as f:
        f.write("model:\n" + "".join(f"  {k}: {str(v).lower() if isinstance(v, bool) else v}\n" for k, v in
                                      sorted(vcfg.items()) if k not in ("head_type", "noise_inject")))
    t["reply"] = torch.tensor(reply, dtype=torch.int64)
    for i, c in enumerate(codes):
        t[f"codes.{i}"] = c[0].to(torch.int64)
    t["z_q"] = z_q[0].contiguous()
    t["audio"] = wav.contiguous()
    save_file(t, os.path.join(d, "ref.safetensors"))
    meta = dict(TEXT_VOCAB=TEXT_VOCAB, CODEBOOK=CODEBOOK, ids=tok.ids, prompts=[list(p) for p in prompts],
                repetition_penalty=REP, max_new_tokens=40, encode="(ord(c) * 7) % 200 + 20")
    with open(os.path.join(d, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("codes", [c.tolist() for c in codes], "audio", tuple(wav.shape), float(wav.abs().max()))


if __name__ == "__main__":
    main()
