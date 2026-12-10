#!/usr/bin/env python3
"""Tiny Marian (Helsinki-NLP/opus-mt-*) reference for models/marian_test.go.

    C:/Workspace/Self/light-venv/Scripts/python.exe -I scripts/verify/ref_marian.py

Writes models/testdata/marian-tiny/: two small trained SentencePiece unigram
models (source.spm on English, target.spm on Hindi; default nmt_nfkc
normalisation as in the real checkpoints), the shared vocab.json mapping
their pieces to model ids (</s> 0, <unk> 1, ..., <pad> last, the opus-mt
layout), config.json / generation_config.json (num_beams 4, bad_words_ids
[[pad]], forced_eos_token_id, renormalize_logits, a short max_length) and a
seeded random MarianMTModel (F32 safetensors; norms, biases and
final_logits_bias perturbed, </s> made likely so beams finish at different
lengths). ref.json holds, from transformers in float64:

- tokenizer: MarianTokenizer ids of a few sentences (</s> appended);
- encoder: the last hidden state of the first sentence;
- decoder: logits of every position for a teacher-forced decoder input;
- greedy: generate(num_beams=1); beam: generate() with the generation
  config's defaults; beam3: num_beams=3, length_penalty=0.7;
- the decoded text of the beam output (skip_special_tokens).
"""
import json, os, shutil, sys, tempfile
import torch
import sentencepiece as spm
import transformers as tf
from safetensors.torch import save_file

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models", "testdata", "marian-tiny")

EN = """The quick brown fox jumps over the lazy dog.
I would like a cup of tea, please.
Where is the railway station?
The weather is nice today and the sun is shining.
My brother lives in a small village near the river.
Can you help me translate this sentence?
We are going to the market tomorrow morning.
She reads a book every evening before sleeping.
The children are playing football in the park.
How much does this shirt cost?
Please close the door when you leave the room.
They visited the old temple last summer.
This is a simple test of the translation model.
Good morning, how are you?
The teacher explained the lesson very clearly.
Water boils at one hundred degrees.
He bought three apples and two oranges.
Our train leaves at seven in the evening.
""".strip().splitlines()

HI = """तेज़ भूरी लोमड़ी आलसी कुत्ते के ऊपर कूदती है।
मुझे एक कप चाय चाहिए, कृपया।
रेलवे स्टेशन कहाँ है?
आज मौसम अच्छा है और सूरज चमक रहा है।
मेरा भाई नदी के पास एक छोटे गाँव में रहता है।
क्या आप इस वाक्य का अनुवाद करने में मेरी मदद कर सकते हैं?
हम कल सुबह बाज़ार जा रहे हैं।
वह हर शाम सोने से पहले एक किताब पढ़ती है।
बच्चे पार्क में फुटबॉल खेल रहे हैं।
इस कमीज़ की कीमत कितनी है?
कमरे से जाते समय कृपया दरवाज़ा बंद करें।
वे पिछली गर्मियों में पुराने मंदिर गए थे।
यह अनुवाद मॉडल की एक सरल परीक्षा है।
सुप्रभात, आप कैसे हैं?
शिक्षक ने पाठ बहुत स्पष्ट रूप से समझाया।
""".strip().splitlines()

TEXTS = ["The quick brown fox jumps over the lazy dog.", "Where is the market?", "Good  morning,   teacher!"]


def train_spm(lines, prefix, vocab):
    with tempfile.TemporaryDirectory() as d:
        corpus = os.path.join(d, "corpus.txt")
        with open(corpus, "w", encoding="utf-8") as f:
            f.write("\n".join(lines * 4) + "\n")
        spm.SentencePieceTrainer.train(input=corpus, model_prefix=os.path.join(d, "m"), vocab_size=vocab,
                                       model_type="unigram", hard_vocab_limit=False, character_coverage=1.0,
                                       num_threads=1, seed_sentencepiece_size=1000, minloglevel=2)
        shutil.copyfile(os.path.join(d, "m.model"), prefix)


SHARED_SCALE, EOS_BOOST, MIX_GAIN, SEED = [float(v) for v in os.environ.get("MARIAN_TINY", "1.0,2.5,2.0,1").split(",")]
SEED = int(SEED)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(ROOT, exist_ok=True)
    for f in os.listdir(ROOT):
        os.remove(os.path.join(ROOT, f))
    src, tgt = os.path.join(ROOT, "source.spm"), os.path.join(ROOT, "target.spm")
    train_spm(EN, src, 160)
    train_spm(HI, tgt, 160)
    pieces = []
    for path in (src, tgt):
        sp = spm.SentencePieceProcessor(model_file=path)
        for i in range(sp.get_piece_size()):
            p = sp.id_to_piece(i)
            if p not in ("<unk>", "<s>", "</s>") and p not in pieces:
                pieces.append(p)
    vocab = {"</s>": 0, "<unk>": 1}
    for p in pieces:
        vocab[p] = len(vocab)
    vocab["<pad>"] = len(vocab)
    V, pad = len(vocab), len(vocab) - 1
    with open(os.path.join(ROOT, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=1)
    with open(os.path.join(ROOT, "tokenizer_config.json"), "w") as f:
        json.dump({"source_lang": "eng", "target_lang": "hin"}, f)

    cfg = tf.MarianConfig(
        vocab_size=V, decoder_vocab_size=V, d_model=32, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
        activation_function="swish", max_position_embeddings=64, scale_embedding=True,
        share_encoder_decoder_embeddings=True, pad_token_id=pad, eos_token_id=0, bos_token_id=0,
        decoder_start_token_id=pad, forced_eos_token_id=0, dropout=0.0, attention_dropout=0.0,
        activation_dropout=0.0, tie_word_embeddings=True)
    torch.manual_seed(0)
    m = tf.MarianMTModel(cfg).eval()
    g = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "embed_positions" in name:
                continue
            if "layer_norm" in name:
                p.add_(0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            elif p.dim() == 2:
                gain = MIX_GAIN if name.endswith(("v_proj.weight", "out_proj.weight", "fc2.weight")) else 1.0
                p.copy_(gain * torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5)
        e = m.model.shared.weight  # rows of one norm: no token wins every position
        e.copy_(SHARED_SCALE * e / e.norm(dim=1, keepdim=True))
        flb = 0.5 * torch.randn(1, V, generator=g)
        flb[0, 0] += EOS_BOOST  # </s> likely enough that beams end at different lengths
        m.final_logits_bias.copy_(flb)
    m.save_pretrained(ROOT, safe_serialization=True)
    gen = {"bad_words_ids": [[pad]], "bos_token_id": 0, "decoder_start_token_id": pad, "eos_token_id": 0,
           "forced_eos_token_id": 0, "max_length": 16, "num_beams": 4, "pad_token_id": pad,
           "renormalize_logits": True}
    with open(os.path.join(ROOT, "generation_config.json"), "w") as f:
        json.dump(gen, f, indent=1)

    tok = tf.MarianTokenizer(vocab=os.path.join(ROOT, "vocab.json"), source_spm=src, target_spm=tgt,
                             source_lang="eng", target_lang="hin")
    cases = [{"text": t, "ids": tok(t)["input_ids"]} for t in TEXTS]

    m = tf.MarianMTModel.from_pretrained(ROOT).double().eval()
    m.config._attn_implementation = "eager"
    ids = torch.tensor([cases[0]["ids"]])
    dec_in = [pad, 5, 17, 40, 3, 0, 22, 9]
    with torch.no_grad():
        enc = m.get_encoder()(input_ids=ids).last_hidden_state[0]
        logits = m(input_ids=ids, decoder_input_ids=torch.tensor([dec_in])).logits[0]
        greedy = m.generate(ids, num_beams=1, do_sample=False)[0].tolist()
        beam = m.generate(ids, do_sample=False)[0].tolist()
        beam3 = m.generate(ids, num_beams=3, length_penalty=0.7, do_sample=False)[0].tolist()
        ids2 = torch.tensor([cases[1]["ids"]])
        beam_b = m.generate(ids2, do_sample=False)[0].tolist()
    ref = {"transformers": tf.__version__, "vocab": V, "pad": pad, "d_model": 32,
           "tokenizer": cases, "ids": cases[0]["ids"],
           "encoder": [round(v, 7) for v in enc.flatten().tolist()],
           "decoder_input": dec_in, "logits": [round(v, 7) for v in logits.flatten().tolist()],
           "greedy": greedy, "beam": beam, "beam3": beam3, "ids2": cases[1]["ids"], "beam2": beam_b,
           "beam_text": tok.decode(beam, skip_special_tokens=True)}
    with open(os.path.join(ROOT, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False)
    size = sum(os.path.getsize(os.path.join(ROOT, f)) for f in os.listdir(ROOT))
    print(f"marian-tiny: {size / 1024:.0f} KiB, V {V}, ids {cases[0]['ids']}")
    print("greedy", greedy, "\nbeam", beam, "\nbeam3", beam3, "\nbeam2", beam_b, "\ntext", repr(ref["beam_text"]))
    for c in cases:
        print(c)


if __name__ == "__main__":
    main()
