#!/usr/bin/env python3
"""Tiny fixtures for the FV5 / FV5B GGUF tensor types of the llama.cpp fork
fermion-fv5 (Fermion Research's Neutrino-0.6B / Neutrino-8B GGUF packs).

    python -I scripts/verify/make_fv5_fixtures.py [chat_template.jinja]

writes

    quant/testdata/fv5/blocks.gguf + blocks_ref.safetensors
        a few FV5 / FV5B tensors (random planes, odd scales: negative,
        s_lo > s_hi, tiny, large) and their values from the fork's NumPy
        dequantizer (gguf-py/gguf/quants.py FV5 / FV5B, copied below).
    models/testdata/neutrino-fv5-tiny/model.gguf + ref.safetensors
        a random Qwen3ForCausalLM (hidden 256, 2 layers, heads of 128 as in
        Neutrino-0.6B: wider than hidden / heads) whose linears are
        five-value rows (FV5) and whose embedding / LM head are int8 rows
        (FV5B), as in the Neutrino-8B pack; tokenizer.ggml.* metadata from a
        small byte-level BPE with Qwen's ChatML specials and the given chat
        template (the release GGUF's, which is Qwen3's). ref holds the
        transformers F32 logits of the model whose weights are the NumPy
        dequantization of the packed bytes, and its greedy continuation.

The fork has no float -> FV5 quantizer (its blocks are converted from the
release's own containers: per-row codes in {0, +-1, +-2} and per-row dual
f32 scales, sliced into bit-planes and the scales copied into every block).
pack_fv5 does that slicing; the codes here come from thresholding random
weights by magnitude.
"""
import json, os, struct, sys

import numpy as np

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QK = 256
GGML_F32, GGML_FV5, GGML_FV5B = 0, 43, 44


# ---------------------------------------------------------------- GGUF write
class Writer:
    def __init__(self):
        self.kv, self.tensors = [], []

    def add(self, key, vtype, value):
        self.kv.append((key, vtype, value))

    def tensor(self, name, dims_rowmajor, gtype, raw):
        self.tensors.append((name, list(reversed(dims_rowmajor)), gtype, bytes(raw)))

    @staticmethod
    def _str(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _val(self, t, v):
        if t == 8:
            return self._str(v)
        if t == 9:
            et, items = v
            out = struct.pack("<IQ", et, len(items))
            return out + b"".join(self._val(et, x) for x in items)
        return struct.pack("<" + {4: "I", 5: "i", 6: "f", 7: "?", 10: "Q"}[t], v)

    def write(self, path):
        align = 32
        out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)))
        for k, t, v in self.kv:
            out += self._str(k) + struct.pack("<I", t) + self._val(t, v)
        off, offs = 0, []
        for _, _, _, raw in self.tensors:
            offs.append(off)
            off += (len(raw) + align - 1) // align * align
        for (name, dims, gt, _), o in zip(self.tensors, offs):
            out += self._str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
            out += struct.pack("<IQ", gt, o)
        out += b"\0" * (-len(out) % align)
        for _, _, _, raw in self.tensors:
            out += raw + b"\0" * (-len(raw) % align)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").write(out)


# ------------------------------------------------- the fork's pack / unpack
def pack_fv5(codes, s_lo, s_hi):
    """codes (N, K) int in {-2..2}: sign = sign(code), |code| == 2 selects
    s_hi. s_lo / s_hi (N,) f32 per row, copied into each 256-block."""
    N, K = codes.shape
    assert K % QK == 0
    bp = np.packbits(codes > 0, axis=-1, bitorder="little").reshape(N, K // QK, 32)
    bn = np.packbits(codes < 0, axis=-1, bitorder="little").reshape(N, K // QK, 32)
    br = np.packbits(np.abs(codes) == 2, axis=-1, bitorder="little").reshape(N, K // QK, 32)
    lo = np.ascontiguousarray(np.broadcast_to(np.asarray(s_lo, np.float32)[:, None], (N, K // QK))).view(np.uint8).reshape(N, K // QK, 4)
    hi = np.ascontiguousarray(np.broadcast_to(np.asarray(s_hi, np.float32)[:, None], (N, K // QK))).view(np.uint8).reshape(N, K // QK, 4)
    blocks = np.concatenate([lo, hi, bp, bn, br], axis=-1)
    assert blocks.shape[-1] == 104
    return blocks.reshape(-1).tobytes()


def pack_fv5b(q, s):
    N, K = q.shape
    sc = np.ascontiguousarray(np.broadcast_to(np.asarray(s, np.float32)[:, None], (N, K // QK))).view(np.uint8).reshape(N, K // QK, 4)
    blocks = np.concatenate([sc, q.astype(np.int8).view(np.uint8).reshape(N, K // QK, QK)], axis=-1)
    return blocks.reshape(-1).tobytes()


def fork_dequant_fv5(raw, shape):
    # gguf-py/gguf/quants.py FV5.dequantize_blocks (fermion-fv5), verbatim.
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 104)
    s_lo, s_hi, bp, bn, br = np.hsplit(blocks, [4, 8, 40, 72])
    s_lo = s_lo.view(np.float32)
    s_hi = s_hi.view(np.float32)
    bp = np.unpackbits(bp, axis=-1, bitorder="little")
    bn = np.unpackbits(bn, axis=-1, bitorder="little")
    br = np.unpackbits(br, axis=-1, bitorder="little")
    sign = bp.astype(np.float32) - bn.astype(np.float32)
    mag = np.where(br != 0, s_hi, s_lo).astype(np.float32)
    return (sign * mag).reshape(shape)


def fork_dequant_fv5b(raw, shape):
    # gguf-py/gguf/quants.py FV5B.dequantize_blocks (fermion-fv5), verbatim.
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 260)
    s, qs = np.hsplit(blocks, [4])
    s = s.view(np.float32)
    qs = qs.view(np.int8)
    return (s * qs.astype(np.float32)).reshape(shape)


def five_value(w):
    """Per-row codes and dual scales for a float matrix (magnitude terciles)."""
    a = np.abs(w)
    t1 = np.quantile(a, 0.3, axis=1, keepdims=True)
    t2 = np.quantile(a, 0.8, axis=1, keepdims=True)
    mag = np.where(a < t1, 0, np.where(a < t2, 1, 2))
    codes = (np.sign(w) * mag).astype(np.int8)
    s_lo = np.array([a[i][mag[i] == 1].mean() for i in range(len(w))], np.float32)
    s_hi = np.array([a[i][mag[i] == 2].mean() for i in range(len(w))], np.float32)
    return codes, s_lo, s_hi


def int8_rows(w):
    s = (np.abs(w).max(axis=1) / 127).astype(np.float32)
    q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s


# ---------------------------------------------------------- block fixture
def blocks_fixture():
    from safetensors.numpy import save_file

    rng = np.random.default_rng(7)
    w = Writer()
    w.add("general.architecture", 8, "fv5-test")
    ref = {}
    # FV5: 4 rows x 512, random planes with the invariants (bp & bn == 0,
    # br subset of bp | bn); scales: normal, s_lo > s_hi, negative, tiny/huge.
    N, K = 4, 512
    codes = rng.integers(-2, 3, size=(N, K)).astype(np.int8)
    codes[0, :40] = 0  # an all-zero byte run (the fork's vec-dot skip)
    s_lo = np.array([0.01, 0.5, -0.02, 1e-30], np.float32)
    s_hi = np.array([0.03, 0.25, 0.07, 3e30], np.float32)
    raw = pack_fv5(codes, s_lo, s_hi)
    w.tensor("fv5.weight", [N, K], GGML_FV5, raw)
    ref["fv5.weight"] = fork_dequant_fv5(raw, (N, K))
    # FV5B: 3 rows x 256 (the full int8 range, a negative scale).
    q = rng.integers(-128, 128, size=(3, 256)).astype(np.int8)
    q[0, :2] = [-128, 127]
    s = np.array([0.004, -0.5, 1.25], np.float32)
    raw = pack_fv5b(q, s)
    w.tensor("fv5b.weight", [3, 256], GGML_FV5B, raw)
    ref["fv5b.weight"] = fork_dequant_fv5b(raw, (3, 256))
    # An activation block for the matmul check.
    ref["x"] = rng.standard_normal((3, K)).astype(np.float32)
    d = os.path.join(root, "quant", "testdata", "fv5")
    w.write(os.path.join(d, "blocks.gguf"))
    save_file(ref, os.path.join(d, "blocks_ref.safetensors"))
    print("blocks: fv5", ref["fv5.weight"].shape, "fv5b", ref["fv5b.weight"].shape)


# ------------------------------------------------------------ tiny Qwen3
def tiny_model(template):
    import torch
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import Qwen3Config, Qwen3ForCausalLM

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    corpus = ["the sky is blue because air scatters short waves", "system user assistant",
              "explain why the sky is blue", "five value ternary weights run on the cpu"] * 20
    trainer = trainers.BpeTrainer(vocab_size=320, special_tokens=specials,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus, trainer)
    tj = json.loads(tok.to_str())
    vocab = tj["model"]["vocab"]
    V = len(vocab)
    tokens = [None] * V
    for t, i in vocab.items():
        tokens[i] = t
    merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
    ids = {t: tok.token_to_id(t) for t in specials}

    torch.manual_seed(11)
    H, I, L = 256, 512, 2
    cfg = Qwen3Config(vocab_size=V, hidden_size=H, intermediate_size=I, num_hidden_layers=L,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=128, rope_theta=1e6,
                      rms_norm_eps=1e-6, max_position_embeddings=4096, tie_word_embeddings=False,
                      eos_token_id=ids["<|im_end|>"], bos_token_id=None)
    m = Qwen3ForCausalLM(cfg).eval()
    sd = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
    rng = np.random.default_rng(3)

    w = Writer()
    for k, t, v in [
        ("general.architecture", 8, "qwen3"), ("general.name", 8, "Neutrino-FV5-tiny"),
        ("qwen3.block_count", 4, L), ("qwen3.context_length", 4, 4096), ("qwen3.embedding_length", 4, H),
        ("qwen3.feed_forward_length", 4, I), ("qwen3.attention.head_count", 4, 4),
        ("qwen3.attention.head_count_kv", 4, 2), ("qwen3.rope.freq_base", 6, 1e6),
        ("qwen3.attention.layer_norm_rms_epsilon", 6, 1e-6), ("qwen3.attention.key_length", 4, 128),
        ("qwen3.attention.value_length", 4, 128), ("general.file_type", 4, 42),
        ("tokenizer.ggml.model", 8, "gpt2"), ("tokenizer.ggml.pre", 8, "qwen2"),
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("tokenizer.ggml.token_type", 9, (5, [3 if t in specials else 1 for t in tokens])),
        ("tokenizer.ggml.merges", 9, (8, merges)),
        ("tokenizer.ggml.eos_token_id", 4, ids["<|im_end|>"]),
        ("tokenizer.ggml.padding_token_id", 4, ids["<|endoftext|>"]),
        ("tokenizer.ggml.bos_token_id", 4, ids["<|endoftext|>"]),
        ("tokenizer.ggml.add_bos_token", 7, False),
        ("tokenizer.chat_template", 8, template),
    ]:
        w.add(k, t, v)

    deq = {}

    def fv5(name, hf):
        x = sd[hf] * 2.0  # widen the random init so the logits have spread
        codes, lo, hi = five_value(x)
        raw = pack_fv5(codes, lo, hi)
        w.tensor(name, list(x.shape), GGML_FV5, raw)
        deq[hf] = fork_dequant_fv5(raw, x.shape)

    def fv5b(name, hf, x):
        q, s = int8_rows(x)
        raw = pack_fv5b(q, s)
        w.tensor(name, list(x.shape), GGML_FV5B, raw)
        deq[hf] = fork_dequant_fv5b(raw, x.shape)

    def f32(name, hf):
        x = (1 + 0.2 * rng.standard_normal(sd[hf].shape)).astype(np.float32)  # non-trivial norms
        w.tensor(name, list(x.shape), GGML_F32, x.tobytes())
        deq[hf] = x

    fv5b("token_embd.weight", "model.embed_tokens.weight", rng.standard_normal((V, H)).astype(np.float32))
    for i in range(L):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        f32(b + "attn_norm.weight", p + "input_layernorm.weight")
        fv5(b + "ffn_down.weight", p + "mlp.down_proj.weight")
        fv5(b + "ffn_gate.weight", p + "mlp.gate_proj.weight")
        fv5(b + "ffn_up.weight", p + "mlp.up_proj.weight")
        f32(b + "ffn_norm.weight", p + "post_attention_layernorm.weight")
        f32(b + "attn_k_norm.weight", p + "self_attn.k_norm.weight")
        fv5(b + "attn_k.weight", p + "self_attn.k_proj.weight")
        fv5(b + "attn_output.weight", p + "self_attn.o_proj.weight")
        f32(b + "attn_q_norm.weight", p + "self_attn.q_norm.weight")
        fv5(b + "attn_q.weight", p + "self_attn.q_proj.weight")
        fv5(b + "attn_v.weight", p + "self_attn.v_proj.weight")
    fv5b("output.weight", "lm_head.weight", (0.5 * rng.standard_normal((V, H))).astype(np.float32))
    f32("output_norm.weight", "model.norm.weight")
    d = os.path.join(root, "models", "testdata", "neutrino-fv5-tiny")
    w.write(os.path.join(d, "model.gguf"))

    m.load_state_dict({k: torch.from_numpy(v) for k, v in deq.items()})
    import jinja2
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    prompt = env.from_string(template).render(messages=[{"role": "user", "content": "Explain why the sky is blue."}],
                                              add_generation_prompt=True)
    pids = tok.encode(prompt).ids
    x = torch.tensor([pids])
    steps = 8
    with torch.no_grad():
        logits = m(x).logits[0].float().numpy()
        gen = []
        for _ in range(steps):  # plain greedy, no stop token
            gen.append(int(m(torch.tensor([pids + gen])).logits[0, -1].argmax()))
        full = m(torch.tensor([pids + gen])).logits[0].float().numpy()
    # Smallest top-1 / top-2 gap along the greedy path: the greedy check is
    # only meaningful where it is well above the F32 noise.
    gaps = [float(np.diff(np.sort(full[len(pids) - 1 + j])[-2:])[0]) for j in range(steps)]
    save_file({"prompt_ids": np.array(pids, np.int64), "logits": logits, "greedy_ids": np.array(gen, np.int64),
               "greedy_logits": full[len(pids) - 1:len(pids) - 1 + steps]}, os.path.join(d, "ref.safetensors"))
    json.dump({"prompt": prompt, "prompt_ids": pids, "greedy_ids": gen, "greedy_text": tok.decode(gen),
               "min_greedy_gap": min(gaps)}, open(os.path.join(d, "ref.json"), "w"), indent=1)
    print("tiny model: vocab", V, "prompt", len(pids), "tokens; greedy", gen, "min gap %.4f" % min(gaps))


if __name__ == "__main__":
    tpl = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else (
        "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")
    blocks_fixture()
    tiny_model(tpl)
