#!/usr/bin/env python3
"""Tiny RWKV v5 (Eagle, x052) and v6 (Finch, x060) references for
models/rwkv_test.go, and RWKV World tokenizer cases for tokenizer/rwkv_test.go.

    C:/Workspace/Self/light-venv/Scripts/python.exe -I scripts/verify/ref_rwkv.py <RWKV-LM checkout>

transformers has only RWKV-4, so the reference is a torch port of BlinkDL's
own code (github.com/BlinkDL/RWKV-LM, read from the checkout given, never
imported or executed):

- GPT mode: RWKV-v5/src/model.py's RWKV_Tmix_x052 / RWKV_Tmix_x060 (static
  per-head decay / data-dependent decay from a LoRA, ddlerp token shift),
  RWKV_CMix_x052 / x060 and Block (ln0 on layer 0, ln1 + att, ln2 + ffn),
  with the CUDA WKV kernel (cuda/wkv5_cuda.cu, wkv6_cuda.cu) written two
  ways: the kernel's recurrence, and a chunked parallel form (decays
  accumulated in log space inside 4-token chunks, the state carried
  between chunks);
- RNN mode: rwkv_v6_demo.py's time_mixing (ChatRWKV RWKV_x060), the
  channel mixing likewise, and their x052 forms, one token at a time with
  the per-layer state (two shifted inputs and the (H, N, N) WKV state).

The script checks that the recurrent, chunked and RNN forms agree (float64,
to ~1e-12), then writes per version, with seeded random weights rounded to
BF16 (head size 64 as in the real models, 2 heads, 2 layers, vocab 256):

  models/testdata/rwkv6-tiny/rwkv6-tiny.pth   BlinkDL .pth keys, BF16
  models/testdata/rwkv5-tiny/config.json + model.safetensors
                                              the HF RWKV/v5-Eagle-*-HF layout
  ref.json   prompt ids, GPT-mode logits of every position, 8 greedy
             tokens from RNN mode

and, from RWKV-v5/tokenizer/rwkv_vocab_v20230424.txt (parsed with
ast.literal_eval), tokenizer/testdata/rwkv_world/: the vocabulary entries
that occur inside the test texts (so greedy longest match over the subset
is the same as over the whole vocabulary) and cases.json with the ids of
the official TRIE_TOKENIZER over the full vocabulary.
"""
import ast, json, os, sys
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "..", "..", "models", "testdata")
TOKDIR = os.path.join(HERE, "..", "..", "tokenizer", "testdata", "rwkv_world")
IDS = [5, 17, 200, 42, 8, 199, 13, 77, 156, 3, 64, 150, 19, 6]
V, C, H, N, L, FFN = 256, 128, 2, 64, 2, 192
D_MIX, D_DECAY = 8, 16
GN_EPS = 1e-5 * 8 ** 2  # GroupNorm(eps=1e-5 * head_size_divisor**2); x052's ln_x(x / 8) is the same


# ---------------------------------------------------------------- weights

def make_weights(version, seed):
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    un = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(*s, generator=g, dtype=torch.float64)
    w = {"emb.weight": rn(V, C), "head.weight": rn(V, C) / C ** 0.5 * 2,
         "ln_out.weight": 1 + 0.2 * rn(C), "ln_out.bias": 0.1 * rn(C)}
    for i in range(L):
        p = f"blocks.{i}."
        lns = ["ln0", "ln1", "ln2"] if i == 0 else ["ln1", "ln2"]
        for ln in lns:
            w[p + ln + ".weight"], w[p + ln + ".bias"] = 1 + 0.2 * rn(C), 0.1 * rn(C)
        a = p + "att."
        if version == 6:
            for k in "xwkvrg":
                w[a + "time_maa_" + k] = un(0, 1, 1, 1, C)
            w[a + "time_maa_w1"] = rn(C, 5 * D_MIX) / C ** 0.5
            w[a + "time_maa_w2"] = 0.3 * rn(5, D_MIX, C) / D_MIX ** 0.5
            w[a + "time_decay"] = un(-4, 1, 1, 1, C)
            w[a + "time_decay_w1"] = rn(C, D_DECAY) / C ** 0.5
            w[a + "time_decay_w2"] = 0.5 * rn(D_DECAY, C) / D_DECAY ** 0.5
        else:
            for k in "kvrg":
                w[a + "time_mix_" + k] = un(0, 1, 1, 1, C)
            w[a + "time_decay"] = un(-4, 1, H, N)
        w[a + "time_faaaa"] = 0.5 * rn(H, N)
        for k in ("receptance", "key", "value", "gate", "output"):
            w[a + k + ".weight"] = rn(C, C) / C ** 0.5
        w[a + "ln_x.weight"], w[a + "ln_x.bias"] = 1 + 0.2 * rn(C), 0.1 * rn(C)
        f = p + "ffn."
        if version == 6:
            w[f + "time_maa_k"], w[f + "time_maa_r"] = un(0, 1, 1, 1, C), un(0, 1, 1, 1, C)
        else:
            w[f + "time_mix_k"], w[f + "time_mix_r"] = un(0, 1, 1, 1, C), un(0, 1, 1, 1, C)
        w[f + "key.weight"] = rn(FFN, C) / C ** 0.5
        w[f + "receptance.weight"] = rn(C, C) / C ** 0.5
        w[f + "value.weight"] = rn(C, FFN) / FFN ** 0.5
    # BF16 is what BlinkDL ships; the reference computes from the rounded values.
    return {k: v.to(torch.bfloat16) for k, v in w.items()}


# ---------------------------------------------------------------- WKV (the CUDA kernels' function)

def wkv_recurrent(r, k, v, w, u, s0=None):
    """r, k, v, w (B, T, H, N) with w the decay factor in (0, 1); u (H, N).
    y_t[i] = sum_j r_t[j] (u[j] k_t[j] v_t[i] + s[j, i]);  s <- w_t s + k_t v_t^T."""
    B, T = r.shape[:2]
    s = torch.zeros(B, H, N, N, dtype=r.dtype) if s0 is None else s0.clone()
    y = torch.zeros_like(r)
    for t in range(T):
        a = k[:, t, :, :, None] * v[:, t, :, None, :]  # (B, H, N, N): [j, i]
        y[:, t] = torch.einsum("bhj,bhji->bhi", r[:, t], u[None, :, :, None] * a + s)
        s = a + w[:, t, :, :, None] * s
    return y, s


def wkv_chunked(r, k, v, w, u, chunk=4):
    """The same function in chunks: inside a chunk, with A_t = sum_{q<t} log w_q,
    y_t = r_t (exp(A_t) S0 + sum_{s<t} exp(A_t - A_{s+1}) k_s v_s^T + u k_t v_t^T)."""
    B, T = r.shape[:2]
    S = torch.zeros(B, H, N, N, dtype=r.dtype)
    ys = []
    for c0 in range(0, T, chunk):
        rc, kc, vc, lw = r[:, c0:c0 + chunk], k[:, c0:c0 + chunk], v[:, c0:c0 + chunk], torch.log(w[:, c0:c0 + chunk])
        Tc = rc.shape[1]
        A = torch.cumsum(lw, dim=1) - lw  # exclusive: A_t
        A1 = A + lw  # A_{t+1}
        rt, kt = rc * torch.exp(A), kc * torch.exp(-A1)
        att = torch.einsum("bthj,bshj->bhts", rt, kt)
        att = att * torch.tril(torch.ones(Tc, Tc, dtype=r.dtype), -1)
        y = torch.einsum("bhts,bshi->bthi", att, vc)
        y = y + torch.einsum("bthj,bhji->bthi", rt, S)
        y = y + torch.einsum("bthj,hj,bthj->bth", rc, u, kc)[..., None] * vc
        ys.append(y)
        AL = A1[:, -1]  # (B, H, N)
        kend = kc * torch.exp(AL[:, None] - A1)
        S = torch.exp(AL)[..., None] * S + torch.einsum("bshj,bshi->bhji", kend, vc)
    return torch.cat(ys, dim=1), S


# ---------------------------------------------------------------- GPT mode (RWKV-v5/src/model.py)

def time_shift(x):  # nn.ZeroPad2d((0, 0, 1, -1))
    return F.pad(x, (0, 0, 1, -1))


def tmix(w, a, x, version, wkv):
    B, T, _ = x.shape
    if version == 6:  # RWKV_Tmix_x060.forward
        xx = time_shift(x) - x
        xxx = x + xx * w[a + "time_maa_x"]
        xxx = torch.tanh(xxx @ w[a + "time_maa_w1"]).view(B * T, 5, -1).transpose(0, 1)
        xxx = torch.bmm(xxx, w[a + "time_maa_w2"]).view(5, B, T, -1)
        mw, mk, mv, mr, mg = xxx.unbind(dim=0)
        xw = x + xx * (w[a + "time_maa_w"] + mw)
        xk = x + xx * (w[a + "time_maa_k"] + mk)
        xv = x + xx * (w[a + "time_maa_v"] + mv)
        xr = x + xx * (w[a + "time_maa_r"] + mr)
        xg = x + xx * (w[a + "time_maa_g"] + mg)
        ww = torch.tanh(xw @ w[a + "time_decay_w1"]) @ w[a + "time_decay_w2"]
        dec = w[a + "time_decay"] + ww  # (B, T, C)
    else:  # RWKV_Tmix_x052.jit_func
        xx = time_shift(x)
        xk = x * w[a + "time_mix_k"] + xx * (1 - w[a + "time_mix_k"])
        xv = x * w[a + "time_mix_v"] + xx * (1 - w[a + "time_mix_v"])
        xr = x * w[a + "time_mix_r"] + xx * (1 - w[a + "time_mix_r"])
        xg = x * w[a + "time_mix_g"] + xx * (1 - w[a + "time_mix_g"])
        dec = w[a + "time_decay"].reshape(1, 1, C).expand(B, T, C)
    lin = lambda name, z: z @ w[a + name + ".weight"].T
    r, k, v = lin("receptance", xr), lin("key", xk), lin("value", xv)
    g = F.silu(lin("gate", xg))
    sh = lambda z: z.reshape(B, T, H, N)
    decay = torch.exp(-torch.exp(dec))  # wkv5 / wkv6 kernels: exp(-exp(w))
    y, _ = wkv(sh(r), sh(k), sh(v), sh(decay), w[a + "time_faaaa"])
    y = F.group_norm(y.reshape(B * T, C), H, w[a + "ln_x.weight"], w[a + "ln_x.bias"], eps=GN_EPS).view(B, T, C)
    return lin("output", y * g)


def cmix(w, f, x, version):
    if version == 6:  # RWKV_CMix_x060
        xx = time_shift(x) - x
        xk = x + xx * w[f + "time_maa_k"]
        xr = x + xx * w[f + "time_maa_r"]
    else:  # RWKV_CMix_x052
        xx = time_shift(x)
        xk = x * w[f + "time_mix_k"] + xx * (1 - w[f + "time_mix_k"])
        xr = x * w[f + "time_mix_r"] + xx * (1 - w[f + "time_mix_r"])
    k = torch.relu(xk @ w[f + "key.weight"].T) ** 2
    return torch.sigmoid(xr @ w[f + "receptance.weight"].T) * (k @ w[f + "value.weight"].T)


def ln(w, name, x):
    return F.layer_norm(x, (C,), w[name + ".weight"], w[name + ".bias"], eps=1e-5)


def gpt_forward(w, ids, version, wkv):
    x = w["emb.weight"][torch.tensor([ids])]
    for i in range(L):
        p = f"blocks.{i}."
        if i == 0:
            x = ln(w, p + "ln0", x)
        x = x + tmix(w, p + "att.", ln(w, p + "ln1", x), version, wkv)
        x = x + cmix(w, p + "ffn.", ln(w, p + "ln2", x), version)
    return ln(w, "ln_out", x) @ w["head.weight"].T


# ---------------------------------------------------------------- RNN mode (rwkv_v6_demo.py / ChatRWKV)

def rnn_init():
    return [[torch.zeros(C, dtype=torch.float64), torch.zeros(C, dtype=torch.float64),
             torch.zeros(H, N, N, dtype=torch.float64)] for _ in range(L)]


def time_mixing(w, a, x, st, version):
    sx = st[0] - x if version == 6 else st[0]
    st[0] = x
    if version == 6:
        xxx = x + sx * w[a + "time_maa_x"].flatten()
        xxx = torch.tanh(xxx @ w[a + "time_maa_w1"]).view(5, 1, -1)
        xxx = torch.bmm(xxx, w[a + "time_maa_w2"]).view(5, -1)
        mw, mk, mv, mr, mg = xxx.unbind(dim=0)
        xw = x + sx * (w[a + "time_maa_w"].flatten() + mw)
        xk = x + sx * (w[a + "time_maa_k"].flatten() + mk)
        xv = x + sx * (w[a + "time_maa_v"].flatten() + mv)
        xr = x + sx * (w[a + "time_maa_r"].flatten() + mr)
        xg = x + sx * (w[a + "time_maa_g"].flatten() + mg)
        dec = (w[a + "time_decay"].flatten() + torch.tanh(xw @ w[a + "time_decay_w1"]) @ w[a + "time_decay_w2"]).view(H, N, 1)
    else:
        mix = lambda k: x * w[a + "time_mix_" + k].flatten() + sx * (1 - w[a + "time_mix_" + k].flatten())
        xk, xv, xr, xg = mix("k"), mix("v"), mix("r"), mix("g")
        dec = w[a + "time_decay"].view(H, N, 1)
    dec = torch.exp(-torch.exp(dec))
    r = (w[a + "receptance.weight"] @ xr).view(H, 1, N)
    k = (w[a + "key.weight"] @ xk).view(H, N, 1)
    v = (w[a + "value.weight"] @ xv).view(H, 1, N)
    g = F.silu(w[a + "gate.weight"] @ xg)
    s = st[2]
    at = k @ v
    y = r @ (w[a + "time_faaaa"].view(H, N, 1) * at + s)
    st[2] = at + dec * s
    y = F.group_norm(y.flatten().unsqueeze(0), num_groups=H, weight=w[a + "ln_x.weight"], bias=w[a + "ln_x.bias"], eps=GN_EPS).squeeze(0) * g
    return w[a + "output.weight"] @ y


def channel_mixing(w, f, x, st, version):
    sx = st[1] - x if version == 6 else st[1]
    st[1] = x
    if version == 6:
        xk = x + sx * w[f + "time_maa_k"].flatten()
        xr = x + sx * w[f + "time_maa_r"].flatten()
    else:
        xk = x * w[f + "time_mix_k"].flatten() + sx * (1 - w[f + "time_mix_k"].flatten())
        xr = x * w[f + "time_mix_r"].flatten() + sx * (1 - w[f + "time_mix_r"].flatten())
    r = torch.sigmoid(w[f + "receptance.weight"] @ xr)
    k = torch.relu(w[f + "key.weight"] @ xk) ** 2
    return r * (w[f + "value.weight"] @ k)


def rnn_step(w, tok, state, version):
    x = w["emb.weight"][tok]
    for i in range(L):
        p = f"blocks.{i}."
        if i == 0:
            x = ln(w, p + "ln0", x)
        x = x + time_mixing(w, p + "att.", ln(w, p + "ln1", x), state[i], version)
        x = x + channel_mixing(w, p + "ffn.", ln(w, p + "ln2", x), state[i], version)
    return ln(w, "ln_out", x) @ w["head.weight"].T


# ---------------------------------------------------------------- HF layout (RWKV/v5-Eagle-*-HF)

def hf_name(k):
    k = k.replace("emb.weight", "rwkv.embeddings.weight").replace("ln_out.", "rwkv.ln_out.")
    k = k.replace("blocks.", "rwkv.blocks.").replace(".ln0.", ".pre_ln.")
    k = k.replace(".att.", ".attention.").replace(".ffn.", ".feed_forward.")
    for a, b in (("time_mix_k", "time_mix_key"), ("time_mix_v", "time_mix_value"),
                 ("time_mix_r", "time_mix_receptance"), ("time_mix_g", "time_mix_gate")):
        if k.endswith(a):
            k = k[: -len(a)] + b
    return k


def run(version):
    w16 = make_weights(version, seed=version)
    w = {k: v.double() for k, v in w16.items()}
    lg_rec = gpt_forward(w, IDS, version, wkv_recurrent)[0]
    lg_chk = gpt_forward(w, IDS, version, wkv_chunked)[0]
    st = rnn_init()
    lg_rnn = torch.stack([rnn_step(w, t, st, version) for t in IDS])
    d1, d2 = (lg_rec - lg_chk).abs().max().item(), (lg_rec - lg_rnn).abs().max().item()
    assert d1 < 1e-9 and d2 < 1e-9, (d1, d2)
    greedy, last = [], lg_rnn[-1]
    for _ in range(8):
        t = int(last.argmax())
        greedy.append(t)
        last = rnn_step(w, t, st, version)
    name = f"rwkv{version}-tiny"
    out = os.path.join(MODELS, name)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    if version == 6:
        torch.save(w16, os.path.join(out, name + ".pth"))
    else:
        save_file({hf_name(k): v.contiguous() for k, v in w16.items()}, os.path.join(out, "model.safetensors"),
                  metadata={"format": "pt"})
        cfg = {"architectures": ["RwkvForCausalLM"], "model_type": "rwkv5", "model_version": "5_2",
               "attention_hidden_size": C, "hidden_size": C, "head_size": N, "intermediate_size": FFN,
               "num_hidden_layers": L, "vocab_size": V, "layer_norm_epsilon": 1e-5, "rescale_every": 6,
               "bos_token_id": 0, "eos_token_id": 0, "tie_word_embeddings": False, "context_length": 4096}
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(cfg, f, indent=1)
    ref = {"version": version, "ids": IDS, "vocab": V, "logits": [round(v, 7) for v in lg_rec.flatten().tolist()],
           "greedy": greedy, "check": {"recurrent_vs_chunked": d1, "gpt_vs_rnn": d2}}
    with open(os.path.join(out, "ref.json"), "w") as f:
        json.dump(ref, f)
    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
    print(f"{name}: {size / 1024:.0f} KiB, recurrent vs chunked {d1:.2e}, GPT vs RNN {d2:.2e}, "
          f"last top3 {lg_rec[-1].topk(3).indices.tolist()}, greedy {greedy}")


# ---------------------------------------------------------------- World tokenizer (RWKV-v5/tokenizer/rwkv_tokenizer.py)

TEXTS = [
    "Hello, world! The Eiffel tower is in the city of",
    "  leading spaces\tand tabs\n\nUser: hi\n\nAssistant:",
    "中文测试：你好，世界。日本語もある。",
    "Emoji 🙂 and accents: café, naïve, Ærøskøbing; code: for (i = 0; i < n; i++) { x += y; }",
    "byte soup \x00\x01\x7f and digits 1234567890",
]


def load_vocab(path):
    idx2tok = {}
    with open(path, "r", encoding="utf-8") as f:
        for l in f:
            idx = int(l[:l.index(" ")])
            x = ast.literal_eval(l[l.index(" "):l.rindex(" ")])
            x = x.encode("utf-8") if isinstance(x, str) else x
            assert isinstance(x, bytes) and len(x) == int(l[l.rindex(" "):])
            idx2tok[idx] = x
    return idx2tok, [l for l in open(path, "r", encoding="utf-8")]


def encode(tok2idx, maxlen, src):
    """TRIE_TOKENIZER.encodeBytes: greedy longest match."""
    out, i = [], 0
    while i < len(src):
        for n in range(min(maxlen, len(src) - i), 0, -1):
            t = tok2idx.get(src[i:i + n])
            if t is not None:
                out.append(t)
                i += n
                break
        else:
            raise ValueError("no token")
    return out


def tokenizer_cases(vocab_path):
    idx2tok, lines = load_vocab(vocab_path)
    tok2idx = {v: k for k, v in idx2tok.items()}
    maxlen = max(len(v) for v in idx2tok.values())
    cases, keep = [], set()
    for t in TEXTS:
        b = t.encode("utf-8")
        ids = encode(tok2idx, maxlen, b)
        assert b"".join(idx2tok[i] for i in ids) == b
        cases.append({"text": t, "ids": ids})
        for i in range(len(b)):
            for n in range(1, min(maxlen, len(b) - i) + 1):
                if b[i:i + n] in tok2idx:
                    keep.add(tok2idx[b[i:i + n]])
    os.makedirs(TOKDIR, exist_ok=True)
    with open(os.path.join(TOKDIR, "rwkv_vocab_subset.txt"), "w", encoding="utf-8", newline="\n") as f:
        for l in lines:
            if int(l[:l.index(" ")]) in keep:
                f.write(l if l.endswith("\n") else l + "\n")
    with open(os.path.join(TOKDIR, "cases.json"), "w", encoding="utf-8") as f:
        json.dump({"vocab_lines": len(lines), "cases": cases}, f, ensure_ascii=False, indent=1)
    print(f"tokenizer: {len(keep)} of {len(lines)} entries kept; ids of case 0 {cases[0]['ids']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_grad_enabled(False)
    run(6)
    run(5)
    if len(sys.argv) > 1:
        tokenizer_cases(os.path.join(sys.argv[1], "RWKV-v5", "tokenizer", "rwkv_vocab_v20230424.txt"))
