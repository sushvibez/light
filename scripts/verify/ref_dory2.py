#!/usr/bin/env python3
"""Tiny Nemotron Dory2.0 (dory2) reference for models/dory2_test.go.

    python -I scripts/verify/ref_dory2.py <dory2.py> <out_dir> <out.json>

<dory2.py> is the release's model file, vllm/model_executor/models/dory2.py
of the vLLM branch the model card points to (fladhak/vllm,
dory2-rebase-20261103, commit ff70447f1857821d232112f52091037130156fb5).
transformers has no Dory2 (only Dory 1.0), so the reference is that file run
on the CPU: its Dory2ForCausalLM, load_weights, loop conditioning tables,
loop seam, state update, decoder layers, attention module (with its
last-loop KV stash) and the input / loop / output stages are executed as
they are. vLLM's runtime pieces it imports are replaced by small torch stubs
below: linear layers, RMSNorm, the embedding and LM head, the paged
attention (causal attention over a per-cache key / value store written at
the call's positions, so a loop-shared cache is overwritten as vLLM's slots
are), and the gated delta product mixer. The mixer stub keeps the release
layer's forward / load_in_proj_weight code and runs the recurrence of its
fused_recurrent_gated_delta_product kernel (ops/gated_delta_product.py): per token, decay once, then m delta-rule steps with L2-normalised
keys (eps 1e-6 under the root), beta = sigmoid(b) per step, the query
(normalised, scaled by dk^-0.5) read after the last step; value head hv uses
key group hv // (HV / H); then the gated group RMSNorm
rms(o * silu(z)) * w over groups of value_dim / key heads channels.

The checkpoint is written in the release's naming and dtype (BF16, per-role
GDP projections with the m copies of v / k / b stacked, q / k / v attention
projections, conv1d (C, 1, K)) and read back through the release's
load_weights.

Recorded, all float64 (the release's sinusoidal loop embedding stays
float32, as it is written), for a fixed 12-token sequence:
- Full: logits of one forward over the whole sequence at loop counts 1-4
  (n_recurrent_loops 4 sizes the tables; a request selects fewer);
- Decode: the 7-token prompt's prefill then one token at a time, per-loop
  KV caches, at loop counts 1 and 3;
- LastLoop: the same with recurrent_kv_cache_mode "last_loop" at 3 loops
  (earlier tokens' keys / values from their last loop only, so it differs
  from the full forward).
"""
import contextlib
import importlib.util
import json
import math
import os
import sys
import types

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

model_file, out_dir, out_json = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(0)
# The reference runs in float64 (Light's F32 is compared with it); the
# random weights are drawn in float32 and stored in BF16.
torch.set_default_dtype(torch.float64)

# ---------------------------------------------------------------- stubs


def module(name, **attrs):
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        n = ".".join(parts[:i])
        if n not in sys.modules:
            m = types.ModuleType(n)
            m.__path__ = []
            sys.modules[n] = m
    m = sys.modules[name]
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


class Any:
    def __init__(self, *a, **k):
        pass


CTX = {"pos": 0}  # the position of the call's first token
STATEFUL = []


class RMSNorm(nn.Module):
    def __init__(self, hidden, eps=1e-6, **k):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.variance_epsilon = eps

    def forward(self, x):
        dt = x.dtype
        x = x.double()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return x.to(dt) * self.weight


class StubLinear(nn.Module):
    def __init__(self, input_size, output_size, bias=False, **k):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(output_size, input_size))
        self.weight.weight_loader = lambda p, w: p.data.copy_(w)
        self.bias = nn.Parameter(torch.zeros(output_size)) if bias else None

    def forward(self, x):
        return F.linear(x, self.weight, self.bias), None


class QKVParallelLinear(StubLinear):
    def __init__(self, hidden, head_dim, heads, kv_heads, bias=False, **k):
        super().__init__(hidden, (heads + 2 * kv_heads) * head_dim, bias)
        q, kv = heads * head_dim, kv_heads * head_dim
        offs = {"q": (0, q), "k": (q, kv), "v": (q + kv, kv)}

        def loader(p, w, shard):
            o, n = offs[shard]
            p.data[o:o + n].copy_(w)

        self.weight.weight_loader = loader


class VocabParallelEmbedding(nn.Module):
    def __init__(self, vocab, hidden, **k):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(vocab, hidden))

    def forward(self, ids):
        return F.embedding(ids, self.weight)


class ParallelLMHead(VocabParallelEmbedding):
    def __init__(self, vocab, hidden, bias=False, **k):
        super().__init__(vocab, hidden)


class LogitsProcessor:
    def __init__(self, vocab):
        pass

    def __call__(self, head, h):
        return h @ head.weight.t()


class Attention(nn.Module):
    """Causal attention over a key / value store written at the call's
    positions (paged-cache semantics: a later write to a slot replaces it)."""

    def __init__(self, heads, head_dim, scale, num_kv_heads, **k):
        super().__init__()
        self.h, self.hd, self.scale, self.kv = heads, head_dim, scale, num_kv_heads
        self.reset()
        STATEFUL.append(self)

    def reset(self):
        self.k = torch.zeros(0, self.kv, self.hd)
        self.v = torch.zeros(0, self.kv, self.hd)

    def forward(self, q, k, v):
        T, P = q.shape[0], CTX["pos"]
        k, v = k.view(T, self.kv, self.hd), v.view(T, self.kv, self.hd)
        if self.k.shape[0] < P + T:
            pad = P + T - self.k.shape[0]
            self.k = torch.cat([self.k, torch.zeros(pad, self.kv, self.hd)])
            self.v = torch.cat([self.v, torch.zeros(pad, self.kv, self.hd)])
        self.k[P:P + T], self.v[P:P + T] = k, v
        K, V = self.k[:P + T], self.v[:P + T]
        g = self.h // self.kv
        K, V = K.repeat_interleave(g, 1), V.repeat_interleave(g, 1)
        s = torch.einsum("thd,shd->hts", q.view(T, self.h, self.hd), K) * self.scale
        mask = torch.arange(P + T)[None, :] > (P + torch.arange(T))[:, None]
        s = s.masked_fill(mask, float("-inf"))
        return torch.einsum("hts,shd->thd", s.softmax(-1), V).reshape(T, self.h * self.hd)


class GDPState:
    def __init__(self, owner):
        self.owner = owner
        self.reset()
        STATEFUL.append(self)

    def reset(self):
        o = self.owner
        self.conv = torch.zeros(o.conv_dim, o.conv_kernel_size - 1)
        self.ssm = torch.zeros(o.num_v_heads, o.head_v_dim, o.head_k_dim)


class GatedDeltaProductAttention(nn.Module):
    def __init__(self, config, vllm_config, prefix="", cache_prefixes=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_v_dim = config.linear_value_head_dim
        self.head_k_dim = config.linear_key_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = m = config.linear_num_householder
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.conv_dim = m * self.value_dim + (m + 1) * self.key_dim
        self.local_v_heads, self.local_k_heads = self.num_v_heads, self.num_k_heads
        self.local_value_dim, self.local_key_dim = self.value_dim, self.key_dim
        sizes = [self.value_dim] * (m + 1) + [self.key_dim] * (m + 1) + [self.num_v_heads] * (m + 1)
        self.in_proj = StubLinear(self.hidden_size, sum(sizes))
        offs = [sum(sizes[:i]) for i in range(len(sizes))]

        def loader(p, w, shard):
            p.data[offs[shard]:offs[shard] + sizes[shard]].copy_(w)

        self.in_proj.weight.weight_loader = loader
        self.conv1d = nn.Module()
        self.conv1d.weight = nn.Parameter(torch.zeros(self.conv_dim, 1, self.conv_kernel_size))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNorm(self.value_dim, eps=config.rms_norm_eps)
        self.norm.group_size = self.value_dim // self.num_k_heads
        self.norm.eps = config.rms_norm_eps
        self.out_proj = StubLinear(self.value_dim, self.hidden_size)
        self.cache_prefixes = list(cache_prefixes or [prefix])
        self.states = [GDPState(self) for _ in self.cache_prefixes]

    def add_cache(self, prefix):
        self.cache_prefixes.append(prefix)
        self.states.append(GDPState(self))
        return len(self.cache_prefixes) - 1

    # The release's load_in_proj_weight, as is.
    def load_in_proj_weight(self, role, loaded_weight):
        m = self.num_householder
        first_shard = {"z": 0, "v": 1, "k": m + 1, "q": 2 * m + 1, "b": 2 * m + 2, "a": 3 * m + 2}
        pieces = loaded_weight.chunk(m) if role in ("v", "k", "b") else (loaded_weight,)
        loader = self.in_proj.weight.weight_loader
        for i, piece in enumerate(pieces):
            loader(self.in_proj.weight, piece, first_shard[role] + i)

    # The release's forward, with the custom ops called directly.
    def forward(self, hidden_states, cache_index=0):
        num_tokens = hidden_states.shape[0]
        m = self.num_householder
        projected, _ = self.in_proj(hidden_states)
        conv_end = self.local_value_dim + m * self.local_value_dim + (m + 1) * self.local_key_dim
        z = projected[:, : self.local_value_dim]
        mixed_qkv = projected[:, self.local_value_dim:conv_end]
        b = projected[:, conv_end:conv_end + m * self.local_v_heads]
        a = projected[:, conv_end + m * self.local_v_heads:]
        core_attn_out = self.core(mixed_qkv, b, a, self.states[cache_index])
        normed = gated_group_rms_norm(core_attn_out.reshape(num_tokens, self.local_value_dim), z,
                                      self.norm.weight, self.norm.eps, self.norm.group_size)
        output, _ = self.out_proj(normed)
        return output

    def core(self, mixed_qkv, b, a, st):
        """Causal conv (SiLU) on the cache's conv state, then
        fused_recurrent_gated_delta_product's arithmetic."""
        T = mixed_qkv.shape[0]
        w = self.conv1d.weight[:, 0]  # (C, K)
        x = torch.cat([st.conv, mixed_qkv.t()], 1)  # (C, K-1+T)
        Kc = w.shape[1]
        conv = torch.stack([(x[:, t:t + Kc] * w).sum(1) for t in range(T)], 0)
        st.conv = x[:, -(Kc - 1):].clone()
        conv = F.silu(conv)
        M, H, HV, K, V = self.num_householder, self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim
        VD, KD = HV * V, H * K
        scale = K ** -0.5
        out = torch.zeros(T, HV, V)
        h = st.ssm  # (HV, V, K)
        negA = -self.A_log.double().exp()
        for t in range(T):
            row = conv[t]
            g = negA * F.softplus(a[t].double() + self.dt_bias.double(), threshold=20.0)
            h = h * g.exp()[:, None, None]
            for s in range(M):
                bv = row[s * VD:(s + 1) * VD].view(HV, V)
                bk = row[M * VD + s * KD:M * VD + (s + 1) * KD].view(H, K)
                bk = bk / torch.sqrt((bk * bk).sum(-1, keepdim=True) + 1e-6)
                bk = bk.repeat_interleave(HV // H, 0)  # (HV, K)
                beta = torch.sigmoid(b[t, s * HV:(s + 1) * HV].double())
                bv = (bv - (h * bk[:, None, :]).sum(-1)) * beta[:, None]
                h = h + bv[:, :, None] * bk[:, None, :]
            q = row[M * VD + M * KD:].view(H, K)
            q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
            q = q.repeat_interleave(HV // H, 0)
            out[t] = (h * q[:, None, :]).sum(-1)
        st.ssm = h
        return out


def gated_group_rms_norm(x, z, weight, eps, group_size):
    T, D = x.shape
    y = (x.double() * F.silu(z.double())).view(T, D // group_size, group_size)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y.view(T, D) * weight


@contextlib.contextmanager
def set_model_tag(_):
    yield


def make_layers(n, fn, prefix):
    return 0, n, nn.ModuleList([fn(f"{prefix}.{i}") for i in range(n)])


def extract_layer_index(name):
    return int([p for p in name.split(".") if p.isdigit()][0])


module("vllm.compilation.decorators", support_torch_compile=lambda c: c)
module("vllm.compilation.backends", set_model_tag=set_model_tag)
module("vllm.config", VllmConfig=Any)
module("vllm.distributed", get_tensor_model_parallel_world_size=lambda: 1)
module("vllm.exceptions", VLLMValidationError=ValueError)
module("vllm.model_executor.layers.attention", Attention=Attention)
module("vllm.model_executor.layers.layernorm", RMSNorm=RMSNorm)
module("vllm.model_executor.layers.linear", ColumnParallelLinear=StubLinear, LinearBase=StubLinear,
       LinearMethodBase=Any, QKVParallelLinear=QKVParallelLinear, ReplicatedLinear=StubLinear,
       RowParallelLinear=StubLinear)
module("vllm.model_executor.layers.logits_processor", LogitsProcessor=LogitsProcessor)
module("vllm.model_executor.layers.mamba.gdn.gated_delta_product",
       GatedDeltaProductAttention=GatedDeltaProductAttention)
module("vllm.model_executor.layers.mamba.mamba_utils", MambaStateCopyFunc=Any, MambaStateCopyFuncCalculator=Any,
       MambaStateDtypeCalculator=Any, MambaStateShapeCalculator=Any)
module("vllm.model_executor.layers.vocab_parallel_embedding", ParallelLMHead=ParallelLMHead,
       VocabParallelEmbedding=VocabParallelEmbedding)
module("vllm.model_executor.model_loader.weight_utils", default_weight_loader=lambda p, w: p.data.copy_(w))
module("vllm.sampling_params", SamplingParams=Any)
module("vllm.sequence", IntermediateTensors=Any)
module("vllm.transformers_utils.repo_utils", get_hf_file_to_dict=None)
module("vllm.v1.core.sched.output", NewRequestData=Any, SchedulerOutput=Any)
module("vllm.v1.worker.gpu.input_batch", InputBatch=Any)
module("vllm.v1.worker.gpu.model_states.mamba_hybrid", MambaHybridModelState=Any)
module("vllm.v1.worker.gpu.states", RequestState=Any)
module("vllm.model_executor.models.interfaces", HasInnerState=type("HasInnerState", (), {}), IsHybrid=type("IsHybrid", (), {}),
       SupportsLoopDraft=type("SupportsLoopDraft", (), {}),
       ValidatesRequestParams=type("ValidatesRequestParams", (), {}))
module("vllm.model_executor.models.utils", extract_layer_index=extract_layer_index, make_layers=make_layers,
       maybe_prefix=lambda p, n: f"{p}.{n}" if p else n)


class Cfg(types.SimpleNamespace):
    pass


# The release's config defaults, shrunk.
LT = ("linear_attention mlp full_attention mlp linear_attention mlp "  # input block (6)
      "linear_attention mlp full_attention mlp linear_attention full_attention mlp linear_attention "  # recurrent (8)
      "full_attention mlp linear_attention mlp").split()  # output block (4)
cfg_json = {
    "architectures": ["Dory2ForCausalLM"], "model_type": "dory2", "vocab_size": 61, "hidden_size": 32,
    "tie_word_embeddings": False, "rms_norm_eps": 1e-5, "max_position_embeddings": 4096,
    "bos_token_id": 1, "eos_token_id": 11, "pad_token_id": 11, "num_hidden_layers": len(LT),
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48,
    "hidden_act": "relu2", "linear_num_value_heads": 6, "linear_value_head_dim": 4,
    "linear_num_key_heads": 2, "linear_key_head_dim": 8, "linear_conv_kernel_dim": 4,
    "linear_num_householder": 3, "dtype": "bfloat16", "n_input_layers": 6, "n_recurrent_layers": 8,
    "n_output_layers": 4, "n_recurrent_loops": 4, "loop_conditioning_hidden_size": 16,
    "loop_conditioning_max_loops": 4, "loop_adapter_rank": 6, "loop_input_mixing": True, "layer_types": LT,
}


def build(mode):
    cfg = Cfg(**cfg_json, recurrent_kv_cache_mode=mode, per_tensor_quantization=None)
    vc = Cfg(model_config=Cfg(hf_config=cfg, dtype=torch.float64), scheduler_config=Cfg(max_num_batched_tokens=64),
             parallel_config=Cfg(pipeline_parallel_size=1, tensor_parallel_size=1),
             cache_config=Cfg(mamba_cache_mode="none"), speculative_config=None, use_v2_model_runner=True)
    spec = importlib.util.spec_from_file_location("vllm.model_executor.models.dory2", model_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    module("vllm.transformers_utils.configs.dory2", Dory2Config=Cfg)
    spec.loader.exec_module(mod)
    return mod.Dory2ForCausalLM(vllm_config=vc, prefix="")


# ------------------------------------------------- the checkpoint (release naming)

D, V = cfg_json["hidden_size"], cfg_json["vocab_size"]
H, KV, hd = 4, 2, 8
HV, dv, Hk, dk, M = 6, 4, 2, 8, 3
I, Cd, R = 48, 16, 6
n_in, n_rec = 6, 8
VD, KD = HV * dv, Hk * dk
conv_dim = M * VD + (M + 1) * KD


def rnd(*shape, s=0.2):
    return torch.randn(*shape, dtype=torch.float32) * s


sd = {"model.embed_tokens.weight": rnd(V, D, s=1.0), "lm_head.weight": rnd(V, D, s=0.3),
      "model.norm_f.weight": 1 + rnd(D, s=0.1),
      "model.loop_conditioner.mlp.0.weight": rnd(Cd, 2 * Cd, s=0.3), "model.loop_conditioner.mlp.0.bias": rnd(Cd),
      "model.loop_conditioner.mlp.2.weight": rnd(Cd, Cd, s=0.3), "model.loop_conditioner.mlp.2.bias": rnd(Cd),
      "model.loop_seam.entry_norm.weight": 1 + rnd(D, s=0.1),
      "model.state_update.proj.weight": rnd(D, D), "model.state_update.proj.bias": rnd(D),
      "model.state_update.base_alpha_raw": rnd(D, s=1.0)}
for n in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
    sd[f"model.loop_seam.{n}.weight"], sd[f"model.loop_seam.{n}.bias"] = rnd(D, Cd, s=0.3), rnd(D)
for i, kind in enumerate(LT):
    p = f"model.layers.{i}."
    sd[p + "norm.weight"] = 1 + rnd(D, s=0.1)
    if kind == "linear_attention":
        sd.update({p + "mixer.z_proj.weight": rnd(VD, D), p + "mixer.v_proj.weight": rnd(M * VD, D),
                   p + "mixer.k_proj.weight": rnd(M * KD, D), p + "mixer.q_proj.weight": rnd(KD, D),
                   p + "mixer.b_proj.weight": rnd(M * HV, D, s=0.5), p + "mixer.a_proj.weight": rnd(HV, D, s=0.5),
                   p + "mixer.conv1d.weight": rnd(conv_dim, 1, 4, s=0.5), p + "mixer.dt_bias": rnd(HV, s=0.5),
                   p + "mixer.A_log": torch.rand(HV, dtype=torch.float32) * 1.5 - 0.5, p + "mixer.norm.weight": 1 + rnd(VD, s=0.1),
                   p + "mixer.out_proj.weight": rnd(D, VD)})
    elif kind == "full_attention":
        sd.update({p + "mixer.q_proj.weight": rnd(H * hd, D), p + "mixer.k_proj.weight": rnd(KV * hd, D),
                   p + "mixer.v_proj.weight": rnd(KV * hd, D), p + "mixer.o_proj.weight": rnd(D, H * hd)})
    else:
        sd.update({p + "mixer.up_proj.weight": rnd(I, D), p + "mixer.down_proj.weight": rnd(D, I)})
    if i >= n_in:
        c = p + "loop_conditioning."
        for n in ("gamma_head", "beta_head", "gate_head"):
            sd[c + n + ".weight"], sd[c + n + ".bias"] = rnd(D, Cd, s=0.3), rnd(D, s=0.1)
        sd[c + "up_proj.weight"], sd[c + "down_proj.weight"] = rnd(D, R, s=0.3), rnd(R, D, s=0.3)
        sd[c + "adapter_gate.weight"], sd[c + "adapter_gate.bias"] = rnd(R, Cd, s=0.3), rnd(R)

save_file({k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()},
          os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
json.dump(cfg_json, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
stored = load_file(os.path.join(out_dir, "model.safetensors"))


def load(mode):
    model = build(mode)
    with torch.no_grad():
        loaded = model.load_weights((k, v.double()) for k, v in stored.items())
    want = {k for k, _ in model.named_parameters()}
    assert loaded == want, (want - loaded, loaded - want)
    return model.eval()


ids = torch.randint(0, V, (12,), generator=torch.Generator().manual_seed(1))
PROMPT = 7


def reset():
    for s in STATEFUL:
        s.reset()


def run(model, toks, pos, K):
    CTX["pos"] = pos
    T = toks.shape[0]
    h = model(toks, torch.arange(pos, pos + T), loop_counts=torch.full((T,), K, dtype=torch.int32), num_loops=K)
    return model.compute_logits(h)


def decode(model, K):
    reset()
    out = [run(model, ids[:PROMPT], 0, K)]
    for s in range(PROMPT, len(ids)):
        out.append(run(model, ids[s:s + 1], s, K))
    return torch.cat(out)


def flat(t):
    return [round(v, 7) for v in t.flatten().tolist()]


res = {"IDs": ids.tolist(), "Prompt": PROMPT, "Full": {}, "Decode": {}, "LastLoop": {}}
with torch.no_grad():
    per = load("per_loop")
    for K in (1, 2, 3, 4):
        reset()
        full = run(per, ids, 0, K)
        res["Full"][str(K)] = flat(full)
        if K in (1, 3):
            dec = decode(per, K)
            res["Decode"][str(K)] = flat(dec)
            print(f"K={K}: per-loop cached vs full max diff {(dec - full).abs().max().item():.3g}")
        print(f"K={K}: logits std {full.std().item():.3f}")
    full3 = torch.tensor(res["Full"]["3"]).view(len(ids), V)
    last = load("last_loop")
    dec = decode(last, 3)
    res["LastLoop"]["3"] = flat(dec)
    print(f"K=3: last-loop cached vs full max diff {(dec - full3).abs().max().item():.3g} (prompt rows "
          f"{(dec[:PROMPT] - full3[:PROMPT]).abs().max().item():.3g})")
    f1 = torch.tensor(res["Full"]["1"]).view(len(ids), V)
    f4 = torch.tensor(res["Full"]["4"]).view(len(ids), V)
    print(f"loop count 1 vs 4: logits differ by {(f1 - f4).abs().max().item():.3g}")
json.dump(res, open(out_json, "w"))
