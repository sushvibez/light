"""Tiny fixture for FLiTo's flow-matching generators from the release's code.

usage: python ref_flito_fm.py <ml-flito checkout> <out dir>

flito_teacher_fm and flito_4step_dmdinit sample with lito.models.dit.
DiffusionTransformer (adaLN DiT blocks with cross attention to the image
tokens, a Fourier time embedding), not the mean-flow DiT of flito_1step.
This builds a seeded tiny one as their checkpoints configure it (SwiGLU,
RMSNorm q/k, a learned positional matrix through pos_proj) and integrates
with the release's odelibs.ode_solvers.odeint the way LiToDiTTrainer.
flow_matching_sampling does: ts = linspace(t_eps, 1, steps + 1), t_eps
1e-4, and with CFG the batch doubled, the second half's image tokens
dropped (cond_drop_ids: every token replaced by y_embedding) and
forward_with_cfg's uncond + s (cond - uncond).

Writes fm.safetensors (the generator under velocity_estimator_ema.module.)
and fm_case.safetensors / fm_case.json:
  x, cond            the noise (1, 16, 8) and image tokens (1, 6, 24)
  call, call_uncond  one forward at t 0.3, with and without the image
  heun3_cfg3         3 Heun steps at CFG 3 (the teacher's sampler, shorter)
  euler2             2 Euler steps without CFG (dmdinit's), both
                     unnormalised (x * 1.6464 + 0.0661)

timm's Mlp, the config helpers (instantiate_from_config builds the
FourierEmbed time embedder) and plibs are stand-ins.
"""

import json
import os
import sys
import types

import torch
from safetensors.torch import save_file

src, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(src, "src"))


class Mlp(torch.nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=torch.nn.GELU, drop=0.0, bias=True, **kw):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_features, hidden_features or in_features, bias=bias)
        self.act = act_layer()
        self.fc2 = torch.nn.Linear(hidden_features or in_features, out_features or in_features, bias=bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DropPath(torch.nn.Identity):
    def __init__(self, *a, **k):
        super().__init__()


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def instantiate(config):
    from lito.models import layers

    assert config["target"] == "lito.models.layers.FourierEmbed", config
    return layers.FourierEmbed(**config["params"])


stub("timm")
stub("timm.models")
stub("timm.models.vision_transformer", Mlp=Mlp, DropPath=DropPath)
su = stub("lito.script_utils")
su.config_utils = stub("lito.script_utils.config_utils", instantiate_from_config=instantiate)
pl = stub("plibs")
pl.ppoint = stub("plibs.ppoint", PackedPoint=object)
pl.utils = stub("plibs.utils")

from lito.models import dit  # noqa: E402
from lito.odelibs import ode_solvers  # noqa: E402

torch.manual_seed(0)
os.makedirs(out, exist_ok=True)
NL, DL, DC, NC, D, H, NB, NF = 16, 8, 24, 6, 32, 4, 2, 4
T_EPS, MEAN, STD = 1e-4, 0.0661, 1.6464
m = dit.DiffusionTransformer(
    time_embedder_config=dict(target="lito.models.layers.FourierEmbed",
                              params=dict(dim_pos=1, include_input=False, min_freq_log2=0, max_freq_log2=12, num_freqs=NF,
                                          log_sampling=True)),
    num_latent=NL, dim_latent=DL, dim_cond_token=DC, patch_size=1, cond_drop_prob=0.1, num_blocks=NB, dim_hidden=D,
    num_self_heads=H, drop_path=0.0, use_rmsnorm=True, use_swiglu=True, mlp_ratio=4, learn_positional_encoding=True,
)
m.init_positional_embedding(torch.zeros(NL, D))
m = m.eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if p.ndim == 1:
            p.copy_(torch.randn_like(p) * 0.3)
            if n.endswith(".scale") or (n.endswith(".weight") and "norm" in n or "_ln" in n):
                p.add_(1.0)
        else:
            p.copy_(torch.randn_like(p) * (1.0 / p.shape[-1] ** 0.5))
    m.cond_embedder.y_embedding.copy_(torch.randn(DC))

x = torch.randn(1, NL, DL)
cond = torch.randn(1, NC, DC)


def sample(steps, method, cfg_scale):
    """LiToDiTTrainer.flow_matching_sampling with estimate_velocity_sampling, use_ema, no rope."""
    use_cfg = cfg_scale > 1.0
    x0, c = x, cond
    drop = None
    if use_cfg:
        x0, c = torch.cat([x, x]), torch.cat([cond, cond])
        drop = torch.cat([torch.zeros(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool)])

    def func(t, xx):
        t = t.expand(xx.shape[0])
        if use_cfg:
            return m.forward_with_cfg(tokens=xx, t=t, cond=c, cond_drop_ids=drop, cfg_scale=cfg_scale)
        return m(tokens=xx, t=t, cond=c, cond_drop_ids=drop)

    ts = torch.linspace(T_EPS, 1, steps + 1)
    s = ode_solvers.odeint(func=func, x0=x0, ts=ts, method=method)
    if use_cfg:
        s, _ = s.chunk(2, dim=0)
    return s * STD + MEAN


with torch.no_grad():
    t = torch.full((1,), 0.3)
    call = m(tokens=x, t=t, cond=cond)
    call_uncond = m(tokens=x, t=t, cond=cond, cond_drop_ids=torch.ones(1, dtype=torch.bool))
    heun = sample(3, "heun", 3.0)
    euler = sample(2, "euler", 1.0)

sd = {"velocity_estimator_ema.module." + k: v.contiguous() for k, v in m.state_dict().items()}
save_file(sd, os.path.join(out, "fm.safetensors"))
save_file({"x": x, "cond": cond, "call": call.contiguous(), "call_uncond": call_uncond.contiguous(),
           "heun3_cfg3": heun.contiguous(), "euler2": euler.contiguous()}, os.path.join(out, "fm_case.safetensors"))
json.dump({"num_latent": NL, "dim_latent": DL, "dim_hidden": D, "num_heads": H, "blocks": NB, "t_eps": T_EPS,
           "latent_mean": MEAN, "latent_std": STD}, open(os.path.join(out, "fm_case.json"), "w"))
print("call", float(call.abs().mean()), "uncond", float(call_uncond.abs().mean()), "heun", float(heun.abs().mean()),
      "euler", float(euler.abs().mean()))
