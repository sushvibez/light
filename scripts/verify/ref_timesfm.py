"""Tiny-weight reference for TimesFM 2.5 and 2.0 (google-research/timesfm, transformers).

Usage: python -I ref_timesfm.py <light testdata dir> <timesfm checkout>

TimesFM 2.5: builds the official PyTorch module (src/timesfm/timesfm_2p5)
with a small random definition (F32, CPU) and forecasts through its own
compile() + forecast() path (padding to the context, NaN handling, input
normalisation, autoregressive decoding past one output patch, flip
invariance, the continuous quantile head, quantile-crossing fix,
non-negativity). The same weights are also saved under the transformers
TimesFm2_5ModelForPrediction names, after checking that class gives the
same forecast for a horizon within one output patch.

TimesFM 2.0: builds transformers' TimesFmModelForPrediction with a small
random config. Its forward() re-reads a shifted padding mask when it decodes
more than one output patch, so the autoregressive loop here is the original
v1 decode (patched_decoder.decode) around the class's own decoder and
horizon head; a horizon of one output patch is checked against forward().

Writes <testdata>/timesfm-tiny/: v25.safetensors (official names),
v25_hf.safetensors (transformers names) + v25_hf.json, v20.safetensors +
v20.json (transformers config), ref.safetensors and cases.json.
"""
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

torch.set_grad_enabled(False)


def tiny_v25(src):
    sys.path.insert(0, os.path.join(src, "src"))
    from timesfm import configs
    from timesfm.timesfm_2p5 import timesfm_2p5_base as base
    from timesfm.timesfm_2p5 import timesfm_2p5_torch as tt

    D, P, O, OS = 32, 8, 16, 48
    definition = base.TimesFM_2p5_200M_Definition(
        input_patch_len=P, output_patch_len=O, output_quantile_len=OS,
        tokenizer=configs.ResidualBlockConfig(input_dims=2 * P, hidden_dims=D, output_dims=D, use_bias=True, activation="swish"),
        stacked_transformers=configs.StackedTransformersConfig(num_layers=2, transformer=configs.TransformerConfig(
            model_dims=D, hidden_dims=D, num_heads=2, attention_norm="rms", feedforward_norm="rms", qk_norm="rms",
            use_bias=False, use_rotary_position_embeddings=True, ff_activation="swish", fuse_qkv=True)),
        output_projection_point=configs.ResidualBlockConfig(input_dims=D, hidden_dims=D, output_dims=O * 10, use_bias=False, activation="swish"),
        output_projection_quantiles=configs.ResidualBlockConfig(input_dims=D, hidden_dims=D, output_dims=OS * 10, use_bias=False, activation="swish"),
    )

    class Tiny(tt.TimesFM_2p5_200M_torch_module):
        config = definition

    torch.manual_seed(25)
    mod = Tiny().float().eval()
    for name, p in mod.named_parameters():
        if name.endswith(".scale"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("per_dim_scale"):
            p.copy_(0.5 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.copy_(0.05 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
    wrapper = tt.TimesFM_2p5_200M_torch(torch_compile=False)
    wrapper.model = mod
    return configs, wrapper, mod


def v25_to_hf(state, layers):
    out = {}
    for k, v in state.items():
        n = k
        n = n.replace("tokenizer.hidden_layer", "model.input_ff_layer.input_layer")
        n = n.replace("tokenizer.output_layer", "model.input_ff_layer.output_layer")
        n = n.replace("tokenizer.residual_layer", "model.input_ff_layer.residual_layer")
        n = n.replace("hidden_layer", "input_layer")
        if n.startswith("stacked_xf."):
            i = n.split(".")[1]
            rest = n[len("stacked_xf." + i + "."):]
            p = "model.layers." + i + "."
            if rest == "attn.qkv_proj.weight":
                q, kk, vv = torch.chunk(v, 3, dim=0)
                out[p + "self_attn.q_proj.weight"] = q.contiguous()
                out[p + "self_attn.k_proj.weight"] = kk.contiguous()
                out[p + "self_attn.v_proj.weight"] = vv.contiguous()
                continue
            n = p + {
                "pre_attn_ln.scale": "input_layernorm.weight",
                "post_attn_ln.scale": "post_attention_layernorm.weight",
                "pre_ff_ln.scale": "pre_feedforward_layernorm.weight",
                "post_ff_ln.scale": "post_feedforward_layernorm.weight",
                "attn.out.weight": "self_attn.o_proj.weight",
                "attn.query_ln.scale": "self_attn.q_norm.weight",
                "attn.key_ln.scale": "self_attn.k_norm.weight",
                "attn.per_dim_scale.per_dim_scale": "self_attn.scaling",
                "ff0.weight": "mlp.fc1.weight",
                "ff1.weight": "mlp.fc2.weight",
            }[rest]
        out[n] = v.contiguous()
    return out


def run_v25(out_dir, src):
    configs, wrapper, mod = tiny_v25(src)
    save_file({k: v.contiguous() for k, v in mod.state_dict().items()}, os.path.join(out_dir, "v25.safetensors"))
    rng = np.random.default_rng(3)
    t = np.arange(120, dtype=np.float64)
    seasonal = 5 + 2 * np.sin(2 * np.pi * t / 12) + 0.05 * t + 0.3 * rng.standard_normal(120)
    signed = 3 * np.cos(2 * np.pi * t / 7) - 1 + 0.5 * rng.standard_normal(120)
    gappy = seasonal[:30].copy() * 40
    gappy[:3] = np.nan
    gappy[11] = np.nan
    gappy[17:19] = np.nan
    cases = [
        # name, series, horizon, context, normalize, flip, positive, continuous, fix crossing
        ("ar_all_flags", seasonal[:50], 40, 64, True, True, True, True, True),
        ("truncate_plain", signed[:100], 10, 64, False, False, True, False, False),
        ("nan_gaps", gappy, 33, 40, True, True, True, True, False),
        ("long_flip_noq", signed[:90], 45, 96, True, True, False, False, True),
    ]
    refs, meta = {}, {}
    for name, series, horizon, ctx, norm, flip, pos, cont, fix in cases:
        fc = configs.ForecastConfig(max_context=ctx, max_horizon=horizon, normalize_inputs=norm,
                                    use_continuous_quantile_head=cont, force_flip_invariance=flip,
                                    infer_is_positive=pos, fix_quantile_crossing=fix)
        wrapper.compile(fc)
        point, quant = wrapper.forecast(horizon, [series.astype(np.float32)])
        refs[name + ".input"] = torch.tensor(series, dtype=torch.float32)
        refs[name + ".point"] = torch.tensor(point[0], dtype=torch.float32)
        refs[name + ".quantiles"] = torch.tensor(quant[0][:, 1:], dtype=torch.float32)
        meta[name] = {"model": "v25", "horizon": horizon, "context": ctx, "normalize": norm, "flip": flip,
                      "positive": pos, "continuous": cont, "fix_crossing": fix}
        print(name, point.shape, quant.shape, float(np.abs(point).mean()))

    # The same weights under transformers' names, checked against the
    # official forecast for a horizon within one output patch.
    from transformers import TimesFm2_5Config, TimesFm2_5ModelForPrediction
    hcfg = TimesFm2_5Config(patch_length=8, context_length=64, horizon_length=16, num_hidden_layers=2, hidden_size=32,
                            intermediate_size=32, head_dim=16, num_attention_heads=2, num_key_value_heads=2,
                            output_quantile_len=48, rope_parameters={"rope_theta": 10000.0, "rope_type": "default"})
    hf = TimesFm2_5ModelForPrediction(hcfg).float().eval()
    hstate = v25_to_hf(mod.state_dict(), 2)
    missing, unexpected = hf.load_state_dict(hstate, strict=False)
    if missing or unexpected:
        raise SystemExit(f"v25 hf mapping: missing {missing}, unexpected {unexpected}")
    series = refs["truncate_plain.input"][-64:]
    fc = configs.ForecastConfig(max_context=64, max_horizon=16, normalize_inputs=True, use_continuous_quantile_head=True,
                                force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=False)
    wrapper.compile(fc)
    point, quant = wrapper.forecast(16, [series.numpy()])
    ho = hf(past_values=[series], forecast_context_len=64)
    d = max(float((ho.mean_predictions[0] - torch.tensor(point[0])).abs().max()),
            float((ho.full_predictions[0, :, 1:] - torch.tensor(quant[0][:, 1:])).abs().max()))
    print("v25 transformers vs official: max diff", d)
    if d > 1e-4:
        raise SystemExit("transformers TimesFm2_5 does not match the official module")
    save_file(hstate, os.path.join(out_dir, "v25_hf.safetensors"))
    with open(os.path.join(out_dir, "v25_hf.json"), "w", encoding="utf-8") as f:
        json.dump(hcfg.to_dict(), f, indent=1, default=str)
    return refs, meta


def v20_decode(model, series, horizon, ctx, freq):
    """The original v1 decode loop around transformers' decoder and head."""
    cfg = model.config
    ts = torch.tensor(series, dtype=torch.float32)[-ctx:]
    n = ts.shape[0]
    pad = ctx - n if n < ctx else 0
    final_out = torch.cat([torch.zeros(pad), ts])[None]
    paddings = torch.cat([torch.ones(pad), torch.zeros(n + horizon)])[None]
    fr = torch.tensor([[freq]])
    o = cfg.horizon_length
    outs = []
    for _ in range((horizon + o - 1) // o):
        cur = paddings[:, : final_out.shape[1]]
        dec = model.decoder(past_values=final_out[:, -ctx:], past_values_padding=cur[:, -ctx:], freq=fr)
        fp = model._postprocess_output(dec.last_hidden_state, (dec.loc, dec.scale))
        outs.append(fp[:, -1, :o, :])
        final_out = torch.cat([final_out, fp[:, -1, :o, 0]], dim=-1)
    return torch.cat(outs, dim=1)[0, :horizon]


def run_v20(out_dir):
    from transformers import TimesFmConfig, TimesFmModelForPrediction
    cfg = TimesFmConfig(patch_length=8, context_length=64, horizon_length=16, freq_size=3, num_hidden_layers=2,
                        hidden_size=32, intermediate_size=48, head_dim=16, num_attention_heads=2,
                        use_positional_embedding=True)
    torch.manual_seed(20)
    m = TimesFmModelForPrediction(cfg).float().eval()
    for name, p in m.named_parameters():
        if "layernorm" in name or "layer_norm.weight" in name:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.copy_(0.05 * torch.randn_like(p))
        elif name.endswith("scaling"):
            p.copy_(0.5 * torch.randn_like(p))
        elif "freq_emb" in name:
            p.copy_(0.5 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(out_dir, "v20.safetensors"))
    with open(os.path.join(out_dir, "v20.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=1, default=str)

    rng = np.random.default_rng(4)
    t = np.arange(150, dtype=np.float64)
    s1 = 10 + 3 * np.sin(2 * np.pi * t / 10) + 0.5 * rng.standard_normal(150)
    s2 = -2 + np.cos(2 * np.pi * t / 6) * 4 + 0.02 * t + 0.4 * rng.standard_normal(150)
    # One output patch: the decode loop agrees with transformers' forward().
    want = m(past_values=[torch.tensor(s2[:45], dtype=torch.float32)], freq=[2]).full_predictions[0]
    got = v20_decode(m, s2[:45], 16, 64, 2)
    d = float((want - got).abs().max())
    print("v20 decode vs forward: max diff", d)
    if d > 1e-5:
        raise SystemExit("v20 decode loop does not match TimesFmModelForPrediction")
    cases = [
        # name, series, horizon, context, freq, positive
        ("v20_ar", s1[:50], 40, 64, 1, True),
        ("v20_slide", s2[:100], 37, 64, 0, False),
        ("v20_short", s2[:5], 16, 64, 2, False),
    ]
    refs, meta = {}, {}
    for name, series, horizon, ctx, freq, pos in cases:
        full = v20_decode(m, series, horizon, ctx, freq)
        if pos and series.min() >= 0:
            full = full.clamp_min(0)
        refs[name + ".input"] = torch.tensor(series, dtype=torch.float32)
        refs[name + ".point"] = full[:, 0].contiguous()
        refs[name + ".quantiles"] = full[:, 1:].contiguous()
        meta[name] = {"model": "v20", "horizon": horizon, "context": ctx, "freq": freq, "positive": pos}
        print(name, tuple(full.shape), float(full[:, 0].abs().mean()))
    return refs, meta


def main():
    out_dir = os.path.join(sys.argv[1], "timesfm-tiny")
    os.makedirs(out_dir, exist_ok=True)
    refs, meta = run_v25(out_dir, sys.argv[2])
    r2, m2 = run_v20(out_dir)
    refs.update(r2)
    meta.update(m2)
    save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(out_dir, "ref.safetensors"))
    with open(os.path.join(out_dir, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
