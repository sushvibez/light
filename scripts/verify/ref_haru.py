#!/usr/bin/env python3
"""Haru reference for models/haru_test.go: the release's own code
(github.com/higurashi-ai/Haru, haru/: HaruModel, VibeVoiceCodec,
MeanFlowHead, DuplexSession) on CPU in float32, on a tiny random model.

    python -I scripts/verify/ref_haru.py <Haru checkout> <fixture_dir>

Writes config.json and model.safetensors (the release's layout: lm.*,
model_audio_proj.*, user_audio_proj.*, head.*, codec.*, latent_scale,
latent_bias) and ref.safetensors:
  codec_in / codec_mean     a whole-clip encode (a partial last frame)
  dec_in / dec_out          a whole-sequence decode
  head_hidden / head_noise / head_out   MeanFlowHead.sample (normalized)
  <s>_*                     two greedy sessions (s = ref: a voice reference,
                            listening; s = first: no reference, speak_first):
                            ref_audio, user, gauss (every normal draw in
                            order), prompt_len, tokens, latents, audio
"""
import json
import os
import sys

import numpy as np

FRAME = 12
CFG = {
    "model_type": "haru", "architectures": ["HaruForConditionalGeneration"], "dtype": "float32",
    "sample_rate": 24000, "frame_samples": FRAME, "frame_rate": 2000.0, "latent_dim": 8,
    "pad_token_id": 500, "eop_token_id": 501,
    "lm": {
        "model_type": "qwen3_5_text", "vocab_size": 512, "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "hidden_act": "silu", "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "attention_bias": False,
        "attention_dropout": 0.0, "attn_output_gate": True, "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "mamba_ssm_dtype": "float32",
        "partial_rotary_factor": 0.25,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25,
                            "rope_theta": 10000000, "rope_type": "default"},
        "tie_word_embeddings": True, "initializer_range": 0.02, "eos_token_id": 502,
    },
    "codec": {"latent_dim": 8, "base_channels": 4, "ratios": [2, 3, 2], "encoder_depths": [1, 1, 1, 2],
              "decoder_depths": [2, 1, 1, 1], "norm_eps": 1e-5, "latent_std": 0.5},
    "head": {"hidden_size": 64, "latent_dim": 8, "num_layers": 2, "ffn_ratio": 3.0, "norm_eps": 1e-5,
             "interval_embed": 7.0, "num_steps": 1, "guidance_scale": 1.5, "guidance_range": [1.0, 2.0]},
}


class Detok:
    def decode(self, ids, skip_special_tokens=False):
        return "x"


def main():
    src, out = sys.argv[1], sys.argv[2]
    sys.path.insert(0, os.path.join(os.path.abspath(src), "haru"))
    import torch
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    from haru.config import HaruConfig
    from haru.models.haru import HaruModel
    from haru.session import DuplexConfig, DuplexSession

    cfg = HaruConfig.from_dict(CFG)
    m = HaruModel(cfg).float().eval()
    g = torch.Generator().manual_seed(1)
    for name, p in m.named_parameters():
        if name.endswith("A_log") or name.endswith("dt_bias"):
            p.copy_(p + 0.1 * torch.randn(p.shape, generator=g))
        elif "norm" in name or name.endswith("gamma"):
            p.copy_(1 + 0.15 * torch.randn(p.shape, generator=g)) if "lm." not in name else p.copy_(0.15 * torch.randn(p.shape, generator=g))
        elif name.endswith("bias"):
            p.copy_(0.05 * torch.randn(p.shape, generator=g))
        elif name == "lm.embed_tokens.weight":
            p.copy_(torch.randn(p.shape, generator=g))
        else:
            fan_in = int(np.prod(p.shape[1:])) if p.dim() > 1 else p.shape[0]
            if name.startswith("codec.decoder.up."):
                fan_in = p.shape[0] * p.shape[2] // 2
            p.copy_(torch.randn(p.shape, generator=g) / fan_in ** 0.5)
    m.latent_scale.fill_(1.25)
    m.latent_bias.fill_(0.0625)
    m.tokenizer = Detok()
    os.makedirs(out, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(out, "model.safetensors"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(CFG, f, indent=1)

    ref = {}
    t = np.arange(400, dtype=np.float64)
    clip = (0.4 * np.sin(t * 0.21) + 0.2 * np.sin(t * 0.047 + 1) * np.cos(t * 0.013)).astype(np.float32)
    x = torch.from_numpy(clip[:64].copy())
    ref["codec_in"] = x
    ref["codec_mean"] = m.codec.encode(x)[0]
    lat = torch.randn(5, 8, generator=g)
    ref["dec_in"] = lat
    ref["dec_out"] = m.codec.decode(lat[None])[0]
    hid = torch.randn(1, 64, generator=g)
    noise = torch.randn(1, 8, generator=g)
    ref["head_hidden"], ref["head_noise"] = hid, noise
    ref["head_out"] = m.head.sample(hid, noise, 1.5)

    real_randn = torch.randn
    for s, reference, first in (("ref", clip[100:165], False), ("first", None, True)):
        draws = []

        def randn(*a, **k):
            v = real_randn(*a, **k)
            draws.append(v.detach().float().reshape(-1).clone())
            return v

        torch.randn = randn
        try:
            sess = DuplexSession(m, "", None if reference is None else torch.from_numpy(reference.copy()),
                                 DuplexConfig(temperature=0.0, seed=3, speak_first=first))
            user = clip[200:200 + 9 * FRAME]
            frames = [sess.start()]
            lats = [sess._latent.clone()]
            for i in range(8):
                frames.append(sess.step(user[i * FRAME:(i + 1) * FRAME]))
                lats.append(sess._latent.clone())
        finally:
            torch.randn = real_randn
        ref[s + "_user"] = torch.from_numpy(user.copy())
        if reference is not None:
            ref[s + "_ref_audio"] = torch.from_numpy(reference.copy())
        ref[s + "_gauss"] = torch.cat(draws)
        ref[s + "_prompt_len"] = torch.tensor([float(sess.prompt_length)])
        ref[s + "_tokens"] = torch.tensor([float(f.token) for f in frames])
        ref[s + "_latents"] = torch.stack(lats).reshape(-1)
        ref[s + "_audio"] = torch.from_numpy(np.concatenate([f.audio for f in frames]))
        print(s, "prompt", sess.prompt_length, "tokens", [f.token for f in frames])
    save_file({k: v.float().contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))


if __name__ == "__main__":
    main()
