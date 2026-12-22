"""Tiny-weight reference for Light's ACE Music DiT.

Builds a small random DiT checkpoint in the release's layout (two causal
Qwen3.5 text towers, the 24-layer bidirectional backbone with refiner
buffers on layers 18-23, FlowText2Music's projections and embeddings),
then records, with the ACE Music V1 Flash code's own classes (Apache-2.0):
both encoders' outputs for given token ids, one network forward, and a
whole window sampled with the midpoint solver, as a continuation of a
reference with a redo blend.

The release requires refiner buffers of shape (16, 2048); a tiny model has
narrower queries, so that one check is relaxed here. As in the release, the
backbone's query width (heads x head dim, and the DeltaNet key width) equals
its hidden size: the refiner adds to the mixer output.

Usage: python -I ref_ace_music_dit.py <ace-music-code-dir> <out-dir>
"""

import json
import os
import sys
from pathlib import Path

os.environ["ACEMUSIC_COMPILE"] = "0"

import numpy as np
import torch
from safetensors.torch import save_file

code, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(code))
from transformers import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen  # noqa: E402

from acemusic.backend.pytorch import dit_tower  # noqa: E402
from acemusic.backend.pytorch.dit_model import FlowText2Music  # noqa: E402
from acemusic.backend.pytorch.dit_sampling import flow_sample  # noqa: E402
from acemusic.solver import evaluations  # noqa: E402
from acemusic.backend.pytorch.dit_noise import seeded_noise  # noqa: E402


def lenient_refiner(layers, state, bidirectional):
    """dit_tower._load_refiner_buffers without the release's fixed (16, 2048) shape."""
    names = ("refiner_key", "refiner_value", "refiner_scale")
    if not any(key.rsplit(".", 1)[-1] in names for key in state):
        return False
    for index in range(18, 24):
        for name in names:
            layers[index].register_buffer(name, state[f"layers.{index}.{name}"])
    return True


dit_tower._load_refiner_buffers = lenient_refiner
torch.manual_seed(0)

TOWER = {
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 24,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "linear_num_value_heads": 2,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
}
TEXT = {
    "attn_output_gate": True,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 24,
    "intermediate_size": 40,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_value_head_dim": 16,
    "max_position_embeddings": 4096,
    "model_type": "qwen3_5_text",
    "num_attention_heads": 2,
    "num_hidden_layers": 4,
    "num_key_value_heads": 1,
    "rms_norm_eps": 1e-06,
    "tie_word_embeddings": True,
    "vocab_size": 512,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    },
}
MUSIC_VOCAB, MUSIC_WIDTH, TIME_ROWS, SILENCE_ROWS = 64, 16, 8, 40
H, W = TOWER["hidden_size"], TEXT["hidden_size"]


def rand(*shape, scale=1.0):
    return torch.randn(*shape) * scale


def tower_state(spec, prefix, refiner):
    """Random Qwen3.5 decoder layers with every parameter perturbed."""
    config = Qwen3_5TextConfig.from_dict(dict(spec))
    state = {}
    for index in range(config.num_hidden_layers):
        layer = qwen.Qwen3_5DecoderLayer(config, index)
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.norm = qwen.Qwen3_5RMSNormGated(layer.linear_attn.head_v_dim, eps=config.rms_norm_eps)
        for name, value in layer.state_dict().items():
            if name.endswith("norm.weight") and "linear_attn" not in name:
                value = rand(*value.shape, scale=0.1)  # zero-centred: 1 + w
            elif name.endswith("linear_attn.norm.weight"):
                value = 1 + rand(*value.shape, scale=0.1)
            elif name.endswith("A_log"):
                value = rand(*value.shape, scale=0.5)
            elif name.endswith("dt_bias"):
                value = rand(*value.shape, scale=0.5)
            else:
                value = rand(*value.shape, scale=0.5 / max(1, value.shape[-1]) ** 0.5)
            state[f"{prefix}layers.{index}.{name}"] = value.float().contiguous()
        if refiner and index >= 18:
            width = (
                config.num_attention_heads * config.head_dim
                if hasattr(layer, "self_attn")
                else config.linear_num_key_heads * config.linear_key_head_dim
            )
            state[f"{prefix}layers.{index}.refiner_key"] = rand(16, width)
            state[f"{prefix}layers.{index}.refiner_value"] = rand(16, width, scale=0.5)
            state[f"{prefix}layers.{index}.refiner_scale"] = torch.tensor(0.5 + 0.1 * index)
    return state


state = {}
state.update(tower_state(TOWER, "model.transformer.", True))
state["model.final_norm.weight"] = rand(H, scale=0.1)
for name in ("prompt_encoder", "lyrics_encoder"):
    state.update(tower_state(TEXT, f"{name}.transformer.", False))
    state[f"{name}.norm.weight"] = rand(W, scale=0.1)
    state[f"{name}.embed_tokens.weight"] = rand(TEXT["vocab_size"], W)
state["prompt_null_emb"] = rand(1, W)
state["lyrics_null_emb"] = rand(1, W)
state["silence_latents"] = rand(1, SILENCE_ROWS, 128)


def linear(name, out_features, in_features, bias=True):
    state[f"model.{name}.weight"] = rand(out_features, in_features, scale=1 / in_features**0.5)
    if bias:
        state[f"model.{name}.bias"] = rand(out_features, scale=0.1)


linear("target_proj", H, 128)
linear("src_proj", H, 128)
state["model.proj_in.weight"] = rand(H, 4 * H, 1, scale=1 / (4 * H) ** 0.5)
state["model.proj_in.bias"] = rand(H, scale=0.1)
state["model.proj_out.weight"] = rand(H, H, 1, scale=1 / H**0.5)
state["model.proj_out.bias"] = rand(H, scale=0.1)
linear("prompt_proj", H, W)
linear("lyric_proj", H, W)
linear("flow_head", 128, H)
linear("t_embed.mlp.0", H, 256)
linear("t_embed.mlp.2", H, H)
state["model.embeddings.mask_embed.weight"] = rand(2, H)
state["model.embeddings.time_embed.weight"] = rand(TIME_ROWS, H)
state["model.embeddings.ace_music_token_embed.weight"] = rand(MUSIC_VOCAB, MUSIC_WIDTH)
state["model.embeddings.ace_music_token_proj.weight"] = rand(H, MUSIC_WIDTH, scale=1 / MUSIC_WIDTH**0.5)
state["model.vocal_ref_encoder.null_token"] = rand(1, 1, H)

dit = out / "dit"
dit.mkdir(parents=True, exist_ok=True)
save_file({k: v.contiguous() for k, v in state.items()}, str(dit / "weights.safetensors"))
config = {"patch_size": 1, "tower": TOWER, "text_tower": TEXT, "sampler": {"shift": 1.0, "num_steps": 50, "cfg_scale": 1.0}}
(dit / "config.json").write_text(json.dumps(config, indent=1))

# The release's classes, loaded as AceMusicFlashDiT.__init__ does on the CPU.
device = torch.device("cpu")
kernels = dit_tower.load_kernels(device)
tensors = dict(state)


def load_tower(prefix, norm, spec, bidirectional):
    sub = {k.removeprefix(prefix): tensors.pop(k) for k in tuple(tensors) if k.startswith(prefix)}
    return dit_tower.Tower(spec, sub, tensors.pop(norm), device, bidirectional=bidirectional, kernels=kernels)


encoders = {}
for name, prefix in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
    tower = load_tower(f"{prefix}.transformer.", f"{prefix}.norm.weight", TEXT, False)
    encoders[name] = (torch.nn.Embedding.from_pretrained(tensors.pop(f"{prefix}.embed_tokens.weight")), tower)
backbone = load_tower("model.transformer.", "model.final_norm.weight", TOWER, True)
for key in ("prompt_null_emb", "lyrics_null_emb"):
    tensors.pop(key)
silence = tensors.pop("silence_latents")[0]
mstate = {k.removeprefix("model."): v for k, v in tensors.items()}
model = FlowText2Music(H, W, mstate)
model.load_state_dict(mstate, strict=True, assign=True)
model.transformer = backbone
model = model.eval().requires_grad_(False)

gen = torch.Generator().manual_seed(7)
prompt_ids = torch.randint(0, TEXT["vocab_size"], (1, 7), generator=gen)
lyric_ids = torch.randint(0, TEXT["vocab_size"], (1, 11), generator=gen)
frames, ref_rows, redo, steps, sampler = 30, 10, 4, 3, "midpoint"
music = torch.randint(0, MUSIC_VOCAB, (frames,), generator=gen)
noise = torch.randn(frames, 128, generator=gen)
reference = torch.randn(ref_rows, 128, generator=gen)

with torch.inference_mode():
    hidden = []
    for name, ids in (("prompt", prompt_ids), ("lyric", lyric_ids)):
        embed, tower = encoders[name]
        tokens = embed(ids)
        hidden.append(tower(tokens, tower.positions(ids.shape[1], tokens.dtype)))
    prompt, lyric = hidden

    # AceMusicFlashDiT.generate for one streaming window, with the given noise.
    padded = frames
    source = silence.repeat(-(-padded // len(silence)), 1)[:padded]
    codes = music
    mask = torch.arange(padded) < frames
    chunk_mask = mask.long()
    locked = len(reference) - redo
    window = model.prepare_window(source, chunk_mask, codes, prompt, lyric)
    forward_t = 0.7
    forward_in = torch.randn(frames, 128, generator=gen)
    forward_out = model(forward_in, source, chunk_mask, codes, torch.tensor([forward_t]), prompt, lyric, prepared=window)
    calls = []

    def velocity(x0, eps, raw_t):
        state = (1 - raw_t) * x0 + raw_t * eps
        if locked:
            state[:locked] = (1 - raw_t) * reference[:locked] + raw_t * noise[:locked]
        value = torch.where(mask[:, None], state, source)
        calls.append(raw_t)
        return model(value, source, chunk_mask, codes, torch.tensor([raw_t]), prompt, lyric, prepared=window).float()

    initial = torch.cat((noise, source[frames:]))
    result = flow_sample(sampler, velocity, initial, evaluations(sampler, steps), 1.0)[:frames]
    result[:locked] = reference[:locked]
    blend = torch.linspace(0, 1, redo)[:, None]
    result[locked:ref_rows] = torch.lerp(reference[locked:], result[locked:ref_rows], blend)

arrays = {
    "prompt_ids": prompt_ids[0].int(),
    "lyric_ids": lyric_ids[0].int(),
    "prompt_h": prompt[0],
    "lyric_h": lyric[0],
    "music": music.int(),
    "noise": noise,
    "reference": reference,
    "forward_in": forward_in,
    "forward_out": forward_out.float(),
    "result": result,
}
for name, value in arrays.items():
    np.save(out / f"{name}.npy", value.contiguous().numpy())
(out / "case.json").write_text(
    json.dumps({"frames": frames, "redo": redo, "steps": steps, "sampler": sampler, "forward_t": forward_t, "calls": calls})
)
print("calls", len(calls), "result rms", float(result.pow(2).mean().sqrt()), "forward rms", float(forward_out.pow(2).mean().sqrt()))

# Full-song mode (generate with full_context=True): an odd length gets one
# silence row and the last music token repeats over it; seeded noise.
full = out.parent / "ace-music-full"
full.mkdir(parents=True, exist_ok=True)
f_frames, f_steps, f_seed = 31, 2, 2**40 + 7
f_music = torch.randint(0, MUSIC_VOCAB, (f_frames,), generator=gen)
with torch.inference_mode():
    padded = f_frames + f_frames % 2
    source = silence.repeat(-(-padded // len(silence)), 1)[:padded]
    codes = torch.cat((f_music, f_music[-1:].expand(padded - f_frames)))
    f_noise = seeded_noise(f_frames, f_seed)[:f_frames]
    mask = torch.arange(padded) < f_frames
    chunk_mask = mask.long()
    window = model.prepare_window(source, chunk_mask, codes, prompt, lyric)

    def f_velocity(x0, eps, raw_t):
        state = (1 - raw_t) * x0 + raw_t * eps
        value = torch.where(mask[:, None], state, source)
        return model(value, source, chunk_mask, codes, torch.tensor([raw_t]), prompt, lyric, prepared=window).float()

    initial = torch.cat((f_noise, source[f_frames:]))
    f_result = flow_sample("midpoint", f_velocity, initial, evaluations("midpoint", f_steps), 1.0)[:f_frames]
np.save(full / "music.npy", f_music.int().numpy())
np.save(full / "result.npy", f_result.contiguous().numpy())
(full / "case.json").write_text(json.dumps({"frames": f_frames, "steps": f_steps, "seed": f_seed, "sampler": "midpoint"}))
print("full-song rms", float(f_result.pow(2).mean().sqrt()))
