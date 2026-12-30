# Tiny voice-isolator fixture: the release's network (inworld-voice-isolation)
# at toy size with random weights, saved as the release saves its checkpoints
# (safetensors, the architecture JSON in the metadata's "config").
#
# usage: python -I ref_voice_isolator_tiny.py OUT_DIR
#
# Writes OUT_DIR/denoiser.safetensors and OUT_DIR/ref.safetensors: the input
# clip, the first window's STFT, band tokens, every block's output and the
# decoder's raw output, and enhance()'s voice (windows with crossfades) at
# the foreground and both policies; and the package's kaiser_best
# resampling of a random signal, 16 to 48 kHz and on to 44.1 kHz.
import json
import math
import os
import sys

import torch
from safetensors.torch import save_file
from inworld.voice_isolation import audio as audio_lib
from inworld.voice_isolation import model as modeling

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
arch = {
    "width": 16, "num_heads": 2, "block_types": ["transformer", "mamba", "transformer"],
    "n_fft": 64, "hop_length": 16, "sample_rate": 48000,
    "band_plan": [[1500, 6000], [3000, 24000]], "correction_bound": 0.5,
    "chunk_seconds": 0.02, "overlap_seconds": 0.005, "exclusive_self_attention": True,
    "exclusive_axes": "time", "mamba_state": 4, "mamba_conv": 4, "mamba_expand": 2,
    "causal": False, "voice_policy_knob": True, "offline_passes": None,
}
cfg = modeling.VoiceIsolatorConfig.from_dict({k: v for k, v in arch.items() if v is not None})
net = modeling.VoiceIsolatorNetwork(cfg).float().eval()
g = torch.Generator().manual_seed(1)
state = {}
with torch.no_grad():
    for k, p in net.named_parameters():
        if p.ndim == 1 and ("norm" in k or k.endswith(".0.weight")) and k.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
        elif k.endswith("A_log"):
            p.copy_(torch.log(torch.rand(p.shape, generator=g) * 4 + 0.5))
        elif p.ndim == 1:
            p.copy_(0.1 * torch.randn(p.shape, generator=g))
        else:
            p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(max(1, p[0].numel())))
        state[k] = p.detach().clone().contiguous()
save_file(state, os.path.join(out, "denoiser.safetensors"), metadata={"config": json.dumps(arch)})
print("tensors", len(state), "params", sum(v.numel() for v in state.values()))

n = 1500
t = torch.arange(n) / 48000
x = (0.5 * torch.sin(2 * math.pi * 440 * t) * torch.sin(2 * math.pi * 3 * t) + 0.2 * torch.randn(n, generator=g)).float()
ref = {"input": x}
for policy in ("foreground", "both"):
    net.set_policy(policy)
    with torch.inference_mode():
        chunk = int(cfg.chunk_seconds * cfg.sample_rate)
        spec = net.stft(x[None, :chunk])
        if policy == "foreground":
            ref["stft_re"], ref["stft_im"] = spec.real[0].contiguous(), spec.imag[0].contiguous()
        feats = net.encode(spec)
        ref[policy + ".encode"] = feats[0].clone()
        for i, block in enumerate(net.blocks):
            feats = block(feats, False)
            ref[f"{policy}.block{i}"] = feats[0].clone()
        ref[policy + ".raw"] = net.denoise_decoder(feats)[0].contiguous()
        ref[policy + ".voice"] = net.enhance(x).contiguous()
        print(policy, "windows of", chunk, "voice rms", float(ref[policy + ".voice"].pow(2).mean().sqrt()))
# the package's kaiser_best resampling: 16 to 48 kHz, then 48 to 44.1 kHz
r16 = torch.randn(400, generator=g).float()
ref["resample16"], ref["resample48"] = r16, audio_lib.resample(r16, 16000, 48000).float()
ref["resample44"] = audio_lib.resample(ref["resample48"], 48000, 44100).float()
save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
print("TINY DONE")
