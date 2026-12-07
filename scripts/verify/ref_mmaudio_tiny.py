#!/usr/bin/env python3
"""Tiny random MMAudioVAE + MMAudioVocoder (diffusers 0.42) for
models/mmaudio_test.go: latents → mel (decoder) → waveform (vocoder), F32
on the CPU. The VAE is saved in the released (0.40) checkpoint layout: with
the mel front end, the encoder and a spare vocoder copy.
    python scripts/verify/ref_mmaudio_tiny.py
"""
import json, os
import torch
from safetensors.torch import save_file
from diffusers import MMAudioVAE, MMAudioVocoder

out = os.path.join(os.path.dirname(__file__), "..", "..", "models", "testdata", "mmaudio-tiny")
torch.manual_seed(0)
vae = MMAudioVAE(mel_bins=8, latent_channels=4, hidden_channels=8, channel_multipliers=(1, 2, 4), layers_per_block=1,
                 n_fft=32, hop_length=8).float().eval()
voc = MMAudioVocoder(num_mels=8, upsample_initial_channel=16, upsample_rates=(4, 2), upsample_kernel_sizes=(8, 4),
                     resblock_kernel_sizes=(3, 5), resblock_dilation_sizes=((1, 3), (1, 2))).float().eval()
with torch.no_grad():
    for m in (vae, voc):
        for n, p in m.named_parameters():
            p.copy_(torch.randn_like(p) * (0.1 if "alpha" in n or "beta" in n else 0.3))
    voc.conv_post.weight.mul_(0.01)
    vae.vae.data_mean.copy_(torch.randn_like(vae.vae.data_mean))
    vae.vae.data_std.copy_(torch.rand_like(vae.vae.data_std) + 0.5)
os.makedirs(os.path.join(out, "audio_vae"), exist_ok=True)
sd = {k: v.contiguous() for k, v in vae.state_dict().items()}
sd.update({"vocoder." + k: v.contiguous() for k, v in voc.state_dict().items()})
save_file(sd, os.path.join(out, "audio_vae", "diffusion_pytorch_model.safetensors"))
json.dump({"_class_name": "MMAudioVAE", "downsample_factor": 16, "mode": "44k", "sample_rate": 44100,
           "scaling_factor": 0.417}, open(os.path.join(out, "audio_vae", "config.json"), "w"))
voc.save_pretrained(os.path.join(out, "vocoder"), safe_serialization=True)
z = torch.randn(1, 4, 6)
with torch.no_grad():
    mel = vae.decode(z).sample
    wav = voc(mel).sample
save_file({"z": z, "mel": mel.contiguous(), "wav": wav.contiguous()}, os.path.join(out, "ref.safetensors"))
print(tuple(mel.shape), tuple(wav.shape))
