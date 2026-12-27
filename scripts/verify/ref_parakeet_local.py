#!/usr/bin/env python3
"""Tiny-weight reference for NeMo's local attention (models/conformer_local_test.go):
NeMo's own ConformerEncoder (nemo.collections.asr.modules), the
FastConformer of Parakeet scaled down, with seeded random weights, F32 on
the CPU.

    python -I scripts/verify/ref_parakeet_local.py <out_dir>

The encoder runs once with its full relative-position attention
(self_attention_model "rel_pos"), then for each context w after
change_attention_model("rel_pos_local_attn", [w, w]), NeMo's recipe for
long audio (Parakeet's card uses [256, 256]): on the 51 encoder frames
w = 4, 7 and 16 (blocks of 2w frames, the last one short) and 64 (wider
than the audio: equal to full attention). The weights are checked to survive the
change. Writes to <out_dir>:

  model.safetensors  the encoder in transformers' Parakeet names (what
                     Light's loader reads): subsampling.conv.N / .out,
                     layers.N.self_attn.{q,k,v,o}_proj, relative_k_proj,
                     bias_u / bias_v, conv.norm (BatchNorm) ...
  ref.safetensors    mel (16 bins x 403 frames), enc_full and enc_local_<w>
                     (frames x 32)
  ref.json           the config, the frame counts, the contexts, versions
"""
import json
import os
import sys

import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(0)

F, D, H, L, FRAMES = 16, 32, 4, 2, 403
CFG = dict(feat_in=F, n_layers=L, d_model=D, n_heads=H, feat_out=-1, subsampling="dw_striding",
           subsampling_factor=8, subsampling_conv_channels=8, ff_expansion_factor=2, self_attention_model="rel_pos",
           pos_emb_max_len=5000, conv_kernel_size=9, conv_norm_type="batch_norm", xscaling=True, untie_biases=True,
           dropout=0.0, dropout_pre_encoder=0.0, dropout_emb=0.0, dropout_att=0.0)
# Through from_config_dict, as a model builds it (change_attention_model reads
# the stored config).
enc = ConformerEncoder.from_config_dict(OmegaConf.create({"_target_": "nemo.collections.asr.modules.ConformerEncoder",
                                                          **CFG}))
with torch.no_grad():
    for name, p in enc.named_parameters():
        if "norm" in name and name.endswith(".weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif "pos_bias" in name:
            p.normal_(0, 0.3)
        elif p.dim() == 1:
            p.normal_(0, 0.1)
        else:
            p.normal_(0, 0.6 / p[0].numel() ** 0.5)
    for name, b in enc.named_buffers():
        if name.endswith("running_mean"):
            b.normal_(0, 0.2)
        elif name.endswith("running_var"):
            b.uniform_(0.5, 1.5)
enc.eval()

mel = torch.randn(1, F, FRAMES)
length = torch.tensor([FRAMES])
ref, runs = {"mel": mel[0].contiguous()}, {}


def run(tag):
    with torch.no_grad():
        out, n = enc(audio_signal=mel, length=length)
    ref[tag] = out[0, :, : int(n[0])].T.contiguous()
    return int(n[0])


T = run("enc_full")
sd0 = {k: v.clone() for k, v in enc.state_dict().items()}
CONTEXTS = [4, 7, 16, 64]
for w in CONTEXTS:
    enc.change_attention_model(self_attention_model="rel_pos_local_attn", att_context_size=[w, w])
    enc.eval()
    sd = enc.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in sd0.items() if k in sd), "weights changed"
    missing = [k for k in sd0 if k not in sd]
    assert not missing, missing[:4]
    run(f"enc_local_{w}")
    d = (ref[f"enc_local_{w}"] - ref["enc_full"]).norm() / ref["enc_full"].norm()
    print(f"w {w}: {type(enc.layers[0].self_attn).__name__}, relative difference to full attention {d:.3g}")
assert (ref["enc_local_64"] - ref["enc_full"]).abs().max() < 1e-4


def hf_name(k):
    k = k.replace("pre_encode.conv.", "subsampling.conv.").replace("pre_encode.out.", "subsampling.out.")
    for a, b in (("linear_q.", "q_proj."), ("linear_k.", "k_proj."), ("linear_v.", "v_proj."),
                 ("linear_out.", "o_proj."), ("linear_pos.", "relative_k_proj."), ("pos_bias_u", "bias_u"),
                 ("pos_bias_v", "bias_v"), ("conv.batch_norm.", "conv.norm.")):
        k = k.replace(a, b)
    return k


weights = {}
for k, v in sd0.items():
    if k.endswith("num_batches_tracked") or k.startswith("pos_enc."):
        continue
    weights[hf_name(k)] = v.float().contiguous()
save_file(weights, os.path.join(out_dir, "model.safetensors"))
save_file(ref, os.path.join(out_dir, "ref.safetensors"))
import nemo  # noqa: E402

json.dump({"config": CFG, "frames": FRAMES, "encoder_frames": T, "contexts": CONTEXTS, "nemo": nemo.__version__,
           "torch": torch.__version__, "weights": sorted(weights)},
          open(os.path.join(out_dir, "ref.json"), "w"), indent=1)
print("encoder frames", T, "wrote", out_dir)
