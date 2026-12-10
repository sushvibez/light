"""Tiny-weight references for multi-style transfer (ROADMAP 1.4 #4).

Usage: python -I ref_realtime_style.py <light models/testdata> <refs>

<refs> holds the reference code as in each repository:
  pytorch-multiple-style-transfer/transformer_net.py
      (kewellcjj/pytorch-multiple-style-transfer, BSD-3: pytorch/examples'
      fast-neural-style TransformerNet with conditional instance norm)
  pytorch-AdaIN/net.py, pytorch-AdaIN/function.py
      (naoto0804/pytorch-AdaIN, MIT)

Conditional instance norm, under <testdata>/cin-tiny/: the repository's own
TransformerNet layers (ConvLayer, ResidualBlock, UpsampleConvLayer,
batch_InstanceNorm2d) and forward with 8 / 12 / 16 channels instead of
32 / 64 / 128 and 3 styles, random weights. Saves
  model.pth   the state dict (in1.inns.<style>.weight, ...)
  single.pth  style 1 alone in pytorch/examples' layout (in1.weight, ...)
  ref.safetensors  the content (0..255), the output for style 1, and the
              output for a 0.7 / 0.3 blend of styles 0 and 2 (the blend
              mixes each norm's gamma and beta, Dumoulin et al.)

AdaIN, under <testdata>/adain-tiny/: net.py's vgg (first 31 layers, up to
relu4_1) and decoder with their layer order, kernel sizes, reflection pads,
ceil-mode pools and nearest upsampling, but 4 / 6 / 8 / 12 channels instead
of 64 / 128 / 256 / 512; random weights. style_transfer as in test.py
(function.adaptive_instance_normalization, alpha, interpolation weights).
Saves vgg.pth, decoder.pth (the released file names: vgg_normalised.pth,
decoder.pth) and ref.safetensors: content (odd size, to exercise the ceil
pools), two styles of other sizes, the relu4_1 features, the output for
style a at alpha 0.8, and for a 0.3 / 0.7 blend of a and b at alpha 1.
"""
import importlib.util
import os
import sys

import torch
import torch.nn as nn
from safetensors.torch import save_file


def load(path, name):
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cin(out_root, refs, gen):
    tn = load(os.path.join(refs, "pytorch-multiple-style-transfer", "transformer_net.py"), "transformer_net")
    S = 3
    c1, c2, c3 = 8, 12, 16
    net = tn.TransformerNet.__new__(tn.TransformerNet)
    nn.Module.__init__(net)
    net.conv1 = tn.ConvLayer(3, c1, kernel_size=9, stride=1)
    net.in1 = tn.batch_InstanceNorm2d(S, c1)
    net.conv2 = tn.ConvLayer(c1, c2, kernel_size=3, stride=2)
    net.in2 = tn.batch_InstanceNorm2d(S, c2)
    net.conv3 = tn.ConvLayer(c2, c3, kernel_size=3, stride=2)
    net.in3 = tn.batch_InstanceNorm2d(S, c3)
    for i in range(1, 6):
        setattr(net, f"res{i}", tn.ResidualBlock(c3))
    net.deconv1 = tn.UpsampleConvLayer(c3, c2, kernel_size=3, stride=1, upsample=2)
    net.in4 = tn.batch_InstanceNorm2d(S, c2)
    net.deconv2 = tn.UpsampleConvLayer(c2, c1, kernel_size=3, stride=1, upsample=2)
    net.in5 = tn.batch_InstanceNorm2d(S, c1)
    net.deconv3 = tn.ConvLayer(c1, 3, kernel_size=9, stride=1)
    net.relu = nn.ReLU()
    net.eval()
    with torch.no_grad():
        for n, p in net.named_parameters():
            if ".in" in n or n.startswith("in"):
                base = 1.0 if n.endswith("weight") else 0.0
                p.copy_(base + torch.randn(p.shape, generator=gen) * 0.4)
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.15)
    out = os.path.join(out_root, "cin-tiny")
    os.makedirs(out, exist_ok=True)
    sd = net.state_dict()
    torch.save(sd, os.path.join(out, "model.pth"))
    single = {}
    for k, v in sd.items():
        parts = k.split(".")
        if len(parts) == 4 and parts[1] == "inns":
            if parts[2] == "1":
                single[f"{parts[0]}.{parts[3]}"] = v
        else:
            single[k] = v
    torch.save(single, os.path.join(out, "single.pth"))

    content = torch.rand(1, 3, 20, 28, generator=gen) * 255
    with torch.no_grad():
        y1 = net(content, style_id=[1])
        # Blend: style 0's norms replaced by 0.7 * style 0 + 0.3 * style 2.
        for k in ("in1", "in2", "in3", "in4", "in5"):
            inns = getattr(net, k).inns
            for attr in ("weight", "bias"):
                mixed = 0.7 * getattr(inns[0], attr) + 0.3 * getattr(inns[2], attr)
                getattr(inns[0], attr).copy_(mixed)
        ymix = net(content, style_id=[0])
    save_file({"content": content, "style1": y1, "mix02": ymix}, os.path.join(out, "ref.safetensors"))
    print("cin:", tuple(y1.shape), float(y1.abs().max()))


def tiny_seq(seq, ch):
    layers = []
    for m in seq:
        if isinstance(m, nn.Conv2d):
            layers.append(nn.Conv2d(ch[m.in_channels], ch[m.out_channels], m.kernel_size))
        elif isinstance(m, nn.ReflectionPad2d):
            layers.append(nn.ReflectionPad2d(m.padding))
        elif isinstance(m, nn.ReLU):
            layers.append(nn.ReLU())
        elif isinstance(m, nn.MaxPool2d):
            layers.append(nn.MaxPool2d(m.kernel_size, m.stride, m.padding, ceil_mode=m.ceil_mode))
        elif isinstance(m, nn.Upsample):
            layers.append(nn.Upsample(scale_factor=m.scale_factor, mode=m.mode))
        else:
            raise ValueError(m)
    return nn.Sequential(*layers)


def adain(out_root, refs, gen):
    net = load(os.path.join(refs, "pytorch-AdaIN", "net.py"), "net")
    fn = load(os.path.join(refs, "pytorch-AdaIN", "function.py"), "function")
    ch = {3: 3, 64: 4, 128: 6, 256: 8, 512: 12}
    vgg = tiny_seq(list(net.vgg.children())[:31], ch).eval()
    decoder = tiny_seq(list(net.decoder.children()), ch).eval()
    with torch.no_grad():
        for m in (vgg, decoder):
            for n, p in m.named_parameters():
                fan = p[0].numel() if p.dim() > 1 else 1
                p.copy_(torch.randn(p.shape, generator=gen) * (1.5 / fan) ** 0.5 if p.dim() > 1
                        else torch.randn(p.shape, generator=gen) * 0.1)
    out = os.path.join(out_root, "adain-tiny")
    os.makedirs(out, exist_ok=True)
    torch.save(vgg.state_dict(), os.path.join(out, "vgg.pth"))
    torch.save(decoder.state_dict(), os.path.join(out, "decoder.pth"))

    content = torch.rand(1, 3, 30, 22, generator=gen)
    style_a = torch.rand(1, 3, 18, 26, generator=gen)
    style_b = torch.rand(1, 3, 24, 16, generator=gen)

    def style_transfer(content, style, alpha=1.0, interpolation_weights=None):
        # test.py's style_transfer (styles of one size there; here each
        # style's features are taken separately, which is the same per
        # style statistic).
        content_f = vgg(content)
        if interpolation_weights:
            feat = 0
            for s, w in zip(style, interpolation_weights):
                feat = feat + w * fn.adaptive_instance_normalization(content_f, vgg(s))
        else:
            feat = fn.adaptive_instance_normalization(content_f, vgg(style))
        feat = feat * alpha + content_f * (1 - alpha)
        return decoder(feat)

    with torch.no_grad():
        feat = vgg(content)
        out_a = style_transfer(content, style_a, alpha=0.8)
        out_mix = style_transfer(content, [style_a, style_b], interpolation_weights=[0.3, 0.7])
    save_file({"content": content, "style_a": style_a, "style_b": style_b, "content_feat": feat,
               "out_a": out_a, "out_mix": out_mix}, os.path.join(out, "ref.safetensors"))
    print("adain:", tuple(feat.shape), tuple(out_a.shape), float(out_a.abs().max()))


def main():
    out_root, refs = sys.argv[1], sys.argv[2]
    gen = torch.Generator().manual_seed(4321)
    cin(out_root, refs, gen)
    adain(out_root, refs, gen)


if __name__ == "__main__":
    main()
