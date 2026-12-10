"""Reference output of a pytorch/examples fast_neural_style saved model
(candy.pth, mosaic.pth, rain_princess.pth, udnie.pth: torch 0.4 legacy
files, from the zip in fast_neural_style/download_saved_models.py).

Usage: python -I scripts/verify/ref_fns_saved_model.py <model.pth> <transformer_net.py> <out.safetensors>

transformer_net.py is fast_neural_style/neural_style/transformer_net.py of
pytorch/examples. The model loads as neural_style.py stylize() loads it
(the deprecated in*.running_mean / running_var keys dropped) and runs on a
seeded 1x3x40x56 content in 0..255. Saves content and output; the Go side
is TestStyleNetSavedModel (LIGHT_FNS_MODEL, LIGHT_FNS_REF).
"""
import importlib.util
import re
import sys

import torch
from safetensors.torch import save_file


def main():
    model, net_py, out = sys.argv[1:4]
    spec = importlib.util.spec_from_file_location("transformer_net", net_py)
    tn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tn)
    sd = torch.load(model, weights_only=False)
    for k in list(sd.keys()):
        if re.search(r"in\d+\.running_(mean|var)$", k):
            del sd[k]
    net = tn.TransformerNet().eval()
    net.load_state_dict(sd)
    gen = torch.Generator().manual_seed(0)
    content = torch.rand(1, 3, 40, 56, generator=gen) * 255
    with torch.no_grad():
        y = net(content)
    save_file({"content": content, "output": y.contiguous()}, out)
    print("output range", y.min().item(), y.max().item())


if __name__ == "__main__":
    main()
