"""Real-weight check of the real-time upscalers and style networks: each
repository's own code (F32, CPU) vs the light CLI's output PNG, uint8.

usage: python -I scripts/verify/ref_realtime_real.py <refs code dir> <weights dir> <light binary> <img dir> <out dir> <device ...>

<refs code dir> as for ref_realtime_sr.py / ref_realtime_style.py. <weights dir>:
fsrcnn_x2/x3/x4.pth and espcn_x3.pth (the Dropbox links in yjn870's READMEs,
?dl=1), realesr-animevideov3.pth and realesr-general-x4v3.pth (Real-ESRGAN
release v0.2.5.0), kewellcjj.model (kewellcjj/pytorch-multiple-style-transfer),
decoder.pth and vgg_normalised.pth (pytorch-AdaIN release v0.0.0), optionally
saved_models/*.pth (pytorch/examples' saved_models.zip); missing ones are
skipped. <img dir>: lr.png (upscaler input), tile.png (content), fox256.png
(AdaIN style). <device ...>: light -device values, e.g. gpu cpu.

Prints one line per case: CHECK <name> <device> max=<abs> mean=<abs> p999=<abs> PASS|FAIL
(pass: mean <= 0.5 and 99.9th percentile <= 3 grey levels).
"""
import os, subprocess, sys, types, importlib.util, glob

import numpy as np
import torch
from PIL import Image

refs, wdir, light, idir, out = sys.argv[1:6]
devs = sys.argv[6:] or ["gpu"]
os.makedirs(out, exist_ok=True)
torch.set_grad_enabled(False)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def compare(name, ref, args):
    ref = np.asarray(ref, dtype=np.uint8)
    Image.fromarray(ref).save(os.path.join(out, name + ".ref.png"))
    for d in devs:
        o = os.path.join(out, f"{name}.{d}.png")
        cmd = [light] + args[:1] + ["-device", d] + args[1:] + [o]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            print(f"CHECK {name} {d} FAIL light exit {r.returncode}: {r.stderr.strip()[-400:]}", flush=True)
            continue
        got = np.asarray(Image.open(o).convert("RGB"), dtype=np.uint8)
        if got.shape != ref.shape:
            print(f"CHECK {name} {d} FAIL shape {got.shape} vs {ref.shape}", flush=True)
            continue
        diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
        p999 = float(np.percentile(diff, 99.9))
        ok = diff.mean() <= 0.5 and p999 <= 3
        print(f"CHECK {name} {d} max={diff.max()} mean={diff.mean():.4f} p999={p999:.0f} {'PASS' if ok else 'FAIL'}"
              f"  ({r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''})", flush=True)


def run(name, fn):
    try:
        fn()
    except Exception as e:  # one failing case does not stop the others
        import traceback
        traceback.print_exc()
        print(f"CHECK {name} - FAIL reference error {type(e).__name__}: {e}", flush=True)


lr_path = os.path.join(idir, "lr.png")
tile_path = os.path.join(idir, "tile.png")
style_path = os.path.join(idir, "fox256.png")
lr = Image.open(lr_path).convert("RGB")
W = lambda f: os.path.join(wdir, f)

# --- FSRCNN / ESPCN: yjn870's test.py image path (Y through the net, CbCr bicubic).
futils = load(os.path.join(refs, "FSRCNN-pytorch", "utils.py"), "fsrcnn_utils")


def yjn(name, net, scale, wfile):
    def f():
        sd = torch.load(W(wfile), map_location="cpu")
        net.load_state_dict(sd)
        net.eval()
        bicubic = lr.resize((lr.width * scale, lr.height * scale), resample=Image.BICUBIC)
        lr_y, _ = futils.preprocess(lr, "cpu")
        _, ycbcr = futils.preprocess(bicubic, "cpu")
        preds = net(lr_y).clamp(0.0, 1.0).mul(255.0).numpy().squeeze(0).squeeze(0)
        o = np.array([preds, ycbcr[..., 1], ycbcr[..., 2]]).transpose([1, 2, 0])
        o = np.clip(futils.convert_ycbcr_to_rgb(o), 0.0, 255.0).astype(np.uint8)
        compare(name, o, ["upscale", "-model", name, "-weights", W(wfile), lr_path])
    run(name, f)


fsr = load(os.path.join(refs, "FSRCNN-pytorch", "models.py"), "fsrcnn_models")
esp = load(os.path.join(refs, "ESPCN-pytorch", "models.py"), "espcn_models")
for s in (2, 3, 4):
    if os.path.exists(W(f"fsrcnn_x{s}.pth")):
        yjn(f"fsrcnn-x{s}", fsr.FSRCNN(scale_factor=s), s, f"fsrcnn_x{s}.pth")
if os.path.exists(W("espcn_x3.pth")):
    yjn("espcn-x3", esp.ESPCN(scale_factor=3), 3, "espcn_x3.pth")

# --- Real-ESRGAN SRVGGNetCompact (inference_realesrgan.py: RGB / 255, clamp, x255, round).
reg = types.ModuleType("basicsr.utils.registry")


class _Reg:
    def register(self):
        return lambda c: c


reg.ARCH_REGISTRY = _Reg()
for n in ("basicsr", "basicsr.utils"):
    sys.modules.setdefault(n, types.ModuleType(n))
sys.modules["basicsr.utils.registry"] = reg
srvgg = load(os.path.join(refs, "Real-ESRGAN", "realesrgan", "archs", "srvgg_arch.py"), "srvgg_arch")


def esr(name, nconv):
    def f():
        ck = torch.load(W(name + ".pth"), map_location="cpu")
        sd = ck.get("params_ema", ck.get("params", ck))
        m = srvgg.SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=nconv, upscale=4, act_type="prelu")
        m.load_state_dict(sd)
        m.eval()
        x = torch.from_numpy(np.asarray(lr, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        y = m(x).clamp(0, 1)[0].permute(1, 2, 0).numpy()
        o = (y * 255.0).round().astype(np.uint8)
        compare(name, o, ["upscale", "-model", name, "-weights", W(name + ".pth"), lr_path])
    run(name, f)


for name, nconv in (("realesr-animevideov3", 16), ("realesr-general-x4v3", 32)):
    if os.path.exists(W(name + ".pth")):
        esr(name, nconv)

# --- Conditional instance norm (kewellcjj TransformerNet; pytorch/examples single-style nets).
tn = load(os.path.join(refs, "pytorch-multiple-style-transfer", "transformer_net.py"), "kew_tn")
tile = Image.open(tile_path).convert("RGB")
content255 = torch.from_numpy(np.asarray(tile, dtype=np.float32)).permute(2, 0, 1)[None]


def cin_out(sd, nstyles, sid):
    m = tn.TransformerNet(nstyles)
    sd = {k: v for k, v in sd.items() if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    m.load_state_dict(sd)
    m.eval()
    y = m(content255, [sid]).clamp(0, 255)[0].permute(1, 2, 0).numpy()
    return y.astype(np.uint8)


def kew():
    sd = torch.load(W("kewellcjj.model"), map_location="cpu")
    n = 1 + max(int(k.split(".")[2]) for k in sd if ".inns." in k)
    print("kewellcjj styles:", n, flush=True)
    compare("cin-kew-s3", cin_out(sd, n, 3), ["stylize", "-model", "cin", "-weights", W("kewellcjj.model"), "-styles", "3", tile_path])
    # A 0.7 / 0.3 blend of styles 2 and 5: each norm's gamma and beta mixed.
    sd2 = dict(sd)
    for k in sd:
        if ".inns.0." in k:
            k2, k5 = k.replace(".inns.0.", ".inns.2."), k.replace(".inns.0.", ".inns.5.")
            sd2[k] = 0.7 * sd[k2] + 0.3 * sd[k5]
    compare("cin-kew-mix", cin_out(sd2, n, 0), ["stylize", "-model", "cin", "-weights", W("kewellcjj.model"), "-styles", "2,5", "-mix", "0.3", tile_path])


if os.path.exists(W("kewellcjj.model")):
    run("cin-kew", kew)


def single(path):
    name = "cin-" + os.path.basename(path).split(".")[0]

    def f():
        sd = torch.load(path, map_location="cpu")
        sd2 = {}
        for k, v in sd.items():
            p = k.split(".")
            if p[0] in ("in1", "in2", "in3", "in4", "in5"):
                k = p[0] + ".inns.0." + ".".join(p[1:])
            sd2[k] = v
        compare(name, cin_out(sd2, 1, 0), ["stylize", "-model", "cin", "-weights", path, "-styles", "0", tile_path])
    run(name, f)


for p in sorted(glob.glob(os.path.join(wdir, "saved_models", "*.pth")))[:2]:
    single(p)

# --- AdaIN (naoto0804/pytorch-AdaIN test.py's style_transfer, save_image's rounding).
if os.path.exists(W("decoder.pth")) and os.path.exists(W("vgg_normalised.pth")):
    def adain():
        sys.path.insert(0, os.path.join(refs, "pytorch-AdaIN"))
        net = load(os.path.join(refs, "pytorch-AdaIN", "net.py"), "net")
        fn = load(os.path.join(refs, "pytorch-AdaIN", "function.py"), "function")
        dec, vgg = net.decoder, net.vgg
        dec.eval(); vgg.eval()
        dec.load_state_dict(torch.load(W("decoder.pth"), map_location="cpu"))
        vgg.load_state_dict(torch.load(W("vgg_normalised.pth"), map_location="cpu"))
        vgg = torch.nn.Sequential(*list(vgg.children())[:31])
        c = torch.from_numpy(np.asarray(tile, dtype=np.float32) / 255).permute(2, 0, 1)[None]
        st = Image.open(style_path).convert("RGB")
        s = torch.from_numpy(np.asarray(st, dtype=np.float32) / 255).permute(2, 0, 1)[None]
        for alpha in (1.0, 0.6):
            cf, sf = vgg(c), vgg(s)
            feat = fn.adaptive_instance_normalization(cf, sf)
            feat = feat * alpha + cf * (1 - alpha)
            y = dec(feat)[0]
            o = y.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()
            compare(f"adain-a{alpha}", o, ["stylize", "-model", "adain", "-vgg", W("vgg_normalised.pth"), "-decoder", W("decoder.pth"),
                                         "-style", style_path, "-alpha", str(alpha), tile_path])
    run("adain", adain)
print("rt done", flush=True)
