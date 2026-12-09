"""Tiny-weight reference for NeDO, the Neural Deformable Optimizer (zhojyu/nedo).

Usage: python -I ref_nedo.py <light testdata dir> <nedo checkout>
       python -I ref_nedo.py <out dir> <nedo checkout> --real <checkpoint.pt>

NeDO steps cloth by minimising the incremental potential (inertia, membrane
stretching, bending, gravity, body contact and friction) with a learned graph
optimizer: every solver iteration feeds the energy gradient (with the last
gradient and update) to LearnedOptimizer, which returns a per-vertex update.

This script builds NeDO's own LearnedOptimizer (random small config, or a
released checkpoint with --real), NeDO's own cloth rest geometry
(ModelBuilder._build_geometry) and History, and runs a short rollout on a tiny
grid at F32 on the CPU. NeDO computes the energy gradient and the solver's
prediction in Warp CUDA kernels (nedo/energy/kernels.py vertex_gradient and
elasticity_gradient, nedo/solver/solver.py _predict_step); they are
transcribed here line by line in torch, and the elastic part is checked
against autograd of the transcribed energy values. Self-collision (the hash
grid detector and DAT) is off, as in Solver with dat false and
cloth_contact_stiffness 0; body contact is against planes, the per-vertex
ContactPlanes NeDO's body query produces.

Saves to <testdata>/nedo-tiny/: model.safetensors (state dict, config in the
metadata), cases.json and <case>.safetensors per case. With --real it writes
real.json and real.safetensors to <out dir> instead (the checkpoint is
NeDO's checkpoints/2026-12-05.pt, 0.5 MB).
"""
import importlib.util
import json
import math
import os
import sys
import types

import torch
from safetensors.torch import save_file


def load_nedo(root):
    pkg = os.path.join(root, "nedo")
    # The package __init__ files import warp (CUDA kernels); load only the
    # pure-torch modules, with empty parent packages.
    for name, path in (("nedo", pkg), ("nedo.collision", os.path.join(pkg, "collision")),
                       ("nedo.nn", os.path.join(pkg, "nn"))):
        m = types.ModuleType(name)
        m.__path__ = [path]
        sys.modules[name] = m
    if "scipy" not in sys.modules:
        try:
            import scipy  # noqa: F401
        except ImportError:
            # topology.py imports scipy.sparse for the contact filters,
            # which this script does not use.
            sp = types.ModuleType("scipy")
            sp.sparse = types.ModuleType("scipy.sparse")
            sys.modules["scipy"], sys.modules["scipy.sparse"] = sp, sp.sparse
    mods = {}
    for name, rel in (("nedo.config", "config.py"), ("nedo.state", "state.py"),
                      ("nedo.collision.topology", "collision/topology.py"),
                      ("nedo.model", "model.py"), ("nedo.nn.network", "nn/network.py")):
        spec = importlib.util.spec_from_file_location(name, os.path.join(pkg, rel))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        mods[name.split(".")[-1]] = m
    return mods


# --- Warp kernels transcribed (nedo/energy/kernels.py, contact.py) -----------

def stretching_grad(x, faces, dm, area, mu, bulk, slope):
    i, j, k = faces.T
    a, b = x[j] - x[i], x[k] - x[i]
    d00, d10, d01, d11 = dm[:, 0, 0, None], dm[:, 1, 0, None], dm[:, 0, 1, None], dm[:, 1, 1, None]
    f0, f1 = a * d00 + b * d10, a * d01 + b * d11
    cross = torch.cross(f0, f1, dim=-1)
    det = (cross * cross).sum(-1)
    ratio = det.clamp_min(1e-20).sqrt()
    deriv = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
    deriv = torch.where(det < 1e-20, torch.full_like(deriv, slope), deriv)[:, None]
    ar = area[:, None]
    p0 = ar * (mu * f0 + 2.0 * deriv * torch.cross(f1, cross, dim=-1))
    p1 = ar * (mu * f1 + 2.0 * deriv * torch.cross(cross, f0, dim=-1))
    g1, g2 = p0 * d00 + p1 * d01, p0 * d10 + p1 * d11
    out = torch.zeros_like(x)
    out.index_add_(0, i, -g1 - g2)
    out.index_add_(0, j, g1)
    out.index_add_(0, k, g2)
    return out


def stretching_value(x, faces, dm, area, mu, bulk, slope):
    i, j, k = faces.T
    a, b = x[j] - x[i], x[k] - x[i]
    d00, d10, d01, d11 = dm[:, 0, 0, None], dm[:, 1, 0, None], dm[:, 0, 1, None], dm[:, 1, 1, None]
    f0, f1 = a * d00 + b * d10, a * d01 + b * d11
    cross = torch.cross(f0, f1, dim=-1)
    det = (cross * cross).sum(-1)
    ratio = det.clamp_min(1e-20).sqrt()
    inv = (f0 * f0).sum(-1) + (f1 * f1).sum(-1)
    dens = 0.5 * mu * (inv - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) ** 2
    dens = dens + torch.where(det < 1e-20, slope * (det - 1e-20), torch.zeros_like(det))
    return (area * dens).sum()


def _nderiv(n, length, g):
    return (g - n * (n * g).sum(-1, keepdim=True)) / length


def bending_terms(x, hinges, weight):
    x0, x1, x2, x3 = (x[hinges[:, c]] for c in range(4))
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = torch.cross(a, b, dim=-1), torch.cross(c, d, dim=-1), x3 - x2
    al, bl, el = first.norm(dim=-1, keepdim=True), second.norm(dim=-1, keepdim=True), edge.norm(dim=-1, keepdim=True)
    ok = (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6)
    n1, n2, t = first / al, second / bl, edge / el
    cr = torch.cross(n1, n2, dim=-1)
    cos, sin = (n1 * n2).sum(-1, keepdim=True), (t * cr).sum(-1, keepdim=True)
    angle = torch.atan2(sin, cos)
    w = weight[:, None]
    value = torch.where(ok, 0.5 * w * angle * angle, torch.zeros_like(angle)).sum()
    scale = w * angle / (cos * cos + sin * sin)
    dc, ds = -sin * scale, cos * scale
    g1 = _nderiv(n1, al, dc * n2 + ds * torch.cross(n2, t, dim=-1))
    g2 = _nderiv(n2, bl, dc * n1 + ds * torch.cross(t, n1, dim=-1))
    ge = _nderiv(t, el, ds * cr)
    ga, gb = torch.cross(b, g1, dim=-1), torch.cross(g1, a, dim=-1)
    gc, gd = torch.cross(d, g2, dim=-1), torch.cross(g2, c, dim=-1)
    gs = (-ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge)
    out = torch.zeros_like(x)
    for corner, g in enumerate(gs):
        out.index_add_(0, hinges[:, corner], torch.where(ok, g, torch.zeros_like(g)))
    return value, out


def friction_grad(relative, normal, load, eps):
    tangent = relative - (relative * normal).sum(-1, keepdim=True) * normal
    dist = tangent.norm(dim=-1, keepdim=True)
    ratio = (dist / eps).clamp_max(1.0)
    deriv = torch.where(dist < eps, load * ratio * (2.0 - ratio), load)
    g = torch.where(dist > 0, deriv * tangent / torch.where(dist > 0, dist, torch.ones_like(dist)),
                    torch.zeros_like(tangent))
    return g - (g * normal).sum(-1, keepdim=True) * normal


def vertex_grad(x, inertial, current, mass, phys, mat, planes):
    dt = phys["dt"]
    total = mass[:, None] * (x - inertial) / (dt * dt)
    total[:, 1] += phys["gravity"] * mass
    if planes is not None:
        points, disp, normals = planes
        r, k = phys["body_contact_radius"], phys["body_contact_stiffness"]
        eps = phys["friction_eps"] * dt
        for s in range(points.shape[1]):
            n = normals[:, s]
            gap = ((x - points[:, s]) * n).sum(-1, keepdim=True)
            pen = (r - gap).clamp_min(0.0)
            load = k * (pen / r) * pen
            active = load > 0
            total = total + torch.where(active, -load * n, torch.zeros_like(n))
            rel = x - current - disp[:, s]
            total = total + torch.where(active, friction_grad(rel, n, mat["friction"] * load, eps), torch.zeros_like(n))
    return total


def coefficients(mat):
    bulk = mat["tri_ka"] + mat["tri_ke"]
    slope = (bulk * (1e-10 - 1) - mat["tri_ke"]) / 2e-10
    return mat["tri_ke"], bulk, slope


def energy_gradient(model, x, inertial, current, phys, mat, planes):
    mu, bulk, slope = coefficients(mat)
    g = vertex_grad(x, inertial, current, model["mass"], phys, mat, planes)
    g = g + stretching_grad(x, model["faces"], model["dm"], model["area"], mu, bulk, slope)
    return g + bending_terms(x, model["hinges"], model["bend_w"])[1]


def check_elastic_autograd(model, x, mat):
    mu, bulk, slope = coefficients(mat)
    x64 = x.double().requires_grad_(True)
    m64 = {k: (v.double() if v.is_floating_point() else v) for k, v in model.items()}
    e = stretching_value(x64, m64["faces"], m64["dm"], m64["area"], mu, bulk, slope)
    e = e + bending_terms(x64, m64["hinges"], m64["bend_w"])[0]
    (auto,) = torch.autograd.grad(e, x64)
    ours = stretching_grad(x64.detach(), m64["faces"], m64["dm"], m64["area"], mu, bulk, slope)
    ours = ours + bending_terms(x64.detach(), m64["hinges"], m64["bend_w"])[1]
    err = (auto - ours).abs().max().item() / max(auto.abs().max().item(), 1e-30)
    print(f"  elastic gradient vs autograd: relative max diff {err:.2e}")
    assert err < 1e-8, err


# --- scene and solver (nedo/solver/solver.py without DAT) ---------------------

def grid(nx, nz, spacing):
    xs = torch.arange(nx, dtype=torch.float32) * spacing
    zs = torch.arange(nz, dtype=torch.float32) * spacing
    X, Z = torch.meshgrid(xs, zs, indexing="ij")
    rest = torch.stack((X, torch.zeros_like(X), Z), -1).reshape(-1, 3)
    a = torch.arange(nx * nz).reshape(nx, nz)[:-1, :-1].reshape(-1)
    b = a + nz
    tri = torch.stack((torch.stack((a, b + 1, b), 1), torch.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    return rest, tri


def build_model(mods, rest, faces, pinned, mat):
    builder = mods["model"].ModelBuilder(rest, faces, pinned=pinned)
    geometry, vertex_area, hinge_length = builder._build_geometry()
    return {
        "faces": geometry["faces"], "edges": geometry["edges"], "hinges": geometry["bending_indices"],
        "dm": geometry["dm_inverse"], "area": geometry["face_area"], "pinned": geometry["pinned"],
        "mass": vertex_area * mat["density"], "bend_w": mat["edge_ke"] * hinge_length,
    }


def plane_contacts(x, planes):
    # Closest point of each plane, no motion, the plane's normal (S shapes).
    pts, nrm = [], []
    for p in planes:
        p0 = torch.tensor(p["point"], dtype=torch.float32)
        n = torch.tensor(p["normal"], dtype=torch.float32)
        n = n / n.norm()
        pts.append(x - ((x - p0) * n).sum(-1, keepdim=True) * n)
        nrm.append(n.expand_as(x))
    points = torch.stack(pts, 1)
    return points, torch.zeros_like(points), torch.stack(nrm, 1).contiguous()


def predict(x, v, pv, phys, mode):
    dt = phys["dt"]
    damping = math.exp(-phys.get("damping_rate", 0.0) * dt) if phys.get("damping_rate", 0.0) else 1.0
    gstep = phys["gravity"] * dt * dt
    inertial = x + (dt * damping) * v
    if mode == "inertial" or gstep == 0.0:
        return inertial, inertial.clone()
    target = inertial.clone()
    if mode == "gravity":
        target[:, 1] = inertial[:, 1] - gstep
    else:
        dy = ((pv[:, 1] - v[:, 1]) * dt).clamp(0.0, gstep)
        target[:, 1] = inertial[:, 1] - dy
    return inertial, target


def rollout(mods, net, model, case, x0, v0, pin_targets, record):
    History, MeshGraph = mods["state"].History, mods["network"].MeshGraph
    phys, mat = case["physics"], case["material"]
    V = len(x0)
    loops = torch.arange(V).expand(2, -1)
    edges = torch.cat((model["edges"].T, model["edges"].T.flip(0), loops), dim=1)
    graph = MeshGraph.build(edges, V)
    pins = model["pinned"].nonzero().flatten()
    x, v, pv, hist = x0.clone(), v0.clone(), None, None
    out = {"positions": [], "velocity": [], "log_scale": []}
    for step in range(case["steps"]):
        planes = plane_contacts(x, case["planes"]) if case["planes"] else None
        if pv is None:
            pv = v.clone()
        inertial, target = predict(x, v, pv, phys, case["initialization"])
        if len(pins):
            inertial[pins] = pin_targets[step]
            target[pins] = pin_targets[step]
        cand = target.clone()
        if hist is None:
            hist = net.initial_history(x[None])
        for it in range(case["iterations"]):
            g = energy_gradient(model, cand, inertial, x, phys, mat, planes)
            update, h = net(gradient=g[None], history=hist, pinned=model["pinned"], graph=graph)
            prop = cand + update[0]
            if len(pins):
                prop[pins] = pin_targets[step]
            if step == 0 and it == 0 and record is not None:
                feats, _ = mods["network"].node_features(gradient=g[None], history=hist, pinned=model["pinned"])
                record.update(inertial0=inertial, target0=target, gradient0=g, features0=feats[0],
                              update0=update[0], log_scale0=h.log_scale.reshape(3))
                if planes is not None:
                    record.update(plane_points0=planes[0], plane_normals0=planes[2])
            hist = History(h.last_gradient, (prop - cand)[None], h.log_scale)
            cand = prop
        pv, v, x = v, (cand - x) / phys["dt"], cand
        out["positions"].append(x.clone())
        out["velocity"].append(v.clone())
        out["log_scale"].append(hist.log_scale.reshape(3).clone())
    return {k: torch.stack(t) for k, t in out.items()}


def randomise(net, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif name.startswith("direction_head.2"):
                p.copy_(0.4 * torch.randn_like(p))
            elif name.startswith("scale_head.2"):
                p.copy_(0.05 * torch.randn_like(p))
        # Keep the step-size controller a little below 0 (the released init has
        # it at 0) so a short rollout neither stalls nor blows up.
        net.scale_head[2].bias.copy_(0.97 + 0.05 * torch.randn(3))


TINY_MATERIAL = {"density": 0.2, "tri_ke": 10.0, "tri_ka": 20.0, "edge_ke": 1e-3, "friction": 0.6}
PHYSICS = {"dt": 1 / 300, "gravity": 9.81, "body_contact_radius": 0.002,
           "body_contact_stiffness": 1000.0, "friction_eps": 0.01}


def make_cases():
    return {
        # A sheet hanging from two moving corners, falling under gravity.
        "pinned": {"grid": [6, 5, 0.02], "lift": 0.3, "pins": "corners", "pin_motion": [0.002, 0.0, 0.0],
                   "velocity": [0.0, -0.1, 0.0], "planes": [], "initialization": "adaptive",
                   "steps": 4, "iterations": 6, "material": TINY_MATERIAL, "physics": PHYSICS},
        # A sheet sliding on the ground into a wall: contact and friction.
        "contact": {"grid": [5, 5, 0.02], "lift": 0.0012, "pins": "none", "pin_motion": [0.0, 0.0, 0.0],
                    "velocity": [-0.5, -0.2, 0.1], "initialization": "gravity",
                    "planes": [{"point": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0]},
                               {"point": [0.001, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}],
                    "steps": 3, "iterations": 6, "material": dict(TINY_MATERIAL, friction=0.4),
                    "physics": dict(PHYSICS, body_contact_stiffness=3000.0)},
    }


def setup(case, seed):
    nx, nz, sp = case["grid"]
    rest, faces = grid(nx, nz, sp)
    V = len(rest)
    torch.manual_seed(seed)
    pinned = torch.zeros(V, dtype=torch.bool)
    if case["pins"] == "corners":
        pinned[0] = pinned[(nx - 1) * nz] = True
    x0 = rest + torch.tensor([0.0, case["lift"], 0.0]) + 3e-4 * torch.randn(V, 3)
    v0 = torch.tensor(case["velocity"]).expand(V, 3) + 0.02 * torch.randn(V, 3)
    pins = pinned.nonzero().flatten()
    motion = torch.tensor(case["pin_motion"])
    targets = torch.stack([x0[pins] + (s + 1) * motion for s in range(case["steps"])]) if len(pins) else \
        torch.zeros(case["steps"], 0, 3)
    return rest, faces, pinned, x0, v0.contiguous(), targets


def save_case(path, model, rest, faces, x0, v0, targets, record, out):
    t = {"rest": rest, "faces": faces.to(torch.int32), "pinned": model["pinned"].to(torch.int32),
         "positions0": x0, "velocity0": v0, "pin_targets": targets,
         "mass": model["mass"], "dm_inverse": model["dm"], "face_area": model["area"],
         "hinges": model["hinges"].to(torch.int32), "bending_weight": model["bend_w"],
         "edges": model["edges"].to(torch.int32)}
    t.update(record)
    t.update(out)
    # Empty tensors (no pins) are left out.
    save_file({k: v.contiguous().float() if v.is_floating_point() else v.contiguous()
               for k, v in t.items() if v.numel()}, path)


def main():
    out_dir, root = sys.argv[1], sys.argv[2]
    real = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--real" else None
    torch.set_num_threads(1)
    mods = load_nedo(root)
    Net = mods["network"].LearnedOptimizer
    if real:
        ckpt = torch.load(real, map_location="cpu", weights_only=True)
        net = Net(**ckpt["config"]["network"]).float().eval()
        net.load_state_dict(ckpt["network"])
        # NeDO's config.yaml material and physics on a 12 x 12 sheet with two
        # pinned corners over the ground, 30 iterations per step.
        case = {"grid": [12, 12, 0.03], "lift": 0.0015, "pins": "corners", "pin_motion": [0.0, 0.0, 0.0],
                "velocity": [0.0, 0.0, 0.0], "initialization": "adaptive",
                "planes": [{"point": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0]}],
                "steps": 8, "iterations": 30, "material": TINY_MATERIAL, "physics": PHYSICS}
        cases = {"real": case}
        os.makedirs(out_dir, exist_ok=True)
        dest = out_dir
    else:
        torch.manual_seed(0)
        net = Net(width=32, depth=2, initial_scale=1e-3).float().eval()
        randomise(net, 0)
        cases = make_cases()
        dest = os.path.join(out_dir, "nedo-tiny")
        os.makedirs(dest, exist_ok=True)
        cfg = json.dumps({"network": {"width": 32, "depth": 2, "initial_scale": 1e-3}})
        save_file({k: v.contiguous() for k, v in net.state_dict().items()},
                  os.path.join(dest, "model.safetensors"), metadata={"config": cfg})
    for i, (name, case) in enumerate(cases.items()):
        rest, faces, pinned, x0, v0, targets = setup(case, 10 + i)
        model = build_model(mods, rest, faces, pinned, case["material"])
        check_elastic_autograd(model, x0 + 2e-3 * torch.randn_like(x0), case["material"])
        record = {}
        with torch.no_grad():
            out = rollout(mods, net, model, case, x0, v0, targets, record)
        moved = (out["positions"][-1] - x0).abs().max().item()
        print(f"{name}: V={len(rest)} F={len(faces)} hinges={len(model['hinges'])} "
              f"moved {moved:.4g}, log_scale {out['log_scale'][-1].tolist()}")
        save_case(os.path.join(dest, name + ".safetensors"), model, rest, faces, x0, v0, targets, record, out)
    with open(os.path.join(dest, "real.json" if real else "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)


if __name__ == "__main__":
    main()
