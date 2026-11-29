#!/usr/bin/env python3
"""Flow UniPC references for diffusion/unipc_test.go: diffusers'
UniPCMultistepScheduler as Wan's *-Diffusers repos configure it (flow
sigmas, flow_prediction, predict_x0), and the Wan repo's own
FlowUniPCMultistepScheduler (wan/utils/fm_solvers_unipc.py, path given),
driven by a toy model v = (x - d) + c(t) * x * x with c(t) = f32(0.3 t / 1000).

    python scripts/verify/ref_unipc.py <fm_solvers_unipc.py> <out.json>
"""
import importlib.util, json, sys

import torch
from diffusers import UniPCMultistepScheduler

wan_path, out_json = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("fm_solvers_unipc", wan_path)
wan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wan)

torch.manual_seed(3)
x0 = torch.randn(2, 32)
d = 0.5 * torch.randn(2, 32)
r = lambda t: [round(v, 8) for v in t.flatten().tolist()]


def run(s, n, **kw):
    s.set_timesteps(n, **kw)
    x, traj = x0.clone(), []
    for t in s.timesteps:
        c = torch.tensor(0.3 * int(t) / 1000, dtype=torch.float32)
        v = (x - d) + c * x * x
        x = s.step(v, t, x, return_dict=False)[0]
        traj.append(r(x))
    return {"sigmas": s.sigmas.tolist(), "timesteps": s.timesteps.tolist(), "traj": traj}


def diffusers_sched(shift, order=2, solver="bh2", disable=()):
    return UniPCMultistepScheduler(num_train_timesteps=1000, prediction_type="flow_prediction", use_flow_sigmas=True,
                                   flow_shift=shift, solver_order=order, solver_type=solver, predict_x0=True,
                                   lower_order_final=True, disable_corrector=list(disable), final_sigmas_type="zero")


cases = {
    "diffusers_s3_n10": dict(cfg=dict(shift=3.0, order=2, solver="bh2", disable=[], wan=False, n=10),
                             **run(diffusers_sched(3.0), 10)),
    "diffusers_s5_n50": dict(cfg=dict(shift=5.0, order=2, solver="bh2", disable=[], wan=False, n=50),
                             **run(diffusers_sched(5.0), 50)),
    "diffusers_o3_n12": dict(cfg=dict(shift=3.0, order=3, solver="bh2", disable=[0, 1], wan=False, n=12),
                             **run(diffusers_sched(3.0, 3, "bh2", [0, 1]), 12)),
    "wan_s5_n20": dict(cfg=dict(shift=5.0, order=2, solver="bh2", disable=[], wan=True, n=20),
                       **run(wan.FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1,
                                                             use_dynamic_shifting=False), 20, shift=5.0)),
}
# The two schedules differ (linspace(1, 1/T) vs linspace(0.999, 0)): report by how much.
a = run(diffusers_sched(5.0), 20)
print("diffusers vs Wan sigmas, 20 steps, shift 5: max diff",
      max(abs(p - q) for p, q in zip(a["sigmas"], cases["wan_s5_n20"]["sigmas"])))
print("final sample: max diff", max(abs(p - q) for p, q in zip(a["traj"][-1], cases["wan_s5_n20"]["traj"][-1])))
for k, v in cases.items():
    print(k, v["timesteps"][:4], "final max |x|", max(abs(q) for q in v["traj"][-1]))
json.dump({"x0": r(x0), "d": r(d), "cases": cases}, open(out_json, "w"))
