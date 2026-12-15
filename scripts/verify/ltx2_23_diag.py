"""LTX_REF_DIAG=1 for ref_ltx2_23_real.py (mode "one"): after the reference
run, the same transformer calls again, to tell a Light bug from the BF16
reference's own noise in the teacher pass of diffusion/ltx2_23_real_test.go.

  capture(pipe)   before the run: keeps every transformer call's kwargs
  run(...)        after c.save: writes <out_dir>/ref_diag.safetensors and
                  ref.json's "diag"

ref_diag.safetensors:
  rerun_v, rerun_a        step LTX_DIAG_STEP's call again at BF16: the
                          reference's run-to-run noise (should be 0)
  blk<i>_v, blk<i>_a      that BF16 call's video / audio hidden states after
                          block i (LTX_DIAG_BLOCKS, default
                          0,1,2,3,5,7,11,15,23,31,39,47)
  vf32_<g>, avf32_<g>     every step's call (g from 0) with F32 activations
                          as Light computes them: the BF16 weights kept, each
                          linear's input rounded to BF16 and the product
                          accumulated in F32 (no TF32), every other
                          parameter (tables, norms) and all activations F32,
                          from the scheduler's F32 latents (pre<2g>, pre<2g+1>)
  blkf32_<i>_v, blkf32_<i>_a  the F32-activation pass's block outputs at
                          LTX_DIAG_STEP
  f32_step<i>, f32_audio_step<i>, f32_video, f32_wav  the F32-activation
                          free run: the pipeline run again (same seed, so
                          the same draws), its transformer as above and fed
                          the scheduler's F32 latents, all the steps, the
                          VAE and vocoder as in the reference run; keyed as
                          ref.safetensors' step<i> / audio_step<i> / video
                          / wav (free_run)
  x32_step<i>, x32_audio_step<i>, x32_video, x32_wav  the same free run
                          with exact F32 linears (their inputs not rounded
                          to BF16: the BF16 weights widened, F32 product),
                          Light's LIGHT_LTX2_F32_ACT=exact; LTX_DIAG_EXACT=0
                          skips it. Without the BF16 rounding of the
                          linears' inputs on either side, the two
                          implementations differ by F32 summation order
                          only, so a free run that still parts there is
                          a code difference, not precision

The velocities are the transformer outputs as F32 (the pipeline's x0 round
trip without guidance changes them by F32 rounding only).
"""
import json, os, types

import torch
import torch.nn.functional as F
from safetensors.torch import save_file


def capture(pipe):
    """Records every transformer call's kwargs (the tensors themselves:
    the pipeline makes new ones each step)."""
    calls = []

    def pre(module, args, kwargs):
        calls.append(dict(kwargs))

    h = pipe.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    return calls, h


def _blocks_env(n):
    raw = os.environ.get("LTX_DIAG_BLOCKS", "0,1,2,3,5,7,11,15,23,31,39,47")
    return sorted({int(s) for s in raw.split(",") if s.strip() and 0 <= int(s) < n})


def _hook_blocks(tr, want, out, prefix):
    hs = []
    for i in want:
        def f(m, a, o, i=i):
            out[f"{prefix}{i}_v"] = o[0].detach().float().cpu().contiguous()
            out[f"{prefix}{i}_a"] = o[1].detach().float().cpu().contiguous()
        hs.append(tr.transformer_blocks[i].register_forward_hook(f))
    return hs


def _call(tr, kw, dt, pre=None):
    kw = dict(kw)
    if pre is not None:  # the scheduler's F32 latents (Light's input), not the BF16 cast the pipeline passed
        dev = kw["hidden_states"].device
        kw["hidden_states"], kw["audio_hidden_states"] = pre[0].to(dev), pre[1].to(dev)
    for k in ("hidden_states", "audio_hidden_states", "encoder_hidden_states", "audio_encoder_hidden_states"):
        kw[k] = kw[k].to(dt)
    kw["return_dict"] = False
    with torch.no_grad():
        v, a = tr(**kw)
    return v.detach().float().cpu().contiguous(), a.detach().float().cpu().contiguous()


# _ROUND_LINEAR_INPUTS: the F32-activation linears round their input to BF16
# (Light's Mixed16 GEMM); False for the exact free run (x32_*).
_ROUND_LINEAR_INPUTS = True


def _f32_linear(self, x):
    b = None if self.bias is None else self.bias.float()
    if _ROUND_LINEAR_INPUTS:
        x = x.to(torch.bfloat16)
    return F.linear(x.float(), self.weight.float(), b)


def _to_f32_activations(tr):
    """Linears keep their BF16 weights (widened per call); every other
    parameter and buffer becomes F32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for m in tr.modules():
        if isinstance(m, torch.nn.Linear):
            m.forward = types.MethodType(_f32_linear, m)
            continue
        for name, p in list(m.named_parameters(recurse=False)):
            p.data = p.data.float()
        for name, b in list(m.named_buffers(recurse=False)):
            if b.is_floating_point():
                setattr(m, name, b.float())


def free_run(pipe, run_pipe, out, prefix="f32_"):
    """The F32-activation free run (the transformer already converted by
    _to_f32_activations). run_pipe() calls the pipeline as the reference
    run did, with a fresh generator of the same seed, and returns (video,
    wav) as ref.safetensors keeps them. The pipeline casts the latents to
    the prompt's BF16 before each transformer call; a pre-hook hands the
    transformer the scheduler's F32 latents instead (from prepare_latents /
    prepare_audio_latents, then every step's output), as _call does."""
    state, xs = {}, {"v": [], "a": []}
    orig_pl, orig_pa = pipe.prepare_latents, pipe.prepare_audio_latents

    def keep(kind, f):
        def g(*a, **k):
            x = f(*a, **k)
            state[kind] = x
            return x
        return g

    cls = type(pipe.scheduler)
    orig_step = cls.step

    def step(this, model_output, timestep, sample, *a, **k):
        r = orig_step(this, model_output, timestep, sample, *a, **k)
        x = r[0] if isinstance(r, (tuple, list)) else r.prev_sample
        if sample.shape == state["v"].shape:
            kind = "v"
        elif sample.shape == state["a"].shape:
            kind = "a"
        else:  # another pipeline's step on the same scheduler class (LTX-2.5's diffusion decoder)
            return r
        state[kind] = x
        xs[kind].append(x.detach().float().cpu().contiguous())
        return r

    def pre(module, args, kwargs):
        kw = dict(kwargs)
        assert kw["hidden_states"].shape == state["v"].shape and kw["audio_hidden_states"].shape == state["a"].shape
        kw["hidden_states"], kw["audio_hidden_states"] = state["v"].float(), state["a"].float()
        for k in ("encoder_hidden_states", "audio_encoder_hidden_states"):
            kw[k] = kw[k].float()
        return args, kw

    pipe.prepare_latents, pipe.prepare_audio_latents = keep("v", orig_pl), keep("a", orig_pa)
    cls.step = step
    h = pipe.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        with torch.no_grad():
            video, wav = run_pipe()
    finally:
        h.remove()
        cls.step = orig_step
        pipe.prepare_latents, pipe.prepare_audio_latents = orig_pl, orig_pa
    assert state["v"].shape != state["a"].shape, "video and audio latents of one shape: the step split cannot tell them apart"
    for i, x in enumerate(xs["v"]):
        out[f"{prefix}step{i}"] = x
    for i, x in enumerate(xs["a"]):
        out[f"{prefix}audio_step{i}"] = x
    out[f"{prefix}video"], out[f"{prefix}wav"] = video.contiguous(), wav.contiguous()
    return len(xs["v"])


def run(pipe, calls, hook, out_dir, pres, run_pipe=None):
    """pres: the recorder's scheduler samples, video then audio per step;
    run_pipe: the reference run again (free_run), None to skip it."""
    hook.remove()
    tr = pipe.transformer
    n = len(tr.transformer_blocks)
    want = _blocks_env(n)
    step = int(os.environ.get("LTX_DIAG_STEP", "3")) - 1
    if not 0 <= step < len(calls):
        step = 0
    out = {}
    meta = dict(step=step + 1, blocks=want, calls=len(calls))
    try:
        hs = _hook_blocks(tr, want, out, "blk")
        out["rerun_v"], out["rerun_a"] = _call(tr, calls[step], torch.bfloat16)
        for h in hs:
            h.remove()
        _to_f32_activations(tr)
        for g, kw in enumerate(calls):
            hs = _hook_blocks(tr, want, out, "blkf32_") if g == step else []
            pre = (pres[2 * g], pres[2 * g + 1]) if len(pres) >= 2 * g + 2 else None
            out[f"vf32_{g}"], out[f"avf32_{g}"] = _call(tr, kw, torch.float32, pre)
            for h in hs:
                h.remove()
            print(f"diag: F32-activation call {g + 1}/{len(calls)}", flush=True)
    except Exception as e:  # the main reference stays
        meta["error"] = repr(e)
        print("LTX_REF_DIAG:", repr(e), flush=True)
    if run_pipe is not None and "error" not in meta:
        try:
            meta["free_run_steps"] = free_run(pipe, run_pipe, out)
            print(f"diag: F32-activation free run, {meta['free_run_steps']} steps", flush=True)
        except Exception as e:  # the per-step tensors stay
            meta["free_run_error"] = repr(e)
            print("LTX_REF_DIAG free run:", repr(e), flush=True)
    if run_pipe is not None and "free_run_steps" in meta and os.environ.get("LTX_DIAG_EXACT", "1") != "0":
        global _ROUND_LINEAR_INPUTS
        _ROUND_LINEAR_INPUTS = False
        try:
            meta["exact_free_run_steps"] = free_run(pipe, run_pipe, out, "x32_")
            print(f"diag: exact-F32 free run, {meta['exact_free_run_steps']} steps", flush=True)
        except Exception as e:
            meta["exact_free_run_error"] = repr(e)
            print("LTX_REF_DIAG exact free run:", repr(e), flush=True)
        finally:
            _ROUND_LINEAR_INPUTS = True
    if out:
        save_file(out, os.path.join(out_dir, "ref_diag.safetensors"))
    p = os.path.join(out_dir, "ref.json")
    j = json.load(open(p))
    j["diag"] = dict(meta, keys=len(out))
    json.dump(j, open(p, "w"), indent=1)
    print("diag:", json.dumps(meta), len(out), "tensors")
