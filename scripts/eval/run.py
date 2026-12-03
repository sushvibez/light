"""Compare chat models on speed, memory and answer quality as the context grows.

    go build -o bin/light ./cmd/light
    python -I scripts/eval/run.py --prepare          # download the models and data, print the plan
    python -I scripts/eval/run.py                    # everything, all models of models.json
    python -I scripts/eval/report.py                 # tables and the blind samples, at any time

Other uses: --models qwen3-0.6b; --phases trust,speed; --quick for a smoke
test; --plan for the time and memory estimates alone; --hours 6 to stop
starting work after that long. Adding a model is one entry in models.json (a
Hub id or a folder).

Phases run in this order, each over all models, so a run cut short still
compares them: trust (Light against transformers, hf_ref.py), speed, long
(long-context tasks), general (GSM8K, MMLU, IFEval), samples. long and general
go in rounds over the models. Every answer is stored as it arrives, under
<out>/raw/<model>/; running the same command again continues where it stopped.

All models get the same questions, greedy decoding, batch 1, their own chat
template (rendered here, sent to `light serve` as token ids) and no thinking:
Llama has no such mode, thousands of thinking tokens per question would not
fit the time, and small Qwen models tend to loop when they think greedily.

Light prefills long prompts in chunks (mode "default") or, where
LIGHT_FLASH_PREFILL=1 applies, through its flash-attention kernel ("flash").
The quality phases use flash where the trust check passed it. A context length
that does not fit the GPU is recorded and skipped, as is one past the model's
trained context.
"""
import argparse, os, subprocess, sys, tempfile, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, data, tasks
from common import ServerError, append_jsonl, dur, raw_path, read_json, read_jsonl, write_json

K = 1024
PHASES = ["trust", "speed", "long", "general", "samples"]
SPEED_LENGTHS = [1 * K, 4 * K, 16 * K, 32 * K, 64 * K, 128 * K]
SPEED_TOKENS = 128
TRUST_LONG = [2 * K, 20 * K, 60 * K]  # prompt lengths besides three short ones
ROUNDS = {"long": 5, "general": 4, "samples": 1}


# ---- Trust check -----------------------------------------------------------

def judge(prompt, who, tol):
    """One prompt's verdict for Light mode `who`: (verdict, detail).

    "same": transformers' tokens. "explained": the texts part, but no token
    Light chose lies further below the F32 model's best logit than tol, or
    than 1.5 times what transformers' own answer at this dtype shows (itself
    capped at 1). "wrong" otherwise; "unchecked" when transformers could not
    run the prompt."""
    light, hf = prompt["answers"].get(who), prompt.get("hf")
    if light is None:
        return "unchecked", "Light did not run it"
    if hf and light["ids"] == hf["ids"] and light["finish"] == hf["finish"]:
        return "same", f"{len(hf['ids'])} tokens"
    r = prompt.get("regret", {}).get(who)
    if r is None:
        return "unchecked", prompt.get("error", "no reference")
    floor = max(prompt["regret"].get("hf") or [0.0])
    limit = max(tol, 1.5 * min(floor, 1.0))
    worst = max(r, default=0.0)
    at = next((i for i, (a, b) in enumerate(zip(light["ids"], hf["ids"])) if a != b), min(len(light["ids"]), len(hf["ids"]))) if hf else None
    detail = f"first difference at token {at}; largest gap to the best F32 logit {worst:.3f} (transformers' own {floor:.3f}, limit {limit:.2f})"
    return ("explained" if worst <= limit else "wrong"), detail


def verdict(judged, long_needed):
    """A mode's verdict from its (n_prompt, verdict) pairs: one wrong prompt
    fails it, and a pass needs a checked prompt above 16K tokens (when the
    model's context allows one)."""
    if any(v == "wrong" for _, v in judged):
        return "wrong"
    good = [n for n, v in judged if v in ("same", "explained")]
    return "ok" if good and (not long_needed or max(good) > 16 * K) else "unverified"


def trust_prompts(m, lengths):
    out = [(m.render(tasks.SAMPLES[i]), 64) for i in (0, 3, 7)]
    filler = tasks.Filler(m.count)
    for n in lengths:
        if n + 64 > m.trained:
            continue
        ask = "\n\nDescribe in three sentences what happens in the last part of the text above."
        text = tasks._fit(n - m.overhead, lambda b: "".join(filler.take(1000, b)).strip() + ask, m.count, n - m.overhead - 40)
        out.append((m.render(text), 64))
    return out


def run_trust(run, m):
    path = raw_path(run.out, m.name, "trust.json")
    old = read_json(path)
    if old and old["setup"] == run.setup and old["modes"] and all(v != "unverified" for v in old["modes"].values()):
        return
    run.say(f"trust: {m.name}")
    prompts = [{"ids": ids, "max_tokens": n, "answers": {}} for ids, n in trust_prompts(m, run.trust_lengths)]
    errors = []
    for mode in run.modes(m):
        server = None
        for p in prompts:
            if mode == "flash" and len(p["ids"]) < 1024:
                continue  # below LIGHT_FLASH_PREFILL's threshold: the default path
            try:
                server = server or run.server(m, mode)
                a = server.complete(p["ids"], p["max_tokens"])
                p["answers"][mode] = {"ids": a["ids"], "finish": a["finish"], "text": a["text"]}
            except ServerError as e:
                errors.append(f"{mode}, {len(p['ids'])} tokens: {e.kind}: {str(e)[:300]}")
                run.say(f"  {errors[-1]}")
                if server:
                    server.stop()
                server = None
        if server:
            server.stop()
    res = run.reference("trust", m, {"prompts": prompts}, path + ".ref")
    if res is None:
        errors.append("transformers reference failed, see the log")
        res = {"prompts": [{} for _ in prompts]}
    tol = 0.5 if run.dtype == "bf16" else 0.02
    rows, modes = [], {}
    for mode in run.modes(m):
        judged = []
        for p, r in zip(prompts, res["prompts"]):
            if mode == "flash" and len(p["ids"]) < 1024:
                continue
            v, detail = judge({**p, **r}, mode, tol)
            judged.append((len(p["ids"]), v))
            rows.append({"mode": mode, "n_prompt": len(p["ids"]), "verdict": v, "detail": detail, "light": p["answers"].get(mode, {}).get("text")})
            run.say(f"  {mode}, {len(p['ids'])} prompt tokens: {v} ({detail})")
        modes[mode] = verdict(judged, m.trained > 17 * K and max(run.trust_lengths, default=0) > 16 * K)
        run.say(f"  {m.name}, {mode} prefill: {modes[mode].upper()}")
    write_json(path, {"setup": run.setup, "modes": modes, "rows": rows, "errors": errors})
    if os.path.exists(path + ".ref"):
        os.remove(path + ".ref")


# ---- Speed -----------------------------------------------------------------

def speed_cells(run, m, mode, done):
    book = m.encode(data.book()[:1_200_000])  # the same text for every model, as much as each length takes
    cells = []
    for L in run.speed_lengths:
        cid = f"speed/{mode}/{L}"
        if L <= m.trained and cid not in done and not (mode == "flash" and L <= 1 * K):  # a 1K prompt is under flash's threshold
            cells.append({"id": cid, "length": L, "ids": book[:L - 2 * SPEED_TOKENS], "tokens": SPEED_TOKENS, "reps": 3 if L <= 32 * K else 2})
    return cells


def run_speed(run, m):
    path = raw_path(run.out, m.name, "speed.jsonl")
    done = {r["id"]: r for r in read_jsonl(path) if r["setup"] == run.setup and r.get("kind") in (None, "memory")}
    for mode in run.modes(m) + (["transformers"] if run.hf else []):
        if any(r.get("kind") == "memory" and r["mode"] == mode for r in done.values()):
            continue  # longer ones will not fit either
        cells = speed_cells(run, m, mode, done)
        if not cells or run.late():
            continue
        run.say(f"speed: {m.name}, {mode}, {[c['length'] // K for c in cells]}K")
        if mode == "transformers":
            run.reference("speed", m, {"cells": cells}, path)
            continue
        for c in cells:
            rec = {"id": c["id"], "mode": mode, "length": c["length"], "setup": run.setup, "n_prompt": len(c["ids"]), "reps": []}
            mem, server = common.MemSampler(run.gpu), None
            try:
                server = run.server(m, mode, mem)  # a new one per length: its peak is this length's
                time.sleep(0.3)
                rec["load_mb"] = mem.now
                for rep in range(c["reps"] + 1):  # the first run warms up
                    a = server.complete(c["ids"], c["tokens"], ignore_eos=True)
                    if rep:
                        rec["reps"].append({k: a[k] for k in ("prefill_ms", "first_token_ms", "total_ms")} | {"n": len(a["ids"])})
                time.sleep(0.3)
                rec["peak_mb"] = mem.peak
                rec["eager_decode"] = "decoding eagerly" in server.tail()
            except ServerError as e:
                rec["error"], rec["kind"] = str(e), e.kind
            finally:
                if server:
                    server.stop()
                mem.stop()
            append_jsonl(path, rec)
            if "error" in rec:
                run.say(f"  {c['length'] // K}K: {rec['kind']}: {rec['error'][:200]}")
                if rec["kind"] == "memory":
                    break
            else:
                r = sorted(rec["reps"], key=lambda r: r["prefill_ms"])[len(rec["reps"]) // 2]
                run.say(f"  {c['length'] // K}K: prefill {r['prefill_ms'] / 1e3:.2f} s, decode {(r['n'] - 1) / max(1e-9, r['total_ms'] - r['first_token_ms']) * 1e3:.0f} tok/s, peak {rec['peak_mb'] / K:.1f} GB")


# ---- Time estimates --------------------------------------------------------

OUT_TOKENS = {"gsm8k": 350, "mmlu": 15, "ifeval": 300, "sample": 350, "needle": 8, "needles": 30, "variables": 25, "common_words": 60, "association": 6}


def guess(m, mode, n_prompt, n_out):
    """Seconds one answer takes on an RTX 5090, fitted to its speed phase; the
    run scales it by what it measures. A card with a quarter of the memory
    bandwidth (RTX 5060 Ti) takes about 2.7 times as long on short questions
    and 4 to 4.5 times on long contexts."""
    pairs = m.full_layers * m.cfg["num_attention_heads"] * n_prompt * n_prompt / 2
    return 0.04 + n_prompt / 40000 + pairs * (1.6e-12 if mode == "flash" else 2.4e-11 * max(1, m.head_dim / 128)) + n_out / 390


class Clock:
    """Remaining time: guesses scaled by the measured / guessed ratio of the phase's latest work."""

    def __init__(self):
        self.ratio = {}

    def add(self, key, guessed, took):
        g, t = self.ratio.get(key, (0.0, 0.0))
        self.ratio[key] = (0.98 * g + guessed, 0.98 * t + took)

    def scale(self, key, guessed):
        g, t = self.ratio.get(key) or self.ratio.get((key[0], None)) or (1, 1)
        return guessed * (t / g if g else 1)


# ---- Questions -------------------------------------------------------------

def plan(run, phase, m):
    """(id, task, length, make) of the phase's questions for m in the order they run; make() builds the item."""
    if phase == "long":
        out = []
        for t, L, i in tasks.long_plan(run.lengths, run.long_counts):
            if L <= m.trained:
                out.append((f"long/{t}/{L}/{i}", t, L, lambda t=t, L=L, i=i: tasks.long_item(t, L, i, run.filler(m), m.overhead)))
        # Round by round (questions 0-5 of every task and length, then 6-11, ...), each from short to long.
        per = {L: max(1, -(-run.long_counts(L) // ROUNDS["long"])) for L in run.lengths}
        return sorted(out, key=lambda q: (int(q[0].rsplit("/", 1)[1]) // per[q[2]], q[2]))
    items = tasks.sample_items() if phase == "samples" else tasks.gsm8k_items(run.n_gsm8k) + tasks.mmlu_items(run.n_mmlu) + tasks.ifeval_items()[:run.n_ifeval]
    if phase == "general":  # interleave, so every round holds a share of each set
        by = {}
        for it in items:
            by.setdefault(it["task"], []).append(it)
        items = sorted((it for v in by.values() for it in v), key=lambda it: by_round(it, by))
    return [(it["id"], it["task"], 0, lambda it=it: it) for it in items]


def by_round(it, by):
    v = by[it["task"]]
    v_index = by.setdefault("#" + it["task"], {x["id"]: i for i, x in enumerate(v)})
    return v_index[it["id"]] * ROUNDS["general"] // len(v), list(by).index(it["task"])


class Answers:
    """One model's stored answers of one phase, and what is left to ask."""

    def __init__(self, run, phase, m):
        self.run, self.phase, self.m = run, phase, m
        self.path = raw_path(run.out, m.name, phase + ".jsonl")
        self.plan = plan(run, phase, m)
        recs = [r for r in read_jsonl(self.path) if r["setup"] == run.setup]
        self.done = {r["id"] for r in recs if "error" not in r}
        self.limit = {}  # mode -> shortest context that did not fit
        for r in recs:
            if r.get("kind") == "memory":
                self.no_room(r["mode"], r["length"])
        self.failed = set()  # this run's failures: not retried until the next

    def no_room(self, mode, length):
        self.limit[mode] = min(length, self.limit.get(mode, length))

    def mode(self, length):
        """The prefill mode for a context length, or None when it fits in none."""
        for mode in self.run.quality_modes(self.m):
            if length == 0 or length < self.limit.get(mode, 1 << 60):
                return mode
        return None

    def todo(self):
        return [q for q in self.plan if q[0] not in self.done and q[0] not in self.failed and self.mode(q[2])]

    def left(self):
        s = 0.0
        for _, task, L, _ in self.todo():
            s += self.run.clock.scale((self.phase, L), guess(self.m, self.mode(L), L or 150, OUT_TOKENS[task]))
        return s


def run_questions(run, phase, models, others):
    """A phase over all models, in rounds."""
    sets = []
    for m in models:
        if not run.quality_modes(m):
            run.say(f"{phase}: {m.name} SKIPPED: its trust check failed (--ignore-trust runs it anyway)")
            continue
        sets.append(Answers(run, phase, m))
    n = sum(len(s.plan) for s in sets)
    for rnd in range(ROUNDS[phase]):
        for s in sets:
            quota = [q[0] for q in s.plan[:-(-len(s.plan) * (rnd + 1) // ROUNDS[phase])]]
            want = set(quota)
            server, fails, last = None, 0, 0.0
            while not run.late():
                q = next((q for q in s.todo() if q[0] in want), None)
                if q is None:
                    break
                qid, task, L, make = q
                mode = s.mode(L)
                item = make()
                ids = s.m.render(item["text"])
                rec = {"id": qid, "task": task, "length": L, "mode": mode, "setup": run.setup, "meta": item["meta"], "n_prompt": len(ids), "prompt_sha": common.sha(ids)}
                t0 = time.time()
                try:
                    if len(ids) + item["max_tokens"] > s.m.trained:
                        raise ServerError("error", f"{len(ids)} + {item['max_tokens']} tokens pass the trained context of {s.m.trained}")
                    if server is None or server.mode != mode:
                        if server:
                            server.stop()
                        server = run.server(s.m, mode)
                        t0 = time.time()
                    rec.update(server.complete(ids, item["max_tokens"]))
                    s.done.add(qid)
                    fails = 0
                except ServerError as e:
                    rec.update(error=str(e), kind=e.kind)
                    run.say(f"  {s.m.name} {qid}: {e.kind}: {str(e)[:200]}")
                    if server:
                        server.stop()
                    server = None
                    fails += 1
                    if e.kind == "memory" and L:
                        s.no_room(mode, L)
                        run.say(f"  {s.m.name}: {L // K}K tokens and more do not fit with {mode} prefill")
                    else:
                        s.failed.add(qid)
                append_jsonl(s.path, rec)
                if "error" not in rec:
                    run.clock.add((phase, L), guess(s.m, mode, L or 150, len(rec["ids"])), time.time() - t0)
                if fails >= 5:
                    run.say(f"{phase}: {s.m.name}: five failures in a row, going on with the next model")
                    s.failed |= {q[0] for q in s.todo()}
                if time.time() - last > 60:
                    last = time.time()
                    did = sum(len(x.done) for x in sets)
                    run.say(f"{phase}: {did} of {n} answers ({s.m.name}, round {rnd + 1}); about {dur(sum(x.left() for x in sets) + others)} left in all")
            if server:
                server.stop()


# ---- The run ---------------------------------------------------------------

class Run:
    def __init__(self, a):
        self.out, self.light, self.device, self.dtype = os.path.abspath(a.out), os.path.abspath(a.light), a.device, a.dtype
        self.hf, self.ignore_trust = not a.no_hf, a.ignore_trust
        self.gpu = a.device == "gpu"
        self.logs = os.path.abspath(a.logs)
        self.clock, self._fillers = Clock(), {}
        self.deadline = time.time() + a.hours * 3600 if a.hours else None
        self.lengths, self.speed_lengths, self.trust_lengths = tasks.LENGTHS, SPEED_LENGTHS, TRUST_LONG
        self.long_counts = tasks.long_counts
        self.n_gsm8k, self.n_mmlu, self.n_ifeval = tasks.GSM8K_N, tasks.MMLU_N, None
        if a.quick:
            self.lengths, self.speed_lengths, self.trust_lengths = [4 * K, 16 * K], [1 * K, 4 * K], [2 * K, 17 * K]
            self.long_counts, self.n_gsm8k, self.n_mmlu, self.n_ifeval = (lambda L: 2), 5, 5, 5
        if a.lengths:
            self.lengths = self.speed_lengths = [int(x) * K for x in a.lengths.split(",")]
        self.setup = None

    def identify(self):
        """The setup's fingerprint: answers of another Light build, GPU or dtype are kept apart, not mixed in."""
        if not os.path.exists(self.light) and os.path.exists(self.light + ".exe"):
            self.light += ".exe"
        with open(self.light, "rb") as f:
            binary = common.sha(f.read())
        git = subprocess.run(["git", "-C", common.REPO, "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
        gpu = common.gpu_info() if self.gpu else None
        if self.gpu and gpu is None:
            raise SystemExit("no GPU found by nvidia-smi (--device cpu runs on the CPU)")
        info = {"light": binary, "commit": git, "device": gpu[0] if gpu else "CPU", "gpu_gb": round(gpu[1], 1) if gpu else None, "dtype": self.dtype}
        self.setup = common.sha([info["light"], info["device"], info["dtype"]])
        path = os.path.join(self.out, "raw", "setups.json")
        known = read_json(path) or {}
        if known and self.setup not in known:
            self.say("NOTE: Light's binary, the GPU or the dtype changed since the stored results: everything runs again for this setup")
        known.pop(self.setup, None)
        known[self.setup] = info  # the report takes the last one
        write_json(path, known)
        return info

    def say(self, s):
        print(time.strftime("%H:%M:%S"), s, flush=True)

    def late(self):
        return self.deadline is not None and time.time() > self.deadline

    def modes(self, m):
        return ["default"] + (["flash"] if m.flash and self.gpu and self.dtype == "bf16" else [])

    def quality_modes(self, m):
        """Prefill modes the quality phases may use, best first: flash where the trust check passed it, default unless it failed."""
        t = read_json(raw_path(self.out, m.name, "trust.json"))
        v = t["modes"] if t and t["setup"] == self.setup else {}
        if self.ignore_trust:
            return ["default"]
        return (["flash"] if v.get("flash") == "ok" else []) + (["default"] if v.get("default") != "wrong" else [])

    def filler(self, m):
        if m.name not in self._fillers:
            self._fillers[m.name] = tasks.Filler(m.count)
        return self._fillers[m.name]

    def server(self, m, mode, sampler=None):
        return common.Server(self.light, m, self.device, self.dtype, mode, self.logs, sampler)

    def reference(self, what, m, job, result):
        """hf_ref.py in a process of its own; the result file's JSON for trust."""
        job.update(dir=m.dir, device="cuda" if self.gpu else "cpu", dtype=self.dtype, setup=self.setup)
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        write_json(path, job)
        try:
            p = subprocess.run([sys.executable, "-I", os.path.join(common.HERE, "hf_ref.py"), what, path, result])
        finally:
            os.remove(path)
        if p.returncode:
            self.say(f"  transformers reference for {m.name} failed (exit {p.returncode})")
            return None
        return read_json(result) if what == "trust" else True

    def estimate(self, phase, models):
        """Seconds a phase takes from scratch, by guess()."""
        s = 0.0
        for m in models:
            flash = "flash" in self.modes(m)
            best = "flash" if flash else "default"
            if phase == "trust":
                s += 120 + sum(2 * guess(m, "default", n, 64) for n in self.trust_lengths if n < m.trained)
            elif phase == "speed":
                for mode in self.modes(m) + (["transformers"] if self.hf else []):
                    s += sum(15 + (4 if L <= 32 * K else 3) * guess(m, "flash" if mode == "transformers" else mode, L, SPEED_TOKENS) for L in self.speed_lengths if L <= m.trained)
            elif phase == "long":
                s += 60 + sum(guess(m, best, L, OUT_TOKENS[t]) + 1 for t, L, _ in tasks.long_plan(self.lengths, self.long_counts) if L <= m.trained)
            else:
                s += 30 + sum(guess(m, best, 150, OUT_TOKENS[q[1]]) for q in plan(self, phase, m))
        return s


def print_plan(run, models, phases, gpu_gb):
    print(f"{'model':16} {'trained context':>15}  weights   memory expected at each context (GB)")
    for m in models:
        for mode in run.modes(m):
            cols = []
            for L in run.speed_lengths:
                if L > m.trained:
                    cols.append(f"{L // K}K -")
                    continue
                # Weights, KV cache, CUDA context and the prefill's activations (four copies of a chunk's
                # scores; with flash the whole prompt's MLP and head-repeated keys), plus allocator slack.
                budget = min(2.0, 2 * (gpu_gb or 32) / 32)
                heads = m.cfg["num_attention_heads"]
                scores = 4 * min(budget, heads * L * L * 2 / 2**30)
                mlp = 4 * m.cfg["intermediate_size"] * (L if mode == "flash" else min(L, 4096)) * 2 / 2**30
                qkv = 5 * heads * m.head_dim * L * 2 / 2**30 if mode == "flash" else 0
                need = 0.8 + m.weights_gb + m.state_gb(L) + max(scores if mode == "default" else qkv, mlp) + 1
                cols.append(f"{L // K}K {need:.0f}{'!' if gpu_gb and need > gpu_gb else ''}")
            print(f"{m.name:16} {m.trained:>15,}  {m.weights_gb:4.1f} GB   {mode + ':':8} " + ", ".join(cols))
    if gpu_gb:
        print(f"  ! = more than this GPU's {gpu_gb:.0f} GB: probably recorded as not fitting, and skipped")
    total = 0.0
    for p in phases:
        s = run.estimate(p, models)
        total += s
        print(f"{p:8} about {dur(s)}")
    print(f"in all   about {dur(total)} on an RTX 5090, 3 to 4 times that on an RTX 5060 Ti (the run corrects it as it measures)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated names (default: all of the list)")
    ap.add_argument("--models-file", help="another models.json")
    ap.add_argument("--phases", default=",".join(PHASES))
    ap.add_argument("--light", default=os.path.join(common.REPO, "bin", "light"))
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "f32"])
    ap.add_argument("--out", default=common.OUT)
    ap.add_argument("--logs", default=os.path.join(tempfile.gettempdir(), "light-eval-logs"))
    ap.add_argument("--lengths", help="context lengths of the speed and long phases in K, e.g. 4,16,32")
    ap.add_argument("--hours", type=float, help="start no new work after this many hours")
    ap.add_argument("--quick", action="store_true", help="a few questions at short contexts: a smoke test")
    ap.add_argument("--plan", action="store_true", help="print the estimates and stop")
    ap.add_argument("--prepare", action="store_true", help="download the models and data, print the estimates and stop")
    ap.add_argument("--no-hf", action="store_true", help="skip transformers' speed")
    ap.add_argument("--ignore-trust", action="store_true", help="run the quality phases even for a model Light gets wrong")
    a = ap.parse_args()
    phases = a.phases.split(",")
    if set(phases) - set(PHASES):
        ap.error(f"phases are {PHASES}")
    phases = [p for p in PHASES if p in phases]
    models = common.load_models(a.models_file, a.models.split(",") if a.models else None)
    run = Run(a)
    for name in data.FILES:
        data.fetch(name)
    for m in models:
        run.say(f"{m.name}: {m.dir}")
    gpu = common.gpu_info() if run.gpu else None
    print_plan(run, models, phases, gpu[1] if gpu else None)
    if a.plan or a.prepare:
        return
    run.say(f"setup: {run.identify()}")
    t0 = time.time()
    for i, p in enumerate(phases):
        later = sum(run.estimate(x, models) for x in phases[i + 1:])
        run.say(f"=== {p}: about {dur(run.estimate(p, models))} from scratch, then {dur(later)} for the rest")
        if p == "trust" or p == "speed":
            for m in models:
                if not run.late():
                    (run_trust if p == "trust" else run_speed)(run, m)
        else:
            run_questions(run, p, models, later)
    run.say(f"{'stopped at the time limit' if run.late() else 'done'} after {dur(time.time() - t0)}; tables: report.py" + (f" --out {run.out}" if run.out != common.OUT else ""))


if __name__ == "__main__":
    main()
