"""Tables from the stored answers of run.py; needs no GPU and can run at any time.

    python -I scripts/eval/report.py [--out folder]

Writes report.md (trust check, speed and memory, general ability, long
context, paired differences), samples_blind.md (every sample prompt with the
models' answers as A, B, ... in an order that changes per prompt) and
samples_key.json (who is who).
"""
import argparse, itertools, os, random, re, secrets, statistics, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, score, tasks
from common import raw_path, read_json, read_jsonl

K = 1024
TASK_NAMES = {"gsm8k": "GSM8K (maths)", "mmlu": "MMLU (knowledge)", "ifeval": "IFEval (instructions)", "needle": "one needle", "needles": "four needles",
              "variables": "variable chains", "common_words": "most common words", "association": "needle without shared words"}


def pct(x):
    return f"{100 * x:.1f}"


def with_ci(t):
    m, lo, hi = t[:3]
    return f"{pct(m)} ({pct(lo)} to {pct(hi)})"


def diff(t):
    m, lo, hi, n = t
    sure = "**" if lo > 0 or hi < 0 else ""
    return f"{sure}{100 * m:+.1f}{sure} ({100 * lo:+.1f} to {100 * hi:+.1f}), n = {n}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


class Results:
    def __init__(self, out, models):
        self.out, self.models = out, models
        setups = read_json(os.path.join(out, "raw", "setups.json"))
        if not setups:
            raise SystemExit(f"no results under {out}")
        self.setup, self.info = list(setups.items())[-1]
        self.cache = {}

    def recs(self, m, phase):
        """The newest record of every id, for the last setup."""
        if (m.name, phase) not in self.cache:
            latest = {}
            for r in read_jsonl(raw_path(self.out, m.name, phase + ".jsonl")):
                if r["setup"] == self.setup and not ("error" in r and "error" not in latest.get(r["id"], {"error": 1})):
                    latest[r["id"]] = r
            self.cache[m.name, phase] = latest
        return self.cache[m.name, phase]

    def scores(self, m, phase, want):
        """{id: score} of the answered questions want(record) accepts."""
        return {i: self.score(r) for i, r in self.recs(m, phase).items() if "error" not in r and want(r)}

    def score(self, r):
        if "_score" not in r:
            r["_score"] = score.score(r)
        return r["_score"]


def trust_section(res):
    out = ["## Trust check: Light against transformers\n",
           "Same token ids in, greedy answers compared. *same*: identical tokens. *explained*: the texts part, but no token Light chose lies clearly below "
           "the best logit of transformers in F32, so it is BF16 rounding at a near-tie. A model with *wrong* on a prefill path got no quality scores through it.\n"]
    rows = []
    for m in res.models:
        t = read_json(raw_path(res.out, m.name, "trust.json"))
        if not t or t["setup"] != res.setup:
            rows.append([m.name, "", "**not run: do not rely on this model's scores**", ""])
            continue
        for mode, v in t["modes"].items():
            rs = [r for r in t["rows"] if r["mode"] == mode]
            rows.append([m.name, mode, v if v == "ok" else f"**{v}**", "; ".join(f"{r['n_prompt']}: {r['verdict']}" for r in rs)])
        for r in t["rows"]:
            if r["verdict"] in ("wrong", "unchecked"):
                rows.append([m.name, r["mode"], f"{r['n_prompt']} tokens", r["detail"]])
        rows += [[m.name, "", "error", e.replace("\n", " ")[:200]] for e in t["errors"]]
    return "\n".join(out) + "\n" + table(["model", "prefill", "verdict", "prompt tokens: result"], rows)


def med(r, f):
    return statistics.median(f(x) for x in r["reps"])


def speed_section(res):
    rows = {m.name: {} for m in res.models}
    lengths = set()
    for m in res.models:
        for r in res.recs(m, "speed").values():
            rows[m.name][r["mode"], r["length"]] = r
            lengths.add(r["length"])
    if not lengths:
        return "## Speed and memory\n\nNot run.\n"
    lengths = sorted(lengths)
    modes = ["default", "flash", "transformers"]
    out = ["## Speed and memory\n",
           "Batch 1, the same book text, median of the repeats after a warm-up. *default* (in chunks) and *flash* (what Light uses where it can) are its two prefill paths, *transformers* runs its own SDPA attention. "
           "Where they differ for one model, the difference is the implementation, not the architecture; compare models on the same path, and read Qwen3.5 against its *transformers* row with the next two sentences in mind. "
           "Light has no flash kernel for Qwen3.5's head size. transformers runs Qwen3.5's linear layers in plain PyTorch unless the optional flash-linear-attention package is installed.\n"]

    def grid(title, cell):
        body = []
        for m in res.models:
            for mode in modes:
                cells = []
                for L in lengths:
                    r = rows[m.name].get((mode, L))
                    if L > m.trained:
                        cells.append("not supported")
                    elif r is None:
                        before = [x for (md, l), x in rows[m.name].items() if md == mode and l < L and x.get("kind") == "memory"]
                        cells.append("does not fit" if before else "")
                    elif "error" in r:
                        cells.append("does not fit" if r["kind"] == "memory" else "error")
                    else:
                        cells.append(cell(m, r))
                if any(c not in ("", "not supported") for c in cells):
                    body.append([m.name, mode] + cells)
        return f"### {title}\n\n" + table(["model", "path"] + [f"{L // K}K" for L in lengths], body)

    def decode(m, r):
        return f"{med(r, lambda x: (x['n'] - 1) / max(1e-9, x['total_ms'] - x['first_token_ms']) * 1e3):.0f}"
    out.append(grid("Prefill, seconds (tokens per second)", lambda m, r: f"{med(r, lambda x: x['prefill_ms']) / 1e3:.2f} ({r['n_prompt'] / med(r, lambda x: x['prefill_ms']) * 1e3:,.0f})"))
    out.append(grid("Time to first token, seconds", lambda m, r: f"{med(r, lambda x: x['first_token_ms']) / 1e3:.2f}"))
    out.append(grid("Decode, tokens per second", decode))
    out.append(grid("Peak GPU memory, GB", lambda m, r: f"{r['peak_mb'] / K:.1f}"))
    out.append("Peak memory is what the whole GPU used above its idle level, sampled ten times a second. It includes the CUDA context and what each allocator keeps cached "
               "(Light up to a quarter of the card), so it says what a user needs, not what the model must have. The memory the conversation itself needs, from the model's shape:\n")
    out.append(table(["model", "attention"] + [f"{L // K}K" for L in lengths],
                     [[m.name, m.attention] + [f"{m.state_gb(L):.2f} GB" if L <= m.trained else "not supported" for L in lengths] for m in res.models]))
    return "\n".join(out)


def pairs(models):
    return list(itertools.combinations(models, 2))


def general_section(res):
    out = ["## General ability (short questions)\n",
           "Percent right with its 95 % interval. Every model answers the same questions. **Thinking was off for all models**, which lowers the Qwen models' maths scores: "
           "they were trained to think before answering, and Llama has no such mode.\n"]
    rows, prow = [], []
    for t in ("gsm8k", "mmlu", "ifeval"):
        s = {m.name: res.scores(m, "general", lambda r: r["task"] == t) for m in res.models}
        n = [len(v) for v in s.values()]
        rows.append([TASK_NAMES[t]] + [f"{with_ci(score.interval(list(v.values())))}, n = {len(v)}" if v else "" for v in s.values()])
        for a, b in pairs(res.models):
            p = score.paired(s[a.name], s[b.name])
            if p:
                prow.append([TASK_NAMES[t], f"{a.name} minus {b.name}", diff(p)])
    out += ["### Differences in points, on the same questions\n", "The main comparison. Bold: the 95 % interval excludes zero.\n",
            table(["set", "models", "difference"], prow), "### Scores\n", table(["set"] + [m.name for m in res.models], rows)]
    frow = []
    for m in res.models:
        rs = [r for r in res.recs(m, "general").values() if "error" not in r]
        g = [r for r in rs if r["task"] == "gsm8k"]
        q = [r for r in rs if r["task"] == "mmlu"]
        i = [r for r in rs if r["task"] == "ifeval"]
        if g and q and i:
            how = [score.final_number(r["text"], r["finish"] == "stop")[1] for r in g]
            frow.append([m.name, pct(sum(h == "marked" for h in how) / len(g)), pct(sum(h in ("none", "ambiguous") for h in how) / len(g)),
                         pct(sum(score.choice(r["text"], r["meta"]["options"]) is None for r in q) / len(q)),
                         *(pct(sum(r["finish"] == "length" for r in x) / len(x)) for x in (g, i))])
    if frow:
        out += ["### How answers were read, percent\n", "A high share of unreadable answers means the score measures format as much as ability.\n",
                table(["model", "GSM8K: \"The answer is N\"", "GSM8K: no number", "MMLU: no clear letter", "GSM8K: cut off at 1,024 tokens", "IFEval: cut off at 1,024"], frow)]
    return "\n".join(out)


def long_section(res):
    out = ["## Long context\n",
           "Percent of full marks, 95 % interval. The context holds the question, the filler (War and Peace; numbered words for the word count) and room for the answer. "
           "Partial credit for lists, less for every extra item. *not supported*: past the model's trained context. Blank: not run.\n"]
    lengths = sorted({r["length"] for m in res.models for r in res.recs(m, "long").values()})
    if not lengths:
        return out[0] + "\nNot run.\n"

    def cell(m, L, want):
        if L > m.trained:
            return "not supported"
        v = res.scores(m, "long", lambda r: r["length"] == L and want(r))
        if not v:
            bad = [r for r in res.recs(m, "long").values() if r.get("kind") == "memory" and r["length"] <= L]
            return "does not fit" if bad else ""
        return f"{with_ci(score.interval(list(v.values())))}, n = {len(v)}"
    head = ["model"] + [f"{L // K}K" for L in lengths]
    out += ["### All tasks together\n", table(head, [[m.name] + [cell(m, L, lambda r: True) for L in lengths] for m in res.models])]
    prow = []
    for a, b in pairs(res.models):
        cells = []
        for L in lengths:
            p = score.paired(res.scores(a, "long", lambda r: r["length"] == L), res.scores(b, "long", lambda r: r["length"] == L))
            cells.append("not supported by both" if L > min(a.trained, b.trained) else diff(p) if p else "")
        prow.append([f"{a.name} minus {b.name}"] + cells)
    out += ["### Differences in points, on the same questions\n", table(["models"] + head[1:], prow)]
    for t in tasks.LONG_TASKS:
        out += [f"### {TASK_NAMES[t]}\n", table(head, [[m.name] + [cell(m, L, lambda r: r["task"] == t) for L in lengths] for m in res.models])]
    drow = []
    for m in res.models:
        v = []
        for d in tasks.DEPTHS:
            s = res.scores(m, "long", lambda r: r["task"] in ("needle", "association") and r["meta"]["depth"] == d)
            v.append(f"{pct(score.mean(list(s.values())))}, n = {len(s)}" if s else "")
        drow.append([m.name] + v)
    out += ["### By the needle's depth\n", "The two single-needle tasks, all lengths the model ran; 5 % is near the start of the text.\n", table(["model"] + [f"{d:.0%}" for d in tasks.DEPTHS], drow)]
    return "\n".join(out)


def status_section(res):
    rows = []
    for m in res.models:
        for phase in ("long", "general", "samples"):
            rs = list(res.recs(m, phase).values())
            errs = [r for r in rs if "error" in r]
            modes = sorted({r["mode"] for r in rs if "error" not in r})
            if rs:
                rows.append([m.name, phase, len(rs) - len(errs), sum(r["kind"] == "memory" for r in errs), sum(r["kind"] != "memory" for r in errs), ", ".join(modes)])
    return "## What ran\n\nQuestions that failed are left out of the scores, not counted as wrong; run.py asks them again.\n\n" + \
        table(["model", "phase", "answers", "did not fit", "failed", "prefill path"], rows)


NAMES = re.compile(r"\b(?:Qwen[\w.-]*|Tongyi(?: Qianwen)?|Alibaba(?: Cloud)?|Llama[\w.-]*|Meta(?: AI)?|OpenAI|ChatGPT|unsloth)\b", re.I)


def samples(res):
    answers = {m.name: res.recs(m, "samples") for m in res.models}
    answers = {n: a for n, a in answers.items() if any("error" not in r for r in a.values())}
    if not answers:
        return None
    key_path = os.path.join(res.out, "samples_key.json")
    old = read_json(key_path) or {}
    # The order is drawn once and kept, so a reader's notes stay valid when the report is rebuilt.
    key = old.get("key", {}) if sorted(old.get("models", [])) == sorted(answers) and old.get("setup") == res.setup else {}
    out = ["# Blind samples\n", f"{len(tasks.SAMPLES)} prompts answered by {len(answers)} models. The letters are shuffled anew for every prompt, so A is not always the same model; "
           "samples_key.json says who is who. Maker and model names inside the answers read [name]. Greedy decoding, thinking off, at most 512 tokens.\n"]
    for i, prompt in enumerate(tasks.SAMPLES):
        qid = f"sample/{i}"
        if qid not in key:
            names = sorted(answers)
            random.Random(secrets.randbits(64)).shuffle(names)
            key[qid] = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", names))
        out.append(f"## {i + 1}. {prompt}\n")
        for letter, name in key[qid].items():
            r = answers[name].get(qid, {"error": "not run"})
            text = "(no answer)" if "error" in r else NAMES.sub("[name]", r["text"].strip()) + (" [cut off]" if r["finish"] == "length" else "")
            out.append(f"**{letter}**\n\n" + "\n".join("> " + line for line in text.split("\n")) + "\n")
        out.append("Best: ____\n")
    common.write_json(key_path, {"models": sorted(answers), "setup": res.setup, "key": key})
    with open(os.path.join(res.out, "samples_blind.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    return len(answers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=common.OUT)
    ap.add_argument("--models-file")
    a = ap.parse_args()
    models = [m for m in common.load_models(a.models_file) if os.path.isdir(os.path.join(a.out, "raw", m.name))]
    res = Results(a.out, models)
    i = res.info
    parts = ["# Chat models as the context grows\n",
             f"Light {i['commit']}, {i['device']}" + (f" ({i['gpu_gb']:.0f} GB)" if i["gpu_gb"] else "") + f", {i['dtype'].upper()}, batch 1, greedy decoding, thinking off.\n",
             "**What this shows.** These models differ in size, training data and age as well as in attention, so the tables say what a user gets from each model, "
             "not which kind of attention is better. Only models that share their training (a model and its converted copy) can show that.\n",
             table(["model", "parameters", "attention", "trained context"], [[m.name, m.params, m.attention, f"{m.trained:,}"] for m in models]),
             trust_section(res), speed_section(res), long_section(res), general_section(res), status_section(res),
             "## Sources\n\nGSM8K (MIT), MMLU (MIT; OpenAI simple-evals' copy), IFEval (Apache 2.0; prompts that need a language detector or sentence splitter left out, rules "
             "rewritten from Google's). The long-context tasks are generated here after RULER; the needle without shared words follows the idea of NoLiMa with our own sentences.\n"]
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts))
    n = samples(res)
    print("wrote", os.path.join(a.out, "report.md") + (f", samples_blind.md and samples_key.json ({n} models)" if n else ""))


if __name__ == "__main__":
    main()
