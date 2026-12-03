"""Scorers and statistics. They work on the stored answers alone, so scoring
can be redone without a GPU.

score(record) gives 0..1 for one stored answer. Every scorer is strict about
ambiguity: an answer that names several options, lists more than was asked
for, or was cut off before it got to a result earns nothing for guessing.
test_eval.py holds right, wrong and oddly formatted answers for each.
"""
import math, random, re
from fractions import Fraction

import ifeval

# ---- GSM8K: a number -------------------------------------------------------

_NUM = r"[-+\u2212]?\s?\$?\s?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:\s?/\s?\d+)?"
_NUMBER = re.compile(r"(?<![\w.])(?=[-+\u2212]?\s?\$?\s?\.?\d)" + _NUM + r"(?![\d])")
_MARK = re.compile(r"(?:final\s+)?answer\s*(?:is|=|:)+|####", re.I)


def _clean(s):
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"\\d?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = s.replace("{,}", ",").replace("\\$", "$").replace("\\,", "").replace("\\!", "").replace("\\%", "%")
    return re.sub(r"[*`_]+", "", s)


def to_number(s):
    s = re.sub(r"[\s$,+]", "", s).replace("\u2212", "-")
    try:
        if "/" in s:
            a, b = s.split("/")
            return Fraction(a) / Fraction(b)
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _numbers(s):
    out = []
    for m in _NUMBER.finditer(s):
        # "5-6": the minus of a range is not a sign.
        raw = m.group()
        if raw[0] in "-\u2212" and m.start() and s[m.start() - 1].isdigit():
            raw = raw[1:]
        v = to_number(raw)
        if v is not None:
            out.append((v, m.start(), m.end()))
    return out


def final_number(text, finished=True):
    """(value, how) of the answer's final number: after the last "answer is"
    or ####, else in the last \\boxed{}, else the last number of the text. A
    text cut off at the token limit only counts with one of the markers."""
    text = _clean(text)
    marks = list(_MARK.finditer(text))
    for m in reversed(marks):
        tail = text[m.end():].lstrip(" :\n$\\([").split("\n")[0]
        tail = re.sub(r"\\boxed\{([^{}]*)\}?", r"\1", tail)
        # One sentence: "18. She also ..." keeps 18 (a dot between digits is no end).
        tail = re.split(r"(?<!\d)[.;]\s|(?<=\d)\.\s", tail)[0]
        if "=" in tail:
            tail = tail.rsplit("=", 1)[1]
        ns = _numbers(tail)
        if not ns:
            continue
        if len(ns) > 1 and re.fullmatch(r"\s*(?:-|\u2013|\u2212|to|or|and|,)\s*", tail[ns[0][2]:ns[1][1]] or "-"):
            return None, "ambiguous"
        return ns[0][0], "marked"
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        ns = _numbers(boxed[-1].rsplit("=", 1)[-1])
        return (ns[0][0], "boxed") if len(ns) == 1 else (None, "ambiguous")
    if finished:
        ns = _numbers(text)
        if ns:
            return ns[-1][0], "last"
    return None, "none"


def score_gsm8k(text, meta, finished):
    v, _ = final_number(text, finished)
    return float(v is not None and v == to_number(meta["gold"]))


# ---- MMLU: one of A-D ------------------------------------------------------

def _norm(s):
    return re.sub(r"[^\w.+-]+", " ", s.lower()).strip(" .")


def choice(text, options):
    """The letter an answer picks, or None when it picks none or several."""
    t = _clean(re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)).strip()
    if not t:
        return None
    letters = "ABCD"[:len(options)]
    L = f"[{letters}]"

    def several(rest):
        return re.match(rf"\W*(?:or|and|/|&|,)\W*(?:option\s+)?{L}\b(?![a-z'])", rest)
    picks = set()
    for m in re.finditer(rf"(?:answer|option|choice)\b(?:\s+(?:is|would\s+be|should\s+be))?\s*:?\s*(?:option\s+|choice\s+)?[\(\[\"']*({L})\b(?!['\w])", t, re.I):
        ch = m.group(1)
        # Case-insensitive for "Answer", not for the letter ("the answer is a ...").
        if ch not in letters or (ch == "A" and re.match(r" [a-z]", t[m.end():]) and not re.match(r" (?:because|since|as|and|or)\b", t[m.end():])):
            continue
        if several(t[m.end():]):
            return None
        if re.search(r"\bnot\s*$", t[:m.start(1)].lower()):
            continue
        # "option B is wrong" rules an option out.
        if re.match(r"\W*\s*(?:is|are|was)\s+(?:not|wrong|incorrect|false)\b", t[m.end():], re.I):
            continue
        picks.add(ch)
    if picks:
        return picks.pop() if len(picks) == 1 else None
    m = re.match(rf"[\(\[\"']*({L})(?:[\)\]\"'.:,]|\s*$|\s*\n|\s+[-\u2013]\s)", t)
    if m:
        if several(t[m.end(1):]):
            return None
        rest = [x for x in re.findall(rf"^[\(\[]?({L})[\).:]", t, re.M) if x != m.group(1)]
        return None if rest else m.group(1)  # a list of every option picks none
    # The option's text instead of its letter.
    body = _norm(re.sub(r"^.*?\banswer\s*(?:is|:)\s*", "", t.split("\n")[0], flags=re.I))
    same = [letters[i] for i, o in enumerate(options) if _norm(o) == body]
    return same[0] if body and len(same) == 1 else None


def score_mmlu(text, meta, finished):
    return float(choice(text, meta["options"]) == meta["gold"])


# ---- IFEval ----------------------------------------------------------------

def score_ifeval(text, meta, finished):
    """1 when every instruction of the prompt is followed (IFEval's strict prompt-level accuracy)."""
    return float(all(ifeval.check(i, k, text) for i, k in zip(meta["instructions"], meta["kwargs"])))


# ---- Long context ----------------------------------------------------------

def _seven_digits(text):
    t = re.sub(r"(?<=\d)[, \u00a0\u202f](?=\d{3}\b)", "", text)
    return list(dict.fromkeys(re.findall(r"(?<!\d)\d{7}(?!\d)", t)))


def score_needle(text, meta, finished):
    """The number asked for, and no other."""
    return float(_seven_digits(text) == [meta["gold"]])


def _overlap(found, gold):
    """Share of gold found, less for every extra item listed."""
    found, gold = set(found), set(gold)
    return len(found & gold) / max(len(gold), len(found))


def score_needles(text, meta, finished):
    return _overlap(_seven_digits(text), meta["gold"])


def score_variables(text, meta, finished):
    """Variables named in the answer against the chain asked for; naming the other chain's costs."""
    names = set(re.findall(r"(?<![A-Za-z])[A-Z]{5}(?![A-Za-z])", text)) & set(meta["gold"] + meta["others"])
    return _overlap(names, meta["gold"])


def listed_words(text, limit=10):
    """The first `limit` distinct single-word items of a list written one a line, numbered or comma separated."""
    out = []
    for line in _clean(text).lower().splitlines():
        bullet = re.match(r"\s*(?:[-\u2022]|\d+\s*[.):])\s*(.*)", line)
        if bullet and "," not in bullet.group(1) and not re.search(r"\s\d+\s*[.)]\s", bullet.group(1)):
            m = re.match(r"[\"']?([a-z]+)\b", bullet.group(1))
            items = [m.group(1)] if m else []
        else:
            body = line.rsplit(":", 1)[1] if ":" in line else line
            items = []
            for p in re.split(r"[,;]|\band\b|\d+\s*[.)]", body):
                m = re.fullmatch(r"\W*([a-z]+)\W*(?:\(\d+[^)]*\)\W*)?", p)
                if m:
                    items.append(m.group(1))
        out += [w for w in items if w not in out]
    return list(dict.fromkeys(out))[:limit]


def score_common_words(text, meta, finished):
    gold = set(meta["gold"])
    return len(gold & set(listed_words(text, len(gold)))) / len(gold)


def score_association(text, meta, finished):
    """The right character's name and no other planted one."""
    named = {n for n in meta["names"] if re.search(r"\b" + re.escape(n) + r"\b", text, re.I)}
    return float(named == {meta["gold"]})


SCORERS = {
    "gsm8k": score_gsm8k, "mmlu": score_mmlu, "ifeval": score_ifeval,
    "needle": score_needle, "needles": score_needles, "variables": score_variables,
    "common_words": score_common_words, "association": score_association,
}


def score(rec):
    # With thinking off there is no <think> block; a model that writes one
    # anyway is judged on what follows it, and on nothing if it never ends.
    text = rec["text"]
    if "<think>" in text:
        text = text.split("</think>", 1)[1] if "</think>" in text else ""
    return SCORERS[rec["task"]](text, rec["meta"], rec["finish"] == "stop")


# ---- Statistics ------------------------------------------------------------

Z = 1.959964


def mean(xs):
    return sum(xs) / len(xs)


def wilson(k, n):
    """95 % Wilson interval of a proportion."""
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def interval(xs):
    """(mean, low, high), 95 %: Wilson for right / wrong scores, else a bootstrap of the mean."""
    m = mean(xs)
    if all(x in (0.0, 1.0) for x in xs):
        return (m, *wilson(sum(xs), len(xs)))
    return (m, *_bootstrap(xs))


def _bootstrap(xs, rounds=4000):
    rng = random.Random(20261203)
    ms = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(rounds))
    return ms[int(0.025 * rounds)], ms[int(0.975 * rounds) - 1]


def paired(a, b):
    """(mean, low, high) of a - b over the questions both answered (dicts of
    id -> score), and their number. The interval is the normal one on the
    per-question differences with one pseudo-question of each sign, so that
    a small sample without a disagreement does not read as certainty."""
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return None
    d = [a[i] - b[i] for i in ids]
    n = len(d)
    ss = sum((x - mean(d)) ** 2 for x in d) + 2
    h = Z * math.sqrt(ss / (n + 2) / (n + 2))
    return mean(d), max(-1.0, mean(d) - h), min(1.0, mean(d) + h), n
