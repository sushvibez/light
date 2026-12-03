"""Public data the harness downloads at run time (never committed).

Cached in $LIGHT_EVAL_CACHE or ~/.cache/light-eval. Every file is checked
against a pinned SHA-256, so all models and all runs see the same bytes.

  gsm8k.jsonl   GSM8K test set, 1,319 questions (OpenAI). MIT.
  mmlu.csv      MMLU test set, 14,042 questions (Hendrycks et al., MIT), as
                republished with OpenAI's simple-evals (MIT).
  ifeval.jsonl  IFEval prompts, 541 (Google). Apache 2.0.
  big.txt       Peter Norvig's spelling corpus. Only its War and Peace and
                Sherlock Holmes texts are used, as filler; both are in the
                public domain in the US (Project Gutenberg etexts).
"""
import csv, functools, hashlib, io, json, os, re, time, urllib.request

FILES = {
    "gsm8k.jsonl": ("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
                    "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "mmlu.csv": ("https://openaipublic.blob.core.windows.net/simple-evals/mmlu.csv",
                 "15b6785d49e0012602e089558a7a0dfb916baf97e9295aa25b48062f13c6afbb"),
    "ifeval.jsonl": ("https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl",
                     "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),
    "big.txt": ("https://norvig.com/big.txt",
                "fa066c7d40f0f201ac4144e652aa62430e58a6b3805ec70650f678da5804e87b"),
}


def cache_dir():
    d = os.environ.get("LIGHT_EVAL_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "light-eval")
    os.makedirs(d, exist_ok=True)
    return d


def fetch(name):
    """Path of a data file, downloaded if needed; raises if its bytes are not the pinned ones."""
    url, want = FILES[name]
    path = os.path.join(cache_dir(), name)
    if not os.path.exists(path):
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "light-eval"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    raw = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        with open(path + ".part", "wb") as f:
            f.write(raw)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != want:
        raise RuntimeError(f"{path} has SHA-256 {got}, expected {want}: delete it, or the source changed")
    return path


def _text(name):
    with open(fetch(name), encoding="utf-8") as f:
        return f.read()


def gsm8k():
    out = []
    for i, line in enumerate(_text("gsm8k.jsonl").strip().split("\n")):
        d = json.loads(line)
        out.append({"i": i, "question": d["question"], "gold": d["answer"].split("####")[-1].strip().replace(",", "")})
    return out


def mmlu():
    rows = csv.DictReader(io.StringIO(_text("mmlu.csv"), newline=""))
    return [{"i": i, "question": r["Question"], "options": [r[c] for c in "ABCD"], "gold": r["Answer"], "subject": r["Subject"]}
            for i, r in enumerate(rows)]


def ifeval():
    return [json.loads(line) for line in _text("ifeval.jsonl").strip().split("\n")]


@functools.lru_cache(maxsize=None)
def book():
    """The filler text: War and Peace, then Sherlock Holmes, one paragraph a line."""
    t = _text("big.txt")

    def part(title):
        a = t.index(f"*** START OF THE PROJECT GUTENBERG EBOOK, {title} ***")
        a = t.index("\n", a)
        return t[a:t.index(f"*** END OF THE PROJECT GUTENBERG EBOOK, {title} ***", a)]
    text = part("WAR AND PEACE") + "\n\n" + part("THE ADVENTURES OF SHERLOCK HOLMES")
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    return "\n".join(p for p in paras if len(p) > 40)  # drops headings and chapter numbers


@functools.lru_cache(maxsize=None)
def sentences():
    """The book's sentences, each with the space or newline after it."""
    return re.findall(r"[^\n]+?(?:[.!?][\"')]*[ \n]|\n|\Z)", book())


@functools.lru_cache(maxsize=None)
def vocabulary():
    """Lowercase words of the book for the word-counting task: 4 to 9 letters, seen at least twice."""
    n = {}
    for w in re.findall(r"(?<![A-Za-z'-])[a-z]{4,9}(?![A-Za-z'-])", book()):
        n[w] = n.get(w, 0) + 1
    return sorted(w for w, c in n.items() if c >= 2)
