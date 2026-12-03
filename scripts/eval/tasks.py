"""The questions. Everything is seeded by the question's own id, so every
model gets the same questions; only the amount of filler text follows the
model's tokenizer.

An item is {id, task, length, text, max_tokens, meta}: text is the user
message, length the context size it fills (0 for short questions) and meta
what the scorer needs.
"""
import bisect, functools, random, re

import data

K = 1024
LENGTHS = [4 * K, 16 * K, 32 * K, 64 * K, 128 * K]

# ---- General ability -------------------------------------------------------

GSM8K_N, MMLU_N = 700, 1500


def gsm8k_items(n=GSM8K_N):
    qs = random.Random("gsm8k").sample(data.gsm8k(), n)
    return [{"id": f"gsm8k/{q['i']}", "task": "gsm8k", "length": 0, "max_tokens": 1024, "meta": {"gold": q["gold"]},
             "text": q["question"] + "\n\nSolve the problem step by step. Then write the result on the last line in the form "
                     "\"The answer is N\", where N is a number."} for q in qs]


def mmlu_items(n=MMLU_N):
    out = []
    for q in random.Random("mmlu").sample(data.mmlu(), n):
        opts = "\n".join(f"{c}. {o}" for c, o in zip("ABCD", q["options"]))
        out.append({"id": f"mmlu/{q['i']}", "task": "mmlu", "length": 0, "max_tokens": 32,
                    "meta": {"gold": q["gold"], "options": q["options"], "subject": q["subject"]},
                    "text": f"The following is a multiple choice question about {q['subject'].replace('_', ' ')}.\n\n{q['question']}\n{opts}\n\n"
                            "Answer with the letter of the correct option (A, B, C or D) only."})
    return out


def ifeval_items():
    import ifeval
    return [{"id": f"ifeval/{q['key']}", "task": "ifeval", "length": 0, "max_tokens": 1024, "text": q["prompt"],
             "meta": {"instructions": q["instruction_id_list"], "kwargs": q["kwargs"]}} for q in data.ifeval() if ifeval.supported(q)]


# ---- Long context ----------------------------------------------------------

DEPTHS = [0.05, 0.25, 0.5, 0.75, 0.95]  # question i puts its (first) needle at DEPTHS[i % 5]

ADJ = "amber ancient brave bright clever cosmic crimson curious daring dusty eager electric famous fierce gentle giant golden hidden hollow humble icy jolly lively lonely lucky mellow mighty misty noble patient polite proud quiet rapid rusty secret shiny silent silver sleepy".split()
NOUN = "anchor badger beacon cactus canyon compass dolphin falcon galaxy guitar hammer harbor igloo jaguar kettle ladder lantern magnet meteor nugget octopus orchid otter panther pebble penguin pickle piston puzzle raven robot rocket saddle satchel scooter sparrow teapot tiger tractor walrus".split()

# The NoLiMa idea (Modarressi et al. 2025): the needle and the question share
# no word, so the model must connect them by meaning. These pairs are our own.
# {n} is the character. A pair is used only if none of its `avoid` words is in
# the filler text (association_pairs).
PEOPLE = "Yuki Priya Diego Fatima Kofi Tariq Ingrid Keiko Mateo Amara Zara Bjorn Leila Thandi Ravi Noor".split()
ASSOCIATIONS = [
    ("{n} rents a flat right beside the Burj Khalifa.", "Which character has been to Dubai?", ["Dubai"]),
    ("{n} sells postcards at the foot of Machu Picchu.", "Which character has been to Peru?", ["Peru"]),
    ("{n} works as a guide at the Petronas Towers.", "Which character has been to Malaysia?", ["Malaysia"]),
    ("{n} keeps a shop facing the temple of Angkor Wat.", "Which character has been to Cambodia?", ["Cambodia"]),
    ("{n} opened a cafe next door to the Sydney Opera House.", "Which character lives far from Europe, in New South Wales?", ["Sydney"]),
    ("{n} paints the statue of Christ the Redeemer every summer.", "Which character has been to Rio de Janeiro?", ["Rio", "Janeiro"]),
    ("{n} grew up at the base of Mount Kilimanjaro.", "Which character has been to Tanzania?", ["Tanzania"]),
    ("{n} owns a ramen stall under the Tokyo Skytree.", "Which character has been to Japan?", ["Japan", "Japanese"]),
    ("{n} checks tickets at the Guggenheim Museum in Bilbao.", "Which character has been to the Basque Country?", ["Bilbao", "Basque"]),
    ("{n} sweeps the steps of the Space Needle each morning.", "Which character has been to Seattle?", ["Seattle"]),
    ("{n} cannot drink milk or eat cheese without falling ill.", "Which character is lactose intolerant?", ["lactose"]),
    ("{n} has not touched meat, eggs or dairy for ten years.", "Which character is a vegan?", ["vegan"]),
    ("{n} spends every clear night looking at Saturn through a telescope.", "Which character is an amateur astronomer?", ["astronomer", "telescope"]),
    ("{n} flies a Boeing 747 across the Atlantic twice a week.", "Which character is an airline pilot?", ["Boeing", "pilot"]),
    ("{n} repairs laptops and writes software for a living.", "Which character knows how to program computers?", ["laptops", "software", "computers"]),
    ("{n} removed a kidney stone in the operating theatre before lunch.", "Which character is a urologist?", ["urologist", "kidney stone"]),
]


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


_FUNCTION_WORDS = {"a", "an", "the", "to", "of", "in", "is", "has", "been", "which", "character", "or", "and", "not", "for"}


@functools.lru_cache(maxsize=None)
def association_pairs():
    book = data.book()
    return [a for a in ASSOCIATIONS if not any(re.search(r"\b" + re.escape(w) + r"\b", book) for w in a[2])]


class Filler:
    """Book text cut to a token budget for one tokenizer. count(list of
    strings) returns their token counts."""

    def __init__(self, count):
        self.sentences = data.sentences()
        self.count = count
        self.n = count(self.sentences)

    def take(self, start, budget):
        """Sentences from index start on (wrapping) of at most budget tokens in all."""
        out, used, i = [], 0, start
        while used + self.n[i % len(self.n)] <= budget and len(out) < len(self.n):
            out.append(self.sentences[i % len(self.n)])
            used += self.n[i % len(self.n)]
            i += 1
        return out


def _fit(target, make, count, first):
    """make(budget) → text, with the budget adjusted until the text is at most target tokens and close to it."""
    budget, best = first, None
    for _ in range(8):
        text = make(budget)
        n = count([text])[0]
        if n <= target and (best is None or n > best[1]):
            best = (text, n)
        if 0 <= target - n <= max(48, target // 200):
            break
        budget += target - n - 8
        if budget < 0:
            budget = 0
    if best is None:
        raise ValueError(f"cannot fit a prompt into {target} tokens")
    return best[0]


def _insert(sentences, needles):
    """Needles (depth 0..1 of the text, sentence) among the filler, each at the nearest sentence start."""
    starts = [0]
    for s in sentences:
        starts.append(starts[-1] + len(s))
    out = list(sentences)
    for depth, s in sorted(needles, reverse=True):
        out.insert(bisect.bisect_left(starts, depth * starts[-1]), s + " ")
    return "".join(out)


def _numbers(rng, n):
    out = set()
    while len(out) < n:
        out.add(str(rng.randint(1000000, 9999999)))
    out = sorted(out)
    rng.shuffle(out)
    return out


def _keys(rng, n):
    return [f"{a} {b}" for a, b in zip(rng.sample(ADJ, n), rng.sample(NOUN, n))]


def _depths(rng, i, n):
    return [DEPTHS[i % 5]] + [rng.uniform(0.02, 0.98) for _ in range(n - 1)]


def _names(rng, n):
    out = set()
    while len(out) < n:
        out.add("".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=5)))
    out = sorted(out)
    rng.shuffle(out)
    return out


def long_item(task, length, i, filler, overhead=64):
    """Question i of a task, filling `length` tokens of context with its answer. overhead: the chat template's tokens."""
    rng = random.Random(f"long/{task}/{length}/{i}")
    start = rng.randrange(len(filler.sentences))
    max_tokens = {"needle": 64, "needles": 128, "variables": 128, "common_words": 160, "association": 64}[task]
    target = length - max_tokens - overhead
    meta = {"depth": DEPTHS[i % 5]}
    if task in ("needle", "needles"):
        values = 1 if task == "needle" else 4
        keys = _keys(rng, 4)
        nums = _numbers(rng, values + 3)
        planted = [(keys[0], v) for v in nums[:values]] + list(zip(keys[1:], nums[values:]))  # three other keys as distractors
        if task == "needle":
            planted = planted[:1]
        needles = [(d, f"One of the special magic numbers for {k} is: {v}.") for d, (k, v) in zip(_depths(rng, i, len(planted)), planted)]
        meta["gold"] = nums[0] if values == 1 else nums[:values]
        ask = (f"What is the special magic number for {keys[0]} mentioned in the text above? Answer with the number only." if values == 1 else
               f"What are all {values} special magic numbers for {keys[0]} mentioned in the text above? Answer with the {values} numbers only.")
        head = "Some special magic numbers are hidden within the following text. Memorize them: you will be asked about them afterwards.\n\n"
    elif task == "variables":
        names = _names(rng, 10)
        a, b = (str(v) for v in rng.sample(range(10000, 99999), 2))
        chains = [(names[:5], a), (names[5:], b)]
        needles = []
        for vs, v in chains:
            ds = sorted(rng.uniform(0.02, 0.98) for _ in vs)
            lines = [f"VAR {vs[0]} = {v}."] + [f"VAR {y} = VAR {x}." for x, y in zip(vs, vs[1:])]
            needles += list(zip(ds, lines))
        meta.update(gold=names[:5], others=names[5:], depth=None)
        head = ("Memorize the chains of variable assignments hidden in the following text. For example, after \"VAR QQQQQ = 111. VAR RRRRR = VAR QQQQQ.\" "
                "both QQQQQ and RRRRR have the value 111.\n\n")
        ask = f"Which 5 variables have the value {a}, directly or through other variables? Answer with the 5 variable names only."
    elif task == "association":
        pairs = association_pairs()
        needle, ask, _ = pairs[i % len(pairs)]
        name = rng.choice(PEOPLE)
        needles = [(DEPTHS[(i // len(pairs) + i) % 5], needle.format(n=name))]
        meta.update(gold=name, names=PEOPLE, depth=needles[0][0])
        head = "Read the following text carefully. You will be asked a question about it.\n\n"
        ask += " Answer with the character's name only."
    elif task == "common_words":
        return _common_words(rng, length, i, filler, target, max_tokens)
    else:
        raise ValueError(task)
    text = _fit(target, lambda b: head + _insert(filler.take(start, b), needles).strip() + "\n\n" + ask, filler.count, target - 400)
    return {"id": f"long/{task}/{length}/{i}", "task": task, "length": length, "max_tokens": max_tokens, "text": text, "meta": meta}


def _common_words(rng, length, i, filler, target, max_tokens):
    """RULER's common-word extraction: 10 words come 30 times, every other 3
    times (a short context: 10 and once), in a numbered shuffled list."""
    vocab = list(data.vocabulary())
    rng.shuffle(vocab)
    gold, rest = vocab[:10], vocab[10:]
    often, seldom = (30, 3) if length > 4 * K else (20, 2)

    def make(budget):
        # The budget counts list entries times 6 tokens (number, dot, word, space).
        n = min(max(0, budget // 6 - 10 * often) // seldom, len(rest))
        # A vocabulary that runs out repeats its words a little more often, still far below `often`.
        each = max(seldom, (budget // 6 - 10 * often) // max(1, n)) if n == len(rest) else seldom
        items = gold * often + rest[:n] * min(each, often // 3)
        random.Random(f"shuffle/{length}/{i}").shuffle(items)
        return ("Below is a numbered list of words. In it, some words appear more often than others. Memorize the ones that appear most often.\n\n"
                + " ".join(f"{j + 1}. {w}" for j, w in enumerate(items))
                + "\n\nWhat are the 10 most common words in the above list? Answer with the 10 words only, separated by commas.")
    return {"id": f"long/common_words/{length}/{i}", "task": "common_words", "length": length, "max_tokens": max_tokens,
            "text": _fit(target, make, filler.count, target), "meta": {"gold": gold, "depth": None}}


LONG_TASKS = ["needle", "needles", "variables", "common_words", "association"]


def long_counts(length):
    return 15 if length >= 128 * K else 30


def long_plan(lengths=LENGTHS, counts=long_counts):
    """(task, length, i) of every long question."""
    return [(t, L, i) for L in lengths for t in LONG_TASKS for i in range(counts(L))]


# ---- Samples to read -------------------------------------------------------

SAMPLES = [
    "Explain why the sky is blue to a ten-year-old, in one short paragraph.",
    "Write a polite email asking my landlord to fix a leaking kitchen tap. Keep it under 100 words.",
    "I have eggs, rice, an onion and some spinach. What can I cook for dinner, and how?",
    "What is the difference between a virus and a bacterium? Why do antibiotics only work on one of them?",
    "Write a Python function that returns the second largest distinct number in a list, and explain how it handles short lists.",
    "Give me three arguments for and three against working from home.",
    "Summarise in two sentences: The Treaty of Westphalia, signed in 1648, ended the Thirty Years' War, one of the most destructive conflicts in European history. It recognised the sovereignty of the states of the Holy Roman Empire, confirmed the independence of the Dutch Republic and Switzerland, and is often seen as the start of the modern system of states.",
    "A shop sells pens at 3 for 2 dollars. How much do 12 pens cost, and how many can I buy with 10 dollars?",
    "Write a short poem about the first rain after a long summer.",
    "Translate into French and then into Spanish: \"The train leaves at eight, so please don't be late.\"",
    "My friend is nervous about a job interview tomorrow. What should I say to her?",
    "Which is heavier, a kilogram of feathers or a kilogram of iron? Explain.",
    "Plan a relaxed two-day visit to Rome for someone who loves food and dislikes crowds.",
    "Turn this into a bulleted list of tasks with owners: Anna will book the room by Tuesday, Ben has to send the invitations, and both of them will prepare the slides on Thursday.",
    "What does the proverb \"a stitch in time saves nine\" mean? Give an everyday example.",
    "Who won the football World Cup in 2038?",
    "All bloops are razzies and all razzies are lazzies. Are all bloops lazzies? Explain your reasoning briefly.",
    "Correct the grammar and explain the changes: \"She don't know where is the station, isn't it?\"",
    "Write the opening paragraph of a detective story set on a space station.",
    "How do I safely remove a stripped screw from a piece of wood?",
]


def sample_items():
    return [{"id": f"sample/{i}", "task": "sample", "length": 0, "max_tokens": 512, "text": t, "meta": {}} for i, t in enumerate(SAMPLES)]
