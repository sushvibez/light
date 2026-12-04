"""Tests of the scorers, the statistics and the task generator:

    python -I scripts/eval/test_eval.py

Needs the data files (about 14 MB, downloaded once); no model and no GPU.
"""
import os, re, sys, tempfile, unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, data, ifeval, run, score, tasks


def rec(task, text, meta, finish="stop"):
    return score.score({"task": task, "text": text, "meta": meta, "finish": finish})


class GSM8K(unittest.TestCase):
    def check(self, gold, right, wrong):
        for t in right:
            self.assertEqual(rec("gsm8k", t, {"gold": gold}), 1, t)
        for t in wrong:
            self.assertEqual(rec("gsm8k", t, {"gold": gold}), 0, t)

    def test_formats(self):
        self.check("18", [
            "16 - 3 - 4 = 9 eggs, 9 * 2 = 18.\nThe answer is 18", "The answer is 18.", "The answer is **18**.", "The answer is $18.00",
            "The answer is: 18 dollars per day.", "**Final Answer:** $18$", "#### 18", "So she makes \\(9 \\times 2 = \\boxed{18}\\) dollars.",
            "The answer is $\\boxed{18}$", "She makes $18 every day.", "The answer is 9 * 2 = 18", "The answer is 17. Wait, I made a mistake.\nThe answer is 18",
            "The final answer is 18. She has 7 ducks.", "The answer is \\$18.", "The answer is +18", "Answer: 18"], [
            "The answer is 17", "The answer is 180", "The answer is 1.8", "The answer is -18", "The answer is 18.5", "", "I don't know.",
            "18 is tempting, but the answer is 9", "The answer is eighteen", "The answer is 18 or 19", "The answer is 18-20",
            "The answer is N", "She sells 18 eggs, so 18 * 2 = 36", "The answer is 118", "The answer is 1,800"])

    def test_big_negative_fraction(self):
        self.check("1234567", ["The answer is 1,234,567", "The answer is 1234567.0", "The answer is $1,234,567."],
                   ["The answer is 1,234", "The answer is 234,567"])
        self.check("-5", ["The answer is -5", "The answer is −5 degrees"], ["The answer is 5"])
        self.check("2", ["The answer is 4/2", "The answer is \\frac{4}{2}"], ["The answer is 4/3", "The answer is 2/0"])

    def test_cut_off(self):
        # Cut off before a result: the last number so far is not an answer.
        self.assertEqual(rec("gsm8k", "First, 3 * 6 = 18", {"gold": "18"}, "length"), 0)
        self.assertEqual(rec("gsm8k", "The answer is 18. Let me", {"gold": "18"}, "length"), 1)

    def test_thinking(self):
        self.assertEqual(rec("gsm8k", "<think>The answer is 18</think>\nThe answer is 7", {"gold": "18"}), 0)
        self.assertEqual(rec("gsm8k", "<think>The answer is 18", {"gold": "18"}), 0)
        self.assertEqual(rec("gsm8k", "<think>\n\n</think>\n\nThe answer is 18", {"gold": "18"}), 1)

    def test_every_gold_parses(self):
        for q in data.gsm8k():
            self.assertIsNotNone(score.to_number(q["gold"]), q)
            self.assertEqual(rec("gsm8k", f"So it is 3.\nThe answer is {q['gold']}.", {"gold": q["gold"]}), 1, q)


class MMLU(unittest.TestCase):
    opts = ["Paris", "London", "A city in Spain", "Rome"]

    def test_right(self):
        for t in ["B", "B.", "(B)", "b".upper(), "**B**", "B. London", "B) London", "The answer is B", "The correct answer is (B).",
                  "Answer: B", "The correct option is B because London is the capital.", "\\boxed{B}", "London", "london.", "The answer is London.",
                  "B\n\nLondon is the capital.", "The correct answer is:\n\nB. London", "The answer is **B. London**", "B: London", "[B]",
                  "Option B", "The answer is option B", "Option A is wrong. The answer is B."]:
            self.assertEqual(score.choice(t, self.opts), "B", t)
        self.assertEqual(score.choice("A", self.opts), "A")
        self.assertEqual(score.choice("The answer is A because it is.", self.opts), "A")

    def test_unclear_or_wrong(self):
        for t in ["", "A or B", "The answer is A or B", "The answer is A. The answer is B.", "A. Paris\nB. London\nC. A city in Spain\nD. Rome",
                  "A good question!", "The answer is a city I do not know", "I think it is hard to say", "Both", "E", "Because",
                  "The answer is not B", "A, B", "A and C", "BBC", "Berlin", "Dublin"]:
            self.assertIsNone(score.choice(t, self.opts), t)
        self.assertEqual(rec("mmlu", "C", {"options": self.opts, "gold": "B"}), 0)

    def test_option_text(self):
        self.assertEqual(score.choice("A city in Spain", self.opts), "C")
        self.assertIsNone(score.choice("5", ["5", "5", "6", "7"]))  # two options read the same
        self.assertEqual(score.choice("6", ["4", "5", "6", "7"]), "C")


class IFEval(unittest.TestCase):
    def check(self, kind, kw, right, wrong):
        for t in right:
            self.assertTrue(ifeval.check(kind, kw, t), (kind, t))
        for t in wrong + ["", "  \n"]:
            self.assertFalse(ifeval.check(kind, kw, t), (kind, t))

    def test_checks(self):
        c = self.check
        c("punctuation:no_comma", {}, ["no commas here."], ["one, two"])
        c("change_case:english_lowercase", {}, ["all lower. 3 times!"], ["One capital"])
        c("change_case:english_capital", {}, ["ALL CAPS 3!"], ["ALL CAPs"])
        c("startend:quotation", {}, ['"quoted"', ' "quoted"\n'], ['"open', 'x "y"', '"'])
        c("startend:end_checker", {"end_phrase": "Any questions?"}, ["Hi. any questions?", 'Hi. Any questions?"'], ["Any questions? Yes."])
        c("detectable_format:title", {}, ["<<A title>>\ntext"], ["<A title>", "<< >>"])
        c("detectable_format:json_format", {}, ['{"a": 1}', '```json\n{"a": [1]}\n```'], ["{a: 1}", 'Here: {"a": 1}'])
        c("detectable_format:constrained_response", {}, ["My answer is yes."], ["Yes.", "My answer is yes"])
        c("detectable_format:number_bullet_lists", {"num_bullets": 2}, ["* a\n* b", "- a\n- b", "Intro\n* a\n  - b"], ["* a", "* a\n* b\n* c", "1. a\n2. b"])
        c("detectable_format:number_highlighted_sections", {"num_highlights": 2}, ["*a* and *b*", "**a** x **b**"], ["*a*", "none"])
        c("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2}, ["Section 1\na\nSection 2\nb"], ["Section 1\na", "SECTION 1 SECTION 2"])
        c("detectable_content:number_placeholders", {"num_placeholders": 2}, ["[name] of [city]"], ["[name]"])
        c("detectable_content:postscript", {"postscript_marker": "P.S."}, ["Bye.\nP.S. hi", "p. s. hi"], ["PS hi"])
        c("detectable_content:postscript", {"postscript_marker": "P.P.S"}, ["Bye.\nP.P.S hi", "P. P. S. x"], ["P.S. hi"])
        c("combination:two_responses", {}, ["a******b", "a\n******\nb\n"], ["a", "a******a", "a******b******c", "a****b"])
        c("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, ["Say hi. Hi!"], ["Hi! Say hi."])
        c("keywords:existence", {"keywords": ["cat", "dog"]}, ["A Cat and a dog"], ["A cat"])
        c("keywords:forbidden_words", {"forbidden_words": ["cat"]}, ["concatenate"], ["The CAT sat"])
        c("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, ["cat Cat"], ["cat"])
        c("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "less than"}, ["cat"], ["cat cat"])
        c("keywords:letter_frequency", {"letter": "Q", "let_frequency": 2, "let_relation": "at least"}, ["q Q"], ["q"])
        c("length_constraints:number_words", {"num_words": 3, "relation": "at least"}, ["one two three"], ["one two"])
        c("length_constraints:number_words", {"num_words": 3, "relation": "less than"}, ["one two"], ["one two three"])
        c("length_constraints:number_paragraphs", {"num_paragraphs": 2}, ["a\n***\nb", "***\na\n***\nb"], ["a", "a***b***c", "a******b***c"])
        c("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Then"},
          ["a\n\nThen, b", "a\n\n\"then b"], ["Then a\n\nb", "a", "a\n\nthen b\n\nc", "a\n\nthenceforth b"])
        c("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, ["TWO WORDS", "U.S. and UK"], ["ONE word"])

    def test_bad_relation_is_an_error(self):
        with self.assertRaises(ValueError):
            ifeval.check("length_constraints:number_words", {"num_words": 3, "relation": "about"}, "x")

    def test_every_supported_prompt_runs(self):
        n = 0
        for p in data.ifeval():
            if ifeval.supported(p):
                n += 1
                for i, k in zip(p["instruction_id_list"], p["kwargs"]):
                    ifeval.check(i, k, "My answer is yes. Some text, with *marks*.\n\nAnd more.")
        self.assertGreater(n, 400)

    def test_prompt_needs_all(self):
        meta = {"instructions": ["punctuation:no_comma", "change_case:english_lowercase"], "kwargs": [{}, {}]}
        self.assertEqual(rec("ifeval", "fine here", meta), 1)
        self.assertEqual(rec("ifeval", "Not here", meta), 0)


class LongContext(unittest.TestCase):
    def test_needle(self):
        m = {"gold": "1234567"}
        for t in ["1234567", "The number is 1234567.", "1,234,567", "**1234567**", "1234567 (1234567)", "1 234 567"]:
            self.assertEqual(rec("needle", t, m), 1, t)
        for t in ["", "1234568", "12345678", "123456", "1234567 or 7654321", "I could not find it."]:
            self.assertEqual(rec("needle", t, m), 0, t)

    def test_needles(self):
        g = ["1111111", "2222222", "3333333", "4444444"]
        self.assertEqual(rec("needles", "1111111, 2222222, 3333333 and 4444444", {"gold": g}), 1)
        self.assertEqual(rec("needles", "1. 4,444,444\n2. 1,111,111\n3. 3,333,333\n4. 2,222,222", {"gold": g}), 1)
        self.assertEqual(rec("needles", "1111111, 2222222", {"gold": g}), 0.5)
        self.assertEqual(rec("needles", " ".join(g + ["5555555", "6666666", "7777777", "8888888"]), {"gold": g}), 0.5)  # listing everything does not pay
        self.assertEqual(rec("needles", "none", {"gold": g}), 0)

    def test_variables(self):
        m = {"gold": ["AAAAA", "BBBBB", "CCCCC", "DDDDD", "EEEEE"], "others": ["VVVVV", "WWWWW", "XXXXX", "YYYYY", "ZZZZZ"]}
        self.assertEqual(rec("variables", "AAAAA, BBBBB, CCCCC, DDDDD, EEEEE", m), 1)
        self.assertEqual(rec("variables", "The variables are:\n- VAR AAAAA\n- EEEEE", m), 0.4)
        self.assertEqual(rec("variables", " ".join(m["gold"] + m["others"]), m), 0.5)
        self.assertEqual(rec("variables", "aaaaa and XAAAAA", m), 0)

    def test_common_words(self):
        g = "apple river stone cloud horse table light bread music paper".split()
        m = {"gold": g}
        for t in [", ".join(g), "\n".join(f"{i + 1}. {w}" for i, w in enumerate(g)), "The 10 most common words are: " + ", ".join(g[:-1]) + " and paper.",
                  "\n".join(f"{i + 1}. **{w.title()}** (30 times)" for i, w in enumerate(g)), "\n".join("- " + w for w in g),
                  " ".join(f"{i + 1}. {w}" for i, w in enumerate(g)), "Here are the words:\n\n" + "\n".join(g)]:
            self.assertEqual(rec("common_words", t, m), 1, t)
        self.assertEqual(rec("common_words", ", ".join(g[:5]), m), 0.5)
        junk = [f"{a}{b}ing" for a in "bcdfg" for b in ("al", "or")]
        self.assertEqual(rec("common_words", ", ".join(junk + g), m), 0)  # only the first ten count
        self.assertEqual(rec("common_words", "apple " * 30, m), 0)
        self.assertEqual(rec("common_words", "", m), 0)

    def test_association(self):
        m = {"gold": "Yuki", "names": tasks.PEOPLE}
        for t in ["Yuki", "yuki.", "The character is **Yuki**."]:
            self.assertEqual(rec("association", t, m), 1, t)
        for t in ["", "Diego", "Yuki or Diego", "Natasha", "Yukiko"]:
            self.assertEqual(rec("association", t, m), 0, t)


class Generator(unittest.TestCase):
    """With a stand-in tokenizer: one token per word piece of up to four characters."""

    @classmethod
    def setUpClass(cls):
        cls.count = staticmethod(lambda texts: [len(re.findall(r"\w{1,4}|[^\w\s]|\n", t)) for t in texts])
        cls.filler = tasks.Filler(cls.count)

    def test_sizes_and_repeatability(self):
        for L in (4096, 32768, 131072):
            for t in tasks.LONG_TASKS:
                a = tasks.long_item(t, L, 3, self.filler)
                self.assertEqual(a, tasks.long_item(t, L, 3, self.filler))
                n = self.count([a["text"]])[0] + a["max_tokens"] + 64
                self.assertLessEqual(n, L, t)
                self.assertGreater(n, 0.97 * L, t)

    def test_gold_is_in_the_text_once(self):
        for t in ("needle", "needles", "variables"):
            for i in range(5):
                it = tasks.long_item(t, 16384, i, self.filler)
                for g in [it["meta"]["gold"]] if t == "needle" else it["meta"]["gold"]:
                    self.assertGreaterEqual(it["text"].count(g), 1)
                if t != "variables":
                    self.assertEqual(len(re.findall(r"magic numbers for \w+ \w+ is: \d{7}\. ", it["text"])), 1 if t == "needle" else 7)
        # The gold answer itself gets full marks.
        it = tasks.long_item("needles", 16384, 1, self.filler)
        self.assertEqual(rec("needles", ", ".join(it["meta"]["gold"]), it["meta"]), 1)

    def test_depths(self):
        for i in range(5):
            it = tasks.long_item("needle", 16384, i, self.filler)
            at = it["text"].index("One of the special magic numbers for") / len(it["text"])
            self.assertAlmostEqual(at, tasks.DEPTHS[i], delta=0.04)

    def test_common_words_are_common(self):
        for L in (4096, 131072):
            it = tasks.long_item("common_words", L, 0, self.filler)
            n = {}
            for w in re.findall(r"\d+\. ([a-z]+)", it["text"]):
                n[w] = n.get(w, 0) + 1
            top = sorted(n, key=n.get, reverse=True)
            self.assertEqual(set(top[:10]), set(it["meta"]["gold"]))
            self.assertGreaterEqual(n[top[9]], 2.5 * n[top[10]])

    def test_association_shares_no_word(self):
        pairs = tasks.association_pairs()
        self.assertGreaterEqual(len(pairs), 10)
        for needle, question, _ in pairs:
            self.assertFalse((tasks.words(needle.format(n="")) & tasks.words(question)) - tasks._FUNCTION_WORDS, needle)
        for name in tasks.PEOPLE:
            self.assertIsNone(re.search(r"\b" + name + r"\b", data.book()), name)

    def test_general_sets(self):
        g, m, f = tasks.gsm8k_items(), tasks.mmlu_items(), tasks.ifeval_items()
        self.assertEqual((len(g), len(m)), (tasks.GSM8K_N, tasks.MMLU_N))
        ids = [x["id"] for x in g + m + f]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(tasks.SAMPLES), 20)
        self.assertEqual([x["id"] for x in g], [x["id"] for x in tasks.gsm8k_items()])
        # Every MMLU gold letter is picked up from the plain letter and from "letter. text".
        for x in m:
            o, gold = x["meta"]["options"], x["meta"]["gold"]
            self.assertEqual(score.choice(gold, o), gold)
            self.assertEqual(score.choice(f"The answer is {gold}.", o), gold)


class Statistics(unittest.TestCase):
    def test_wilson(self):
        lo, hi = score.wilson(50, 100)  # textbook value
        self.assertAlmostEqual(lo, 0.4038, 3)
        self.assertAlmostEqual(hi, 0.5962, 3)
        self.assertEqual(score.wilson(0, 10)[0], 0)
        self.assertGreater(score.wilson(0, 10)[1], 0.2)

    def test_paired(self):
        a = {i: float(i % 2 == 0) for i in range(1000)}
        b = dict(a)
        for i in range(0, 200, 2):
            b[i] = 0.0  # a is right and b wrong on 100 of 1000
        m, lo, hi, n = score.paired(a, b)
        self.assertEqual(n, 1000)
        self.assertAlmostEqual(m, 0.1)
        self.assertAlmostEqual(hi - m, 1.96 * (0.09 / 1000) ** 0.5, 2)
        self.assertEqual(score.paired(b, a)[0], -m)
        self.assertEqual(score.paired({1: 1.0}, {2: 1.0}), None)
        same = score.paired({i: 1.0 for i in range(10)}, {i: 1.0 for i in range(10)})
        self.assertGreater(same[2], 0)  # ten ties are no proof of equality

    def test_interval_of_partial_scores(self):
        m, lo, hi = score.interval([0.5, 0.75, 1.0, 0.25] * 20)
        self.assertTrue(lo < m < hi)
        self.assertLess(hi - lo, 0.2)


class Trust(unittest.TestCase):
    hf = {"ids": [1, 2, 3], "finish": "stop"}

    def judge(self, ids, regret, hf_regret=(0.0,) * 4, finish="stop"):
        return run.judge({"answers": {"default": {"ids": ids, "finish": finish}}, "hf": self.hf, "regret": {"default": regret, "hf": list(hf_regret)}}, "default", 0.5)[0]

    def test_judge(self):
        self.assertEqual(self.judge([1, 2, 3], [0, 0, 0, 0]), "same")
        self.assertEqual(self.judge([1, 9, 3], [0, 0.1, 0, 0]), "explained")
        self.assertEqual(self.judge([1, 9, 3], [0, 0.8, 0, 0]), "wrong")
        self.assertEqual(self.judge([1, 9, 3], [0, 0.8, 0, 0], (0, 0.7, 0, 0)), "explained")  # transformers' BF16 errs as much
        self.assertEqual(self.judge([1, 9, 3], [0, 5.0, 0, 0], (0, 6.0, 0, 0)), "wrong")  # but that excuse is capped
        self.assertEqual(self.judge([1, 2, 3], [0, 0, 0, 3.0], finish="length"), "wrong")  # same tokens, went on past the end
        self.assertEqual(run.judge({"answers": {}}, "default", 0.5)[0], "unchecked")
        self.assertEqual(run.judge({"answers": {"default": {"ids": [1], "finish": "stop"}}, "error": "no memory"}, "default", 0.5)[0], "unchecked")

    def test_verdict(self):
        self.assertEqual(run.verdict([(100, "same"), (20000, "explained")], True), "ok")
        self.assertEqual(run.verdict([(100, "same"), (20000, "wrong")], True), "wrong")
        self.assertEqual(run.verdict([(100, "same"), (20000, "unchecked")], True), "unverified")  # nothing checked above 16K
        self.assertEqual(run.verdict([(100, "same")], False), "ok")
        self.assertEqual(run.verdict([], False), "unverified")


class Reference(unittest.TestCase):
    def test_f32_grouped_attention(self):
        # Heads are repeated before PyTorch sees them, and the result is the grouped attention's.
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        import hf_ref
        torch.manual_seed(0)
        q, k, v = torch.randn(1, 4, 9, 8), torch.randn(1, 2, 9, 8), torch.randn(1, 2, 9, 8)
        seen, real = [], hf_ref._sdpa
        hf_ref._sdpa = lambda q, k, v, *a, **kw: (seen.append((k.shape[1], kw["enable_gqa"])), real(q, k, v, *a, **kw))[1]
        try:
            got = hf_ref.sdpa_f32(q, k, v, is_causal=True, enable_gqa=True)
            hf_ref.sdpa_f32(q.bfloat16(), k.bfloat16(), v.bfloat16(), is_causal=True, enable_gqa=True)
        finally:
            hf_ref._sdpa = real
        self.assertEqual(seen, [(4, False), (2, True)])  # BF16 keeps the grouped flash kernel
        w = (q @ k.repeat_interleave(2, 1).transpose(-1, -2)) / 8 ** 0.5
        w = w.masked_fill(torch.ones(9, 9, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
        self.assertLess((got - w @ v.repeat_interleave(2, 1)).abs().max().item(), 1e-5)


class Flash(unittest.TestCase):
    def test_models(self):
        def flash(**cfg):
            m = common.Model({"name": "m", "repo": "r"})
            m.cfg = {"hidden_size": 1024, "num_attention_heads": 8, **cfg}
            return m.flash
        self.assertTrue(flash(model_type="qwen3_5_text", head_dim=256))
        self.assertTrue(flash(model_type="llama"))
        self.assertFalse(flash(model_type="qwen3_5_text", head_dim=16))
        self.assertFalse(flash(model_type="llama", head_dim=256))
        self.assertFalse(flash(model_type="qwen2", use_sliding_window=True))


class FakeModel:
    name, trained, overhead, full_layers, head_dim, cfg = "fake", 64 * 1024, 10, 2, 64, {"num_attention_heads": 2}

    def render(self, text):
        return [1] * 100


class FakeRun:
    """A run whose server has no room for `room` tokens of context in a mode."""
    setup, lengths, clock = "s", [4096, 16384, 32768, 131072], None
    long_counts = staticmethod(lambda L: 2)

    def __init__(self, out, room, modes=("flash", "default")):
        self.out, self.room, self.modes_, self.clock = out, room, list(modes), run.Clock()
        self.asked, self.die_at, self.budget = [], None, None

    def say(self, s):
        pass

    def late(self):
        return self.budget is not None and len(self.asked) >= self.budget

    def quality_modes(self, m):
        return self.modes_

    def filler(self, m):
        return None

    def server(self, m, mode):
        outer = self

        class S:
            def __init__(self):
                self.mode = mode

            def complete(self, ids, n):
                outer.asked.append((outer.current, mode))
                if outer.die_at == outer.current:
                    raise common.ServerError("dead", "gone")
                if outer.length > outer.room[mode]:
                    raise common.ServerError("memory", "out of memory")
                return {"text": "1", "ids": [1], "finish": "stop", "n_prompt": len(ids), "prefill_ms": 1, "first_token_ms": 1, "total_ms": 1}

            def stop(self):
                pass
        return S()


class Runner(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.real = tasks.long_item

        def item(t, L, i, filler, overhead):
            self.run.current, self.run.length = f"long/{t}/{L}/{i}", L
            return {"id": self.run.current, "task": t, "length": L, "max_tokens": 10, "text": "x", "meta": {"gold": "1", "depth": None}}
        tasks.long_item = item

    def tearDown(self):
        tasks.long_item = self.real
        self.dir.cleanup()

    def go(self, r):
        self.run = r
        run.run_questions(r, "long", [FakeModel()], 0)
        return common.read_jsonl(common.raw_path(r.out, "fake", "long.jsonl"))

    def test_out_of_memory_falls_back_then_skips(self):
        # Flash has room for 4K, default for 16K: 16K goes on with default, 32K is recorded once and skipped; 128K is past the trained context.
        recs = self.go(FakeRun(self.dir.name, {"flash": 4096, "default": 16384}))
        ok = {}
        for r in recs:
            if "error" not in r:
                ok.setdefault((r["length"], r["mode"]), []).append(r["id"])
        self.assertEqual({k: len(v) for k, v in ok.items()}, {(4096, "flash"): 10, (16384, "default"): 10})
        self.assertEqual([(r["length"], r["mode"]) for r in recs if r.get("kind") == "memory"], [(16384, "flash"), (32768, "default")])
        # The next run remembers and asks nothing.
        r2 = FakeRun(self.dir.name, {"flash": 4096, "default": 16384})
        self.go(r2)
        self.assertEqual(r2.asked, [])

    def test_resume_after_interruption(self):
        room = {"flash": 1 << 30, "default": 1 << 30}
        r = FakeRun(self.dir.name, room)
        r.budget = 7
        self.assertEqual(len(self.go(r)), 7)
        path = common.raw_path(self.dir.name, "fake", "long.jsonl")
        with open(path, "ab") as f:
            f.write(b'{"id": "long/needle/4096/1", "te')  # cut off while writing
        r = FakeRun(self.dir.name, room)
        recs = self.go(r)
        self.assertEqual(len(recs), 30)
        self.assertEqual(len({x["id"] for x in recs}), 30)
        self.assertEqual(len(r.asked), 23)

    def test_failed_question_is_asked_again_next_time(self):
        room = {"flash": 1 << 30, "default": 1 << 30}
        r = FakeRun(self.dir.name, room)
        r.die_at = "long/needles/4096/0"
        recs = self.go(r)
        self.assertEqual([x["id"] for x in recs if "error" in x], [r.die_at])
        r = FakeRun(self.dir.name, room)
        self.go(r)
        self.assertEqual([a for a, _ in r.asked], ["long/needles/4096/0"])


if __name__ == "__main__":
    unittest.main()
