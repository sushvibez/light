"""ACE Music's stage helpers, from the release's own functions.

Records, for Light's models/ace_music_stages.go: the chat prompts
(contract.prepare_user_prompt + build_chat_prompt), the distribution a stage
samples from before its draw (lm_transformers.pick without the multinomial:
mask, window penalty, temperature, softmax, top-k with ties by id, top-p), plan
parsing (contract.parse_cot_metadata), given-field forcing
(stages.given_plan_prefix), score headers (options.score_metas) and unclosed
scores (stages.completed_abc_prefix).

Usage: python -I ref_ace_music_stages.py <code-dir> models/testdata/ace-music-stages/cases.json
"""

import json
import sys

sys.path.insert(0, sys.argv[1])
import torch  # noqa: E402

from acemusic.backend.pytorch.lm_transformers import penalize, truncate  # noqa: E402
from acemusic.lm import contract  # noqa: E402
from acemusic.lm.stages import completed_abc_prefix, given_plan_prefix  # noqa: E402
from acemusic.options import SAMPLING_DEFAULTS, score_metas  # noqa: E402

out = {}

prompts = [
    ("A dreamy lo-fi beat", "[verse]\n  soft rain on the window  \r\n[chorus]\nstay with me\n", True),
    ("  \ufeffEpic orchestral trailer  ", "", False),
    ("Jazz trio", "[intro]\n[00:12] [solo]\n", True),
    ("Long " * 900, "la " * 600, False),
]
out["prompts"] = [
    dict(caption=c, lyrics=l, abc=a,
         chat=contract.build_chat_prompt(contract.prepare_user_prompt(c, l) + f"\n\n# Reference\nnone\nuse_abc: {str(a).lower()}"))
    for c, l, a in prompts
]

g = torch.Generator().manual_seed(3)
V = 300
first, last, stop = 100, 249, 260
probs = []
for stage in ("plan", "abc", "music"):
    for case in range(3):
        logits = torch.randn(V, generator=g) * 3
        logits[7] = logits[8]  # a tie
        history = torch.randint(0, V, (int(torch.randint(0, 120, (1,), generator=g)),), generator=g).tolist()
        allowed = torch.ones(V, dtype=torch.bool)
        if stage == "plan":
            allowed[first:last + 1] = False
        elif stage == "abc":
            allowed[stop - 10:] = False
        else:
            allowed[:] = False
            allowed[first:last + 1] = True
            allowed[stop] = True
        recipe = dict(SAMPLING_DEFAULTS[stage])
        if case == 2:
            recipe.update(top_k=0, top_p=0.5, temperature=0.6)
        x = logits.masked_fill(~allowed, float("-inf"))
        x = penalize(x, history, recipe["penalty"], recipe["window"])
        x = x / max(float(recipe["temperature"]), 1e-5)
        p = truncate(torch.softmax(x, dim=-1), top_p=recipe["top_p"], top_k=recipe["top_k"])
        probs.append(dict(stage=stage, logits=logits.tolist(), allowed=allowed.tolist(), history=history,
                          recipe=recipe, probs=p.tolist()))
out["probs"] = probs

plans = [
    "<think>\nbpm: 120\ncaption: A bright pop song with synths and a catchy hook, female vocals, upbeat and\n  danceable.\nduration: 185\nkeyscale: C major\nlanguage: en\ntimesignature: '4'\n</think>",
    "<think>\nbpm: 92\ncaption: N/A\nduration: 60.5\nkeyscale: \"F# minor\"\nlanguage: ja\ntimesignature: 3\n</think>",
    "<think>\ncaption: none\nduration: 240\nlanguage: 'no'\n</think>",
]
out["plans"] = [dict(text=t, meta={k: str(v) for k, v in contract.parse_cot_metadata(t).items()}) for t in plans]

given_cases = [
    (plans[0], {"bpm": "100"}),
    (plans[0], {"keyscale": "D minor", "duration": "30"}),
    (plans[2], {"bpm": "128"}),
    (plans[2], {"timesignature": "4"}),
    (plans[1], {"bpm": "92", "language": "ja"}),
]
out["given"] = [dict(text=t, given=g_, want=given_plan_prefix(t, g_) or "") for t, g_ in given_cases]

scores = [
    "X:1\nT:Song\nM:4/4\nL:1/8\nQ:1/4=120\nK:Bbm\n|: A2 B2 c2 d2 | e4 f4 :|\n",
    "X:1\nM:3/4\nQ:3/8=60\nK:F#\nC D E |\"Am\" F G A | % bar | here\nB c",
    "X:1\nM:6/8\nK:Gmaj\n",
    "X:1\nK:D\n\"|\" z2 |",
]
out["scores"] = [dict(text=s, metas={k: str(v) for k, v in score_metas(s).items()}, prefix=completed_abc_prefix(s)) for s in scores]

json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print({k: len(v) for k, v in out.items()})
