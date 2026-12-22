"""ACE Music's DiT text conditions: the prompts and token ids the release builds.

Usage: python -I ref_ace_music_text.py <code-dir> <tokenizer-dir> models/testdata/ace-music-text/cases.json

<code-dir> is a clone of github.com/ACE-Music/ACE-Music-V1-Flash; <tokenizer-dir>
is the release's dit/tokenizer folder. Each case is formatted with the release's
format_condition and tokenized as backend/pytorch/dit.py does (no special
tokens, truncated to 512 and 2048).
"""

import json
import sys

sys.path.insert(0, sys.argv[1])
from acemusic.lm.conditions import Condition, format_condition  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(sys.argv[2], local_files_only=True)

long_lyrics = "\n".join(f"[verse {i}]\n" + "the night is long and the road is wide, " * 12 for i in range(30))
cases = [
    dict(caption="An upbeat synth-pop track with bright female vocals and a driving beat.",
         lyrics="[verse]\nNeon lights are calling me\n[chorus]\nDance until the morning", duration_seconds=29.5,
         bpm=120, timesignature="4", keyscale="C major", vocal_language="en"),
    dict(caption="Calm piano instrumental, soft and slow.", lyrics="[instrumental]", duration_seconds=60.0,
         bpm=None, timesignature=None, keyscale=None, vocal_language="unknown"),
    dict(caption="J-pop ballad", lyrics="[verse]\n夜空に光る星\n[chorus]\n君と一緒に", duration_seconds=180.2,
         bpm="-1", timesignature="3 time signature", keyscale="", vocal_language="ja, en"),
    dict(caption="Rock anthem " * 300, lyrics=long_lyrics, duration_seconds=240.0,
         bpm="140", timesignature="time signature", keyscale="E minor", vocal_language="en"),
]
out = []
for c in cases:
    p, l = format_condition(Condition(**c))
    pid = tok(p, add_special_tokens=False, truncation=True, max_length=512).input_ids
    lid = tok(l, add_special_tokens=False, truncation=True, max_length=2048).input_ids
    out.append(dict(condition={k: (None if v is None else str(v) if k != "duration_seconds" else v) for k, v in c.items()},
                    prompt=p, lyric=l, prompt_ids=pid, lyric_ids=lid))
json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False)
print(len(out), [(len(o["prompt_ids"]), len(o["lyric_ids"])) for o in out])
