"""Real-weight reference for Light's ACE Music DSpark drafter.

Runs the release's looped LM (load_looped_model, depth 2, float32) and its
DSparkDrafter (backend/pytorch/nanovllm/dspark.py, float32) on the plan
stage's prompt: plain greedy decoding of N tokens, then the same decoding
in the rounds of speculative.greedy_round with 7 drafts a round (the
release's count for the text stages). Each verification is a whole forward
over the sequence, with the drafter's features read from the target's
logical layers by forward hooks (a cache gives the same rows).

Records the prompt ids, plain greedy, every round, and the first round's
slot scores.

Usage: python -I ref_ace_music_dspark_real.py <ace-music-code-dir> <release-dir> <out-dir> [cuda|cpu]
"""

import json
import os
import sys
from pathlib import Path

os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"

import numpy as np
import torch

code, release, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
device = torch.device(sys.argv[4] if len(sys.argv) > 4 else ("cuda" if torch.cuda.is_available() else "cpu"))
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(code))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from transformers import AutoTokenizer  # noqa: E402

from acemusic.backend.pytorch.lm_transformers import load_looped_model  # noqa: E402
from acemusic.backend.pytorch.nanovllm.dspark import DSparkDrafter  # noqa: E402
from acemusic.lm import contract  # noqa: E402

CAPTION = "An upbeat synth-pop song with a driving beat, bright synth leads and clear female vocals"
LYRICS = "[verse]\nCity lights are calling me\nRunning through the summer heat\n\n[chorus]\nWe are young, we are free\nDancing in the electric street\n"
COUNT, N = 7, 96

tok = AutoTokenizer.from_pretrained(release / "lm", local_files_only=True)
chat = contract.build_chat_prompt(contract.prepare_user_prompt(CAPTION, LYRICS) + "\n\n# Reference\nnone\nuse_abc: false")
prompt = tok(chat, add_special_tokens=False).input_ids
model, _ = load_looped_model(release / "lm", device=device, dtype=torch.float32)
model.to(device)
taps = json.loads((release / "drafter" / "config.json").read_text())["target_layer_ids_by_depth"]["2"]

visits = {}
for index, layer in enumerate(model.model.layers):
    layer.register_forward_hook(lambda m, a, o, i=index: visits.__setitem__(i, o[0] if isinstance(o, tuple) else o))


def target(seq):
    visits.clear()
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([seq], device=device), use_cache=False).logits[0].float()
    return logits, torch.cat([visits[v][0] for v in taps], dim=-1)


plain, seq = [], list(prompt)
for _ in range(N):
    logits, _ = target(seq)
    plain.append(int(logits[-1].argmax()))
    seq.append(plain[-1])
print("plain:", repr(tok.decode(plain)))

drafter = DSparkDrafter(release / "drafter", embed=model.model.embed_tokens, head=model.lm_head.weight, rows=None,
                        device=device, dtype=torch.float32, context=4096, count=COUNT)
seq = list(prompt)
logits, feats = target(seq)
drafter.reset()
drafter.append(feats)
pending = int(logits[-1].argmax())
tokens_out, rounds, first_scores = [pending], [], None
while len(tokens_out) < N:
    scores = []

    def choose(row):
        scores.append(row.float().cpu())
        return row.argmax(dim=-1), None

    with torch.inference_mode():
        drafts, rows, _ = drafter.draft(pending, choose, COUNT)
    logits, feats = target(seq + [pending] + drafts)
    best = logits[len(seq):].argmax(dim=-1).tolist()
    accepted = 0
    for index, row in enumerate(rows):
        if row != best[index]:
            break
        accepted += 1
    committed = drafts[:accepted] + [best[accepted]]
    with torch.inference_mode():
        drafter.append(feats[len(seq) : len(seq) + accepted + 1])
    seq += [pending] + drafts[:accepted]
    rounds.append({"anchor": pending, "drafts": drafts, "accepted": accepted, "committed": committed})
    if first_scores is None:
        first_scores = torch.stack(scores)
    tokens_out += committed
    pending = committed[-1]
accepted = sum(r["accepted"] for r in rounds)
print(f"dspark: {len(rounds)} rounds, {accepted} of {COUNT * len(rounds)} drafts accepted;",
      "equal to plain:", tokens_out[:N] == plain)
np.save(out / "first_scores.npy", first_scores.numpy().astype(np.float32))
(out / "case.json").write_text(json.dumps({"prompt": prompt, "count": COUNT, "n": N, "plain": plain,
                                           "rounds": rounds, "speculative": tokens_out[:N]}))
