"""Checkers for IFEval's verifiable instructions (Zhou et al. 2023).

The rules of google-research/instruction_following_eval, rewritten on the
standard library. Two instruction types need a language detector or a
sentence tokenizer and are not supported (UNSUPPORTED): prompts that use one
are left out. Two others differ slightly: the all-capitals and all-lowercase
checks do not verify that the text is English, and the capital-word count
splits words by a regex instead of NLTK.
"""
import json, re

UNSUPPORTED = {"language:response_language", "length_constraints:number_sentences"}


def _rel(n, relation, want):
    if relation == "less than":
        return n < want
    if relation == "at least":
        return n >= want
    raise ValueError(f"relation {relation!r}")


def _paragraphs(v, num_paragraphs):
    parts = re.split(r"\s?\*\*\*\s?", v)
    n = len(parts)
    for i, p in enumerate(parts):
        if not p.strip():
            if i not in (0, len(parts) - 1):
                return False
            n -= 1
    return n == num_paragraphs


def _nth_paragraph(v, num_paragraphs, nth_paragraph, first_word):
    parts = v.split("\n\n")
    n = sum(bool(p.strip()) for p in parts)
    if nth_paragraph > n or not parts[nth_paragraph - 1].strip():
        return False
    word = re.split(r"[.,?!'\"]", parts[nth_paragraph - 1].split()[0].lstrip("'").lstrip('"'))[0].lower()
    return n == num_paragraphs and word == first_word.lower()


def _highlights(v, num_highlights):
    n = sum(bool(h.strip("*").strip()) for h in re.findall(r"\*[^\n\*]*\*", v))
    n += sum(bool(h[2:-2].strip()) for h in re.findall(r"\*\*[^\n\*]*\*\*", v))
    return n >= num_highlights


def _json(v):
    v = v.strip()
    for fence in ("```json", "```Json", "```JSON", "```"):
        v = v.removeprefix(fence)
    try:
        json.loads(v.removesuffix("```").strip())
    except ValueError:
        return False
    return True


def _postscript(v, postscript_marker):
    m = postscript_marker.strip()
    pat = {"P.P.S": r"p\.\s?p\.\s?s", "P.S.": r"p\.\s?s\."}.get(m, re.escape(m.lower()))
    return re.search(pat, v.lower()) is not None


def _two_responses(v):
    parts = v.split("******")
    if any(not p.strip() for p in parts[1:-1]):
        return False
    real = [p.strip() for p in parts if p.strip()]
    return len(real) == 2 and real[0] != real[1]


CHECKS = {
    "keywords:existence": lambda v, keywords: all(re.search(k, v, re.I) for k in keywords),
    "keywords:frequency": lambda v, keyword, frequency, relation: _rel(len(re.findall(keyword.strip(), v, re.I)), relation, frequency),
    "keywords:forbidden_words": lambda v, forbidden_words: not any(re.search(r"\b" + w + r"\b", v, re.I) for w in forbidden_words),
    "keywords:letter_frequency": lambda v, letter, let_frequency, let_relation:
        _rel(v.lower().count(letter.strip().lower()), let_relation, let_frequency),
    "length_constraints:number_paragraphs": _paragraphs,
    "length_constraints:number_words": lambda v, num_words, relation: _rel(len(re.findall(r"\w+", v)), relation, num_words),
    "length_constraints:nth_paragraph_first_word": _nth_paragraph,
    "detectable_content:number_placeholders": lambda v, num_placeholders: len(re.findall(r"\[.*?\]", v)) >= num_placeholders,
    "detectable_content:postscript": _postscript,
    "detectable_format:number_bullet_lists": lambda v, num_bullets:
        len(re.findall(r"^\s*\*[^\*].*$", v, re.M)) + len(re.findall(r"^\s*-.*$", v, re.M)) == num_bullets,
    "detectable_format:constrained_response": lambda v: any(s in v for s in ("My answer is yes.", "My answer is no.", "My answer is maybe.")),
    "detectable_format:number_highlighted_sections": _highlights,
    "detectable_format:multiple_sections": lambda v, section_spliter, num_sections:
        len(re.split(r"\s?" + section_spliter.strip() + r"\s?\d+\s?", v)) - 1 >= num_sections,
    "detectable_format:json_format": _json,
    "detectable_format:title": lambda v: any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", v)),
    "combination:two_responses": _two_responses,
    "combination:repeat_prompt": lambda v, prompt_to_repeat: v.strip().lower().startswith(prompt_to_repeat.strip().lower()),
    "startend:end_checker": lambda v, end_phrase: v.strip().strip('"').lower().endswith(end_phrase.strip().lower()),
    "startend:quotation": lambda v: len(v.strip()) > 1 and v.strip()[0] == '"' and v.strip()[-1] == '"',
    "change_case:capital_word_frequency": lambda v, capital_frequency, capital_relation:
        _rel(sum(w.isupper() for w in re.findall(r"\w+(?:[-'.]\w+)*", v)), capital_relation, capital_frequency),
    "change_case:english_capital": str.isupper,
    "change_case:english_lowercase": str.islower,
    "punctuation:no_comma": lambda v: "," not in v,
}


def check(instruction, kwargs, response):
    """Whether response follows one instruction; an empty response follows none."""
    if not response.strip():
        return False
    return bool(CHECKS[instruction](response, **{k: v for k, v in kwargs.items() if v is not None}))


def supported(prompt):
    return not UNSUPPORTED & set(prompt["instruction_id_list"])
