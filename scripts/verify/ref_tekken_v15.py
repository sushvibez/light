"""Reference ids for Light's tekken.json loader (Tekken v15, Mistral 5 Nano).

Usage: python ref_tekken_v15.py <tekken.json> <out dir>

Writes into <out dir>:
  tekken_tiny.json  the release's tekken.json cut to its first 3,000 vocabulary
                    tokens (every control token kept), loadable by mistral-common
  cases.json        mistral-common 2.0.0rc1's ids for plain texts on the tiny and
                    the full file, and encode_chat_completion ids plus the
                    rendered text of the chat template mistral-common generates
                    (convert_tokenizer_to_chat_template) for chat requests on
                    the tiny file
  chat_template.jinja  that template (copied to chattemplate/mistral_v15.jinja)

Needs mistral-common>=2.0.0rc1 and jinja2.
"""

import json
import os
import sys

import jinja2
from mistral_common.integrations.chat_templates.chat_templates import convert_tokenizer_to_chat_template
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

TINY_VOCAB = 3000

TEXTS = [
    "Hello, world! How are you today?",
    "Order #1234567890 costs $3.14159 (incl. VAT)!!  Really?\n\n\tYes.",
    "12 123 1234 12345 123456 1234567 \u0661\u0662\u0663\u0664 \u00b2\u00b3\u00b9\u00bc",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    "  leading spaces, trailing   \n\n\n   mixed\u00a0nbsp\u3000ideographic",
    "Caf\u00e9 na\u00efve \u00c9COLE McDonald's iPhone XMLHttpRequest",
    "\u4f60\u597d\uff0c\u4e16\u754c\u3002\u3053\u3093\u306b\u3061\u306f \u0645\u0631\u062d\u0628\u0627 \u043f\u0440\u0438\u0432\u0435\u0442 \U0001f600\U0001f680",
    "[INST] is plain text here [/INST] <s> </s>",
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]

CHATS = [
    {"name": "user_default", "messages": [{"role": "user", "content": "How many primes are below 100?"}]},
    {"name": "user_low", "reasoning_effort": "low", "messages": [{"role": "user", "content": "Hi there"}]},
    {"name": "user_max", "reasoning_effort": "max", "messages": [{"role": "user", "content": "Prove 2+2=4."}]},
    {
        "name": "system_multiturn",
        "reasoning_effort": "high",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Name a colour."},
            {"role": "assistant", "content": "Blue."},
            {"role": "user", "content": "Another one, 1234567 times?"},
        ],
    },
    {
        "name": "tools",
        "tools": TOOLS,
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
    },
]


def tiny_tekken(full: dict) -> dict:
    tiny = dict(full)
    tiny["vocab"] = full["vocab"][:TINY_VOCAB]
    n_special = full["config"]["default_num_special_tokens"]
    tiny["config"] = dict(full["config"], num_vocab_tokens=TINY_VOCAB + n_special, default_vocab_size=TINY_VOCAB + n_special)
    return tiny


def main() -> None:
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with open(src, encoding="utf-8") as f:
        full = json.load(f)
    tiny_path = os.path.join(out, "tekken_tiny.json")
    with open(tiny_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(tiny_tekken(full), f, ensure_ascii=False, separators=(",", ":"))

    full_tok = MistralTokenizer.from_file(src)
    tiny_tok = MistralTokenizer.from_file(tiny_path)
    raw_full = full_tok.instruct_tokenizer.tokenizer
    raw_tiny = tiny_tok.instruct_tokenizer.tokenizer

    template = convert_tokenizer_to_chat_template(tiny_path, use_generation_blocks=False)
    assert template == convert_tokenizer_to_chat_template(src, use_generation_blocks=False)
    with open(os.path.join(out, "chat_template.jinja"), "w", encoding="utf-8", newline="\n") as f:
        f.write(template)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    compiled = env.from_string(template)

    cases = {"version": raw_full.version.value, "texts": [], "chats": []}
    for text in TEXTS:
        cases["texts"].append(
            {
                "text": text,
                "tiny": raw_tiny.encode(text, bos=False, eos=False),
                "full": raw_full.encode(text, bos=False, eos=False),
            }
        )
    for chat in CHATS:
        req = {"messages": chat["messages"]}
        if "reasoning_effort" in chat:
            req["reasoning_effort"] = chat["reasoning_effort"]
        if "tools" in chat:
            req["tools"] = chat["tools"]
        ids = tiny_tok.encode_chat_completion(ChatCompletionRequest(**req)).tokens
        kw = {"messages": chat["messages"], "bos_token": "<s>", "eos_token": "</s>", "raise_exception": raise_exception}
        if "reasoning_effort" in chat:
            kw["reasoning_effort"] = chat["reasoning_effort"]
        if "tools" in chat:
            kw["tools"] = chat["tools"]
        rendered = compiled.render(**kw)
        cases["chats"].append(dict(chat, ids=ids, rendered=rendered))
    with open(os.path.join(out, "cases.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(cases, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
