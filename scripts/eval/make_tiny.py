"""Three tiny random chat models (a Qwen3, a Llama, a Qwen3.5 hybrid) and a
models.json for them, to try run.py and report.py end to end without a GPU:

    python -I scripts/eval/make_tiny.py <folder>
    python -I scripts/eval/run.py --quick --device cpu --dtype f32 --models-file <folder>/models.json --out <folder>/out

Their answers are noise; what is tested is the plumbing, and Light against
transformers above 16K tokens. tiny-qwen3 is trained to 12K tokens, so longer
contexts must come out as not supported. <folder>/broken is tiny-llama with
other weights: give its files to one side only and the trust check must fail.
"""
import json, os, sys

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig, Qwen3Config, Qwen3ForCausalLM

out = os.path.abspath(sys.argv[1])
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")


def save(name, model, seed):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" not in n and "A_log" not in n and "dt_bias" not in n:
                p.normal_(0, 0.3 if p.dim() > 1 and p.shape[-1] < 100 else 0.15)
    model.eval().save_pretrained(d, safe_serialization=True)
    tok.save(os.path.join(d, "tokenizer.json"))
    with open(os.path.join(d, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "chat_template": TEMPLATE, "model_max_length": 1 << 20}, f, indent=1)
    return d


tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(["the prince looked at the old soldier and said that the war was lost", "what is the special magic number mentioned in the text above"] * 20,
                        trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"],
                                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
V, eos = tok.get_vocab_size(), tok.token_to_id("<|im_end|>")
base = dict(vocab_size=V, hidden_size=32, intermediate_size=64, num_key_value_heads=1, head_dim=16, tie_word_embeddings=True, eos_token_id=eos, bos_token_id=None, pad_token_id=None)
save("tiny-qwen3", Qwen3ForCausalLM(Qwen3Config(**base, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=12288)), 1)


def llama():
    return LlamaForCausalLM(LlamaConfig(**base, num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=40960,
                                        rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0, "low_freq_factor": 1.0,
                                                         "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}))


save("tiny-llama", llama(), 2)
save("broken", llama(), 3)
save("tiny-qwen3.5", Qwen3_5ForCausalLM(Qwen3_5TextConfig(**base, num_hidden_layers=4, num_attention_heads=2, max_position_embeddings=40960,
     layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"], linear_num_key_heads=2, linear_num_value_heads=2,
     linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
     rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0], "mrope_interleaved": True})), 4)
with open(os.path.join(out, "models.json"), "w", encoding="utf-8") as f:
    json.dump({"models": [{"name": n, "repo": os.path.join(out, n), "attention": a, "params": "tiny", "template": {"enable_thinking": False}}
                          for n, a in [("tiny-qwen3.5", "3 linear + 1 full layers"), ("tiny-qwen3", "2 full layers"), ("tiny-llama", "2 full layers")]]}, f, indent=1)
print("wrote", out, "vocabulary", V)
